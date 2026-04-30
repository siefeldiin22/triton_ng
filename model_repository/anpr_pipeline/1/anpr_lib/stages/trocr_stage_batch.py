# TODO: Enable the batching for plate and crops

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from anpr_lib.utils.boxes import crop_poly_bbox_rgb_u8
from anpr_lib.utils.image import to_rgb_u8

import tensorrt as trt


# --------- TrOCR decoder cache layout (ViT+TrOCR-base typical) ---------
_NUM_LAYERS = 12
_PER_LAYER = 4  # self_k, self_v, cross_k, cross_v


def _names(prefix: str) -> List[str]:
    return [f"{prefix}_{L}_{k}" for L in range(_NUM_LAYERS) for k in range(_PER_LAYER)]


PRESENT_NAMES = _names("present")
PAST_NAMES = _names("past")


def _apply_length_penalty(
    scores: torch.Tensor, lengths: torch.Tensor, length_penalty: float
) -> torch.Tensor:
    lengths_f = lengths.clamp_min(1).to(dtype=torch.float32, device=scores.device)
    lp = float(length_penalty)
    if lp <= 0.0:
        return scores
    if lp == 1.0:
        return scores / lengths_f
    return scores / (lengths_f**lp)


def _beam_lengths_excluding_start(
    beam_seqs: torch.Tensor, eos_id: Optional[int]
) -> torch.Tensor:
    B, L = beam_seqs.shape
    device = beam_seqs.device
    if eos_id is None:
        return torch.full((B,), L - 1, device=device, dtype=torch.long)

    eos = int(eos_id)
    eos_mask = beam_seqs == eos
    eos_mask[:, 0] = False
    has_eos = eos_mask.any(dim=1)

    pos = torch.arange(L, device=device).view(1, L).expand(B, L)
    eos_pos = torch.where(eos_mask, pos, torch.full_like(pos, L))
    first_eos = eos_pos.min(dim=1).values

    lengths = torch.where(
        has_eos,
        first_eos,
        torch.full((B,), L - 1, device=device, dtype=torch.long),
    )
    return lengths.clamp_min(1)


@dataclass(frozen=True)
class BeamCfg:
    num_beams: int
    max_new_tokens: int
    length_penalty: float
    eos_token_id: Optional[int]


# --------------------------- TensorRT helper ---------------------------

_TRT2TORCH = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.BOOL: torch.bool,
    # INT64 rarely appears in TRT engines; add if needed
}


class TRTModuleV3:
    """
    TRT10-style module using:
      - engine.num_io_tensors
      - engine.get_tensor_name(i)
      - engine.get_tensor_mode(name)
      - context.set_input_shape(name, shape)
      - context.set_tensor_address(name, ptr)
      - context.execute_async_v3(stream)
    """

    def __init__(self, engine_path: str, device: torch.device):
        self.device = device
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        torch.cuda.set_device(self.device)

        p = Path(engine_path)
        if not p.exists():
            raise FileNotFoundError(f"TRT engine not found: {engine_path}")

        with open(p, "rb") as f:
            engine_bytes = f.read()
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create execution context: {engine_path}")

        self.input_names: List[str] = []
        self.output_names: List[str] = []
        self.tensor_dtypes: Dict[str, torch.dtype] = {}

        n = int(self.engine.num_io_tensors)
        for i in range(n):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            dt = self.engine.get_tensor_dtype(name)
            self.tensor_dtypes[name] = _TRT2TORCH.get(dt, torch.float32)

            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        # reusable output buffers (name -> torch tensor)
        self._out_buf: Dict[str, torch.Tensor] = {}

    def _set_shapes(self, inputs: Dict[str, torch.Tensor]) -> None:
        for name, t in inputs.items():
            if name not in self.input_names:
                continue
            # TRT expects plain python ints
            shape = tuple(int(x) for x in t.shape)
            self.context.set_input_shape(name, shape)

    def _alloc_outputs(self) -> Dict[str, torch.Tensor]:
        outs: Dict[str, torch.Tensor] = {}
        for name in self.output_names:
            shape = tuple(int(x) for x in self.context.get_tensor_shape(name))
            if any(s < 0 for s in shape):
                raise RuntimeError(
                    f"Dynamic output shape unresolved for '{name}': {shape}"
                )

            dtype = self.tensor_dtypes.get(name, torch.float32)
            numel = int(np.prod(shape)) if len(shape) else 1

            buf = self._out_buf.get(name)
            if buf is None or buf.numel() != numel or buf.dtype != dtype:
                buf = torch.empty(shape, device=self.device, dtype=dtype)
                self._out_buf[name] = buf
            else:
                buf = buf.view(*shape)

            outs[name] = buf
        return outs

    @torch.inference_mode()
    def infer(
        self,
        inputs: Dict[str, torch.Tensor],
        *,
        want_outputs: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        # Ensure inputs on correct device/dtype/contiguity
        norm_in: Dict[str, torch.Tensor] = {}
        for name, t in inputs.items():
            if t.device != self.device:
                t = t.to(self.device)
            exp_dt = self.tensor_dtypes.get(name)
            if exp_dt is not None and t.dtype != exp_dt:
                t = t.to(exp_dt)
            norm_in[name] = t.contiguous()

        self._set_shapes(norm_in)
        outs_all = self._alloc_outputs()

        # Bind addresses
        for name, t in norm_in.items():
            self.context.set_tensor_address(name, int(t.data_ptr()))
        for name, t in outs_all.items():
            self.context.set_tensor_address(name, int(t.data_ptr()))

        stream = torch.cuda.current_stream(self.device).cuda_stream
        ok = self.context.execute_async_v3(stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

        if want_outputs is None:
            return outs_all
        return {k: outs_all[k] for k in want_outputs}


# --------------------------- TrOCR Stage (local TRT) ---------------------------


class TrOCRStage:
    def __init__(self, cfg: Dict[str, Any], bls_unused=None):
        self.cfg = cfg
        # TODO
        dev_id = int(cfg.get("trocr", {}).get("device_id", 0))
        self.device = torch.device(f"cuda:{dev_id}")
        self.device_id = dev_id

        from transformers import TrOCRProcessor

        hf_dir = str(cfg["trocr"]["hf_dir"]).strip()
        self.processor = TrOCRProcessor.from_pretrained(hf_dir, use_fast=True)
        self.tokenizer = self.processor.tokenizer

        self.start_token_id = int(getattr(self.tokenizer, "bos_token_id", 0))
        eos = getattr(self.tokenizer, "eos_token_id", None)

        self.beam_cfg = BeamCfg(
            num_beams=int(cfg["trocr"]["num_beams"]),
            max_new_tokens=int(cfg["trocr"]["max_new_tokens"]),
            length_penalty=float(cfg["trocr"]["length_penalty"]),
            eos_token_id=int(eos) if eos is not None else None,
        )

        self.crop_pad = int(cfg["anpr"].get("crop_pad", 2))

        # Resolve engine paths from repo layout by default
        # /model_repository/anpr_pipeline/1/anpr_lib/stages/trocr_stage.py -> parents[5] == /model_repository
        repo_root = Path(__file__).resolve().parents[5]
        enc_path = cfg.get("trocr", {}).get(
            "encoder_engine",
            str("model_repository/trocr_encoder/1/trocr_encoder.engine"),
        )
        di_path = cfg.get("trocr", {}).get(
            "decoder_init_engine",
            str("model_repository/trocr_decoder_init/1/trocr_decoder_init.engine"),
        )
        ds_path = cfg.get("trocr", {}).get(
            "decoder_step_engine",
            str("model_repository/trocr_decoder_step/1/trocr_decoder_step.engine"),
        )

        # Load engines locally (no BLS)
        self.enc = TRTModuleV3(enc_path, self.device)
        self.dec_init = TRTModuleV3(di_path, self.device)
        self.dec_step = TRTModuleV3(ds_path, self.device)

        # Sanity: require these IO names (adjust if your engines use different names)
        if "pixel_values" not in self.enc.input_names:
            raise RuntimeError(
                f"Encoder engine missing input 'pixel_values'. Found: {self.enc.input_names}"
            )
        if "encoder_hidden_states" not in self.dec_init.input_names:
            raise RuntimeError(
                f"Decoder-init missing input 'encoder_hidden_states'. Found: {self.dec_init.input_names}"
            )

    def _is_full_plate_poly(self, poly) -> bool:
        # You had this special-case: if poly is np.ndarray treat as "use full plate"
        return isinstance(poly, np.ndarray)

    @torch.inference_mode()
    def _encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.enc.infer(
            {"pixel_values": pixel_values}, want_outputs=["encoder_hidden_states"]
        )
        return out["encoder_hidden_states"].to(torch.float32)

    @torch.inference_mode()
    def _decoder_init(
        self, input_ids: torch.Tensor, enc_h: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        outs = self.dec_init.infer(
            {
                "input_ids": input_ids,
                "encoder_hidden_states": enc_h,
            },
            want_outputs=["logits"] + PRESENT_NAMES,
        )
        logits = outs["logits"]
        if logits.ndim == 3:
            logits = logits[:, -1, :]
        logits = logits.to(torch.float32)
        present = {k: outs[k] for k in PRESENT_NAMES}
        return logits, present

    @torch.inference_mode()
    def _decoder_step(
        self,
        input_ids: torch.Tensor,
        enc_h: torch.Tensor,
        past: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """One autoregressive step (expects input_ids shape [B,1])."""
        feed: Dict[str, torch.Tensor] = {"input_ids": input_ids}

        # Some decoder_step exports also require encoder_hidden_states as an explicit input
        if "encoder_hidden_states" in self.dec_step.input_names:
            feed["encoder_hidden_states"] = enc_h

        # Only include past tensors that the engine actually expects
        for name, t in past.items():
            if name in self.dec_step.input_names:
                feed[name] = t

        outs = self.dec_step.infer(feed, want_outputs=["logits"] + PRESENT_NAMES)
        logits = outs["logits"]
        if logits.ndim == 3:
            logits = logits[:, -1, :]
        logits = logits.to(torch.float32)
        present = {k: outs[k] for k in PRESENT_NAMES}
        return logits, present

    @torch.inference_mode()
    def _beam_search_decode_local_trt(
        self, enc_h: torch.Tensor
    ) -> Tuple[List[str], List[float]]:
        B = int(self.beam_cfg.num_beams)
        eos_id = self.beam_cfg.eos_token_id
        device = self.device

        # ---- init (batch=1)
        ids1 = torch.tensor([[self.start_token_id]], device=device, dtype=torch.int32)
        logits1, present = self._decoder_init(ids1, enc_h)

        logp1 = F.log_softmax(logits1, dim=-1)  # [1,V]
        top_logp, top_ids = torch.topk(logp1[0], k=B, dim=-1)

        beam_scores = top_logp.clone()
        beam_seqs = torch.full(
            (B, 1), self.start_token_id, device=device, dtype=torch.int32
        )
        beam_seqs = torch.cat([beam_seqs, top_ids.view(B, 1).to(torch.int32)], dim=1)

        # expand cache to beams
        # rename present->past and repeat batch dim
        past: Dict[str, torch.Tensor] = {}
        for k, v in present.items():
            pk = k.replace("present_", "past_", 1)
            reps = [B] + [1] * (v.ndim - 1)
            past[pk] = v.repeat(*reps)

        # If decoder_step requires encoder_hidden_states, expand it to match the beam batch size
        enc_h_step = enc_h
        if (
            "encoder_hidden_states" in self.dec_step.input_names
            and int(enc_h.shape[0]) == 1
            and B > 1
        ):
            enc_h_step = enc_h.repeat(B, 1, 1).contiguous()

        finished = torch.zeros((B,), device=device, dtype=torch.bool)
        if eos_id is not None:
            finished = beam_seqs[:, -1] == int(eos_id)

        # ---- loop
        for _t in range(2, int(self.beam_cfg.max_new_tokens) + 1):
            last_ids = beam_seqs[:, -1:].contiguous()  # [B,1]
            logits, present = self._decoder_step(last_ids, enc_h_step, past)

            logp = F.log_softmax(logits, dim=-1)  # [B,V]

            if eos_id is not None and finished.any():
                eos = int(eos_id)
                logp = torch.where(finished[:, None], torch.full_like(logp, -1e9), logp)
                logp[finished, eos] = 0.0

            cand_scores = beam_scores[:, None] + logp
            V = cand_scores.shape[-1]
            flat = cand_scores.reshape(-1)

            top_flat_scores, top_flat_idx = torch.topk(flat, k=B, dim=-1)
            next_beam = (top_flat_idx // V).to(torch.long)
            next_tok = (top_flat_idx % V).to(torch.long)

            beam_seqs = torch.cat(
                [
                    beam_seqs.index_select(0, next_beam),
                    next_tok.view(B, 1).to(torch.int32),
                ],
                dim=1,
            )
            beam_scores = top_flat_scores

            # reorder and update past
            new_past: Dict[str, torch.Tensor] = {}
            for k, v in present.items():
                pk = k.replace("present_", "past_", 1)
                new_past[pk] = v.index_select(0, next_beam)
            past = new_past

            if eos_id is not None:
                finished = finished.index_select(0, next_beam) | (
                    next_tok == int(eos_id)
                )
                if bool(torch.all(finished)):
                    break

        # ---- final scoring (TRT logic)
        lengths = _beam_lengths_excluding_start(beam_seqs, eos_id)
        final_log_scores = _apply_length_penalty(
            beam_scores, lengths, self.beam_cfg.length_penalty
        )
        final_scores = torch.exp(final_log_scores).clamp_max(1.0)

        # decode on CPU
        seqs_cpu = beam_seqs.detach().cpu().tolist()
        scores_cpu = final_scores.detach().cpu().tolist()

        texts: List[str] = []
        scores: List[float] = []
        for i in range(B):
            texts.append(self.tokenizer.decode(seqs_cpu[i], skip_special_tokens=True))
            scores.append(float(scores_cpu[i]))
        return texts, scores

    @torch.inference_mode()
    def _greedy_decode_local_trt_batch(
        self, enc_h: torch.Tensor
    ) -> Tuple[List[str], List[float]]:
        """
        Greedy decoding fast-path for num_beams == 1.

        Args:
            enc_h: encoder_hidden_states, shape [N, S, D] on CUDA.

        Returns:
            texts:  List[str] length N
            scores: List[float] length N (exp(length-penalized log-prob), clamped to 1.0)
        """
        device = self.device
        N = int(enc_h.shape[0])
        max_new = int(self.beam_cfg.max_new_tokens)
        eos_id = self.beam_cfg.eos_token_id

        # token storage: [N, 1 + max_new] (BOS + generated tokens)
        seqs = torch.full(
            (N, 1 + max_new),
            fill_value=int(self.start_token_id),
            device=device,
            dtype=torch.int32,
        )

        lengths = torch.zeros(
            (N,), device=device, dtype=torch.long
        )  # generated tokens (excl BOS)
        sum_logp = torch.zeros(
            (N,), device=device, dtype=torch.float32
        )  # sum log prob of chosen tokens
        finished = torch.zeros((N,), device=device, dtype=torch.bool)

        # ---- init
        ids = torch.full(
            (N, 1), int(self.start_token_id), device=device, dtype=torch.int32
        )
        logits, present = self._decoder_init(ids, enc_h)  # logits: [N,V]

        next_tok = torch.argmax(logits, dim=-1).to(torch.int32)  # [N]
        seqs[:, 1] = next_tok

        # score update for first token
        logp = F.log_softmax(logits, dim=-1)
        sum_logp += logp.gather(1, next_tok.to(torch.long).view(N, 1)).squeeze(1)
        lengths += 1

        if eos_id is not None:
            finished = next_tok == int(eos_id)

        # rename present -> past
        past = {k.replace("present_", "past_", 1): v for k, v in present.items()}

        # Packed decoding: keep only unfinished items to avoid wasting compute and to handle growing past_len.
        if eos_id is not None:
            active_idx = (
                (~finished).nonzero(as_tuple=False).squeeze(1)
            )  # original indices
        else:
            active_idx = torch.arange(N, device=device, dtype=torch.long)

        if int(active_idx.numel()) > 0:
            enc_a = enc_h.index_select(0, active_idx)
            past_a = {k: v.index_select(0, active_idx) for k, v in past.items()}
        else:
            enc_a = enc_h[:0]
            past_a = {k: v[:0] for k, v in past.items()}

        # ---- loop
        for t in range(2, max_new + 1):
            if int(active_idx.numel()) == 0:
                break

            last_ids = seqs.index_select(0, active_idx)[
                :, t - 1 : t
            ].contiguous()  # [A,1]
            logits_t, present_t = self._decoder_step(
                last_ids, enc_a, past_a
            )  # logits: [A,V]

            tok_t = torch.argmax(logits_t, dim=-1).to(torch.int32)  # [A]
            seqs[active_idx, t] = tok_t

            # score update
            logp_t = F.log_softmax(logits_t, dim=-1)
            sum_logp[active_idx] += logp_t.gather(
                1, tok_t.to(torch.long).view(-1, 1)
            ).squeeze(1)
            lengths[active_idx] += 1

            # prepare past for next step (already for active batch)
            past_next = {
                k.replace("present_", "past_", 1): v for k, v in present_t.items()
            }

            if eos_id is not None:
                new_fin = tok_t == int(eos_id)  # [A]
                finished[active_idx] |= new_fin

                keep = ~new_fin
                if bool(torch.any(keep)):
                    # shrink active batch
                    active_idx = active_idx[keep]
                    enc_a = enc_a[keep]
                    past_a = {k: v[keep] for k, v in past_next.items()}
                else:
                    break
            else:
                # no EOS -> keep all active
                past_a = past_next

        # final score similar to beam: exp(length-penalized log-score)
        final_log_scores = _apply_length_penalty(
            sum_logp, lengths, self.beam_cfg.length_penalty
        )
        final_scores = torch.exp(final_log_scores).clamp_max(1.0)

        # decode on CPU
        seqs_cpu = seqs.detach().cpu().tolist()
        lengths_cpu = lengths.detach().cpu().tolist()
        scores_cpu = final_scores.detach().cpu().tolist()

        texts: List[str] = []
        scores: List[float] = []
        eos = int(eos_id) if eos_id is not None else None

        for i in range(N):
            L = int(lengths_cpu[i])
            ids_i = seqs_cpu[i][: L + 1]  # BOS + L tokens

            if eos is not None:
                # cut at first EOS (exclude BOS position)
                try:
                    eos_pos = ids_i.index(eos, 1)
                    ids_i = ids_i[: eos_pos + 1]
                except ValueError:
                    pass

            texts.append(self.tokenizer.decode(ids_i, skip_special_tokens=True))
            scores.append(float(scores_cpu[i]))

        return texts, scores

    @torch.inference_mode()
    def run_batch_plates(
        self,
        plates_rgb_u8: Sequence[np.ndarray],
        polys_per_plate: Sequence[Sequence[Sequence[Sequence[int]]]],
        *,
        crop_batch: Optional[int] = None,
    ) -> Tuple[List[List[List[str]]], List[List[List[float]]]]:
        """
        Batched TrOCR over multiple plates + their polys.

        Args:
            plates_rgb_u8: list of plate images (P items).
            polys_per_plate: list of polys per plate. len(polys_per_plate)==P.
                            each poly is [[x,y],[x,y],[x,y],[x,y]] in plate coords.
            crop_batch: optional chunk size for crops to avoid VRAM spikes and to respect TRT batch profiles.

        Returns:
            texts_pp:  [P][K_i][num_beams]
            scores_pp: [P][K_i][num_beams]
        """
        P = len(plates_rgb_u8)
        if P == 0:
            return [], []
        if len(polys_per_plate) != P:
            raise ValueError(
                f"len(polys_per_plate)={len(polys_per_plate)} must equal len(plates_rgb_u8)={P}"
            )

        B = int(self.beam_cfg.num_beams)

        # Default crop_batch (you can tune via cfg["trocr"]["crop_batch"])
        if crop_batch is None:
            crop_batch = int(self.cfg.get("trocr", {}).get("crop_batch", 32))
        if crop_batch <= 0:
            crop_batch = 10**9

        # ---- init outputs with correct ragged shapes (aligned to polys)
        texts_pp: List[List[List[str]]] = []
        scores_pp: List[List[List[float]]] = []

        # ---- flatten crops and remember where each crop belongs: (plate_idx, poly_idx)
        flat_crops: List[np.ndarray] = []
        flat_map: List[Tuple[int, int]] = []

        for pi in range(P):
            plate = plates_rgb_u8[pi]
            polys = list(polys_per_plate[pi]) if polys_per_plate[pi] is not None else []

            if plate is None or getattr(plate, "size", 0) == 0:
                texts_pp.append([])
                scores_pp.append([])
                continue

            plate = to_rgb_u8(plate)

            # allocate per-plate outputs aligned to polys
            texts_i: List[List[str]] = [[""] * B for _ in range(len(polys))]
            scores_i: List[List[float]] = [[0.0] * B for _ in range(len(polys))]
            texts_pp.append(texts_i)
            scores_pp.append(scores_i)

            for pj, poly in enumerate(polys):
                # special-case: "use full plate"
                if self._is_full_plate_poly(poly):
                    crop = plate
                else:
                    crop = crop_poly_bbox_rgb_u8(plate, poly, pad=self.crop_pad)

                if crop is None or getattr(crop, "size", 0) == 0:
                    continue
                if crop.shape[0] < 2 or crop.shape[1] < 2:
                    continue

                flat_crops.append(to_rgb_u8(crop))
                flat_map.append((pi, pj))

        N = len(flat_crops)
        if N == 0:
            return texts_pp, scores_pp

        # ---- process in chunks to respect TRT batch profiles and VRAM
        for start in range(0, N, crop_batch):
            end = min(N, start + crop_batch)
            crops_chunk = flat_crops[start:end]
            map_chunk = flat_map[start:end]
            n_chunk = end - start

            # processor -> pixel_values [n_chunk, 3, H, W]
            pv = self.processor(images=crops_chunk, return_tensors="pt").pixel_values
            pv = pv.to(self.device, dtype=torch.float32, non_blocking=True)

            # encoder (try batch; fallback to per-item)
            try:
                enc_h = self._encode(pv)  # [n_chunk, S, D]
            except Exception:
                enc_list = []
                for j in range(n_chunk):
                    enc_list.append(self._encode(pv[j : j + 1]))
                enc_h = torch.cat(enc_list, dim=0)

            # decode + scatter back
            if B <= 1:
                # batched greedy (try); fallback per-item
                try:
                    texts, scores = self._greedy_decode_local_trt_batch(
                        enc_h
                    )  # len n_chunk
                    for j, (pi, pj) in enumerate(map_chunk):
                        texts_pp[pi][pj] = [texts[j]]
                        scores_pp[pi][pj] = [scores[j]]
                except Exception:
                    for j, (pi, pj) in enumerate(map_chunk):
                        t1, s1 = self._greedy_decode_local_trt_batch(enc_h[j : j + 1])
                        texts_pp[pi][pj] = [t1[0]]
                        scores_pp[pi][pj] = [s1[0]]
            else:
                # beam search per crop (encoder still batched)
                for j, (pi, pj) in enumerate(map_chunk):
                    bt, bs = self._beam_search_decode_local_trt(enc_h[j : j + 1])
                    texts_pp[pi][pj] = bt
                    scores_pp[pi][pj] = bs

        return texts_pp, scores_pp

    @torch.inference_mode()
    def run(
        self,
        plate_rgb_u8: np.ndarray,
        polys: Sequence[Sequence[Sequence[int]]],
    ) -> Tuple[List[List[str]], List[List[float]]]:
        texts_pp, scores_pp = self.run_batch_plates([plate_rgb_u8], [polys])
        if not texts_pp:
            return [], []
        return texts_pp[0], scores_pp[0]

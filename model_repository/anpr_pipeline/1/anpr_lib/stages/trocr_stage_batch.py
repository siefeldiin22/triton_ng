# TODO: Enable the batching for plate and crops

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from anpr_lib.utils.boxes import crop_poly_bbox_rgb_u8
from anpr_lib.utils.image import to_rgb_u8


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


# --------------------------- TrOCR Stage (BLS-backed, count=8 Triton models) ---------------------------


class TrOCRStage:
    def __init__(self, cfg: Dict[str, Any], bls=None):
        self.cfg = cfg
        dev_id = int(cfg.get("trocr", {}).get("device_id", 0))
        self.device = torch.device(f"cuda:{dev_id}")
        self.device_id = dev_id

        from transformers import TrOCRProcessor
        from anpr_lib.bls import BLSRunner

        self.bls = bls or BLSRunner()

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

        # Triton model names -- served as standalone TRT models with count=8 GPU instances
        models = cfg.get("models", {})
        self.enc_model = models.get("trocr_encoder", "trocr_encoder")
        self.dec_init_model = models.get("trocr_decoder_init", "trocr_decoder_init")
        self.dec_step_model = models.get("trocr_decoder_step", "trocr_decoder_step")

    def _is_full_plate_poly(self, poly) -> bool:
        return isinstance(poly, np.ndarray)

    @torch.inference_mode()
    def _encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outs = self.bls.infer_torch(
            self.enc_model,
            {"pixel_values": pixel_values.contiguous()},
            ["encoder_hidden_states"],
        )
        return outs["encoder_hidden_states"].to(torch.float32)

    @torch.inference_mode()
    def _decoder_init(
        self, input_ids: torch.Tensor, enc_h: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        outs = self.bls.infer_torch(
            self.dec_init_model,
            {
                "input_ids": input_ids.contiguous(),
                "encoder_hidden_states": enc_h.contiguous(),
            },
            ["logits"] + PRESENT_NAMES,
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
        feed: Dict[str, torch.Tensor] = {"input_ids": input_ids.contiguous()}
        for name, t in past.items():
            feed[name] = t.contiguous()

        outs = self.bls.infer_torch(
            self.dec_step_model,
            feed,
            ["logits"] + PRESENT_NAMES,
        )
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

        ids1 = torch.tensor([[self.start_token_id]], device=device, dtype=torch.int32)
        logits1, present = self._decoder_init(ids1, enc_h)

        logp1 = F.log_softmax(logits1, dim=-1)
        top_logp, top_ids = torch.topk(logp1[0], k=B, dim=-1)

        beam_scores = top_logp.clone()
        beam_seqs = torch.full(
            (B, 1), self.start_token_id, device=device, dtype=torch.int32
        )
        beam_seqs = torch.cat([beam_seqs, top_ids.view(B, 1).to(torch.int32)], dim=1)

        past: Dict[str, torch.Tensor] = {}
        for k, v in present.items():
            pk = k.replace("present_", "past_", 1)
            reps = [B] + [1] * (v.ndim - 1)
            past[pk] = v.repeat(*reps)

        finished = torch.zeros((B,), device=device, dtype=torch.bool)
        if eos_id is not None:
            finished = beam_seqs[:, -1] == int(eos_id)

        for _t in range(2, int(self.beam_cfg.max_new_tokens) + 1):
            last_ids = beam_seqs[:, -1:].contiguous()
            logits, present = self._decoder_step(last_ids, enc_h, past)

            logp = F.log_softmax(logits, dim=-1)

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

        lengths = _beam_lengths_excluding_start(beam_seqs, eos_id)
        final_log_scores = _apply_length_penalty(
            beam_scores, lengths, self.beam_cfg.length_penalty
        )
        final_scores = torch.exp(final_log_scores).clamp_max(1.0)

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
        """Greedy decoding fast-path for num_beams == 1."""
        device = self.device
        N = int(enc_h.shape[0])
        max_new = int(self.beam_cfg.max_new_tokens)
        eos_id = self.beam_cfg.eos_token_id

        seqs = torch.full(
            (N, 1 + max_new),
            fill_value=int(self.start_token_id),
            device=device,
            dtype=torch.int32,
        )
        lengths = torch.zeros((N,), device=device, dtype=torch.long)
        sum_logp = torch.zeros((N,), device=device, dtype=torch.float32)
        finished = torch.zeros((N,), device=device, dtype=torch.bool)

        ids = torch.full(
            (N, 1), int(self.start_token_id), device=device, dtype=torch.int32
        )
        logits, present = self._decoder_init(ids, enc_h)

        next_tok = torch.argmax(logits, dim=-1).to(torch.int32)
        seqs[:, 1] = next_tok

        logp = F.log_softmax(logits, dim=-1)
        sum_logp += logp.gather(1, next_tok.to(torch.long).view(N, 1)).squeeze(1)
        lengths += 1

        if eos_id is not None:
            finished = next_tok == int(eos_id)

        past = {k.replace("present_", "past_", 1): v for k, v in present.items()}

        if eos_id is not None:
            active_idx = (~finished).nonzero(as_tuple=False).squeeze(1)
        else:
            active_idx = torch.arange(N, device=device, dtype=torch.long)

        if int(active_idx.numel()) > 0:
            enc_a = enc_h.index_select(0, active_idx)
            past_a = {k: v.index_select(0, active_idx) for k, v in past.items()}
        else:
            enc_a = enc_h[:0]
            past_a = {k: v[:0] for k, v in past.items()}

        for t in range(2, max_new + 1):
            if int(active_idx.numel()) == 0:
                break

            last_ids = seqs.index_select(0, active_idx)[:, t - 1 : t].contiguous()
            logits_t, present_t = self._decoder_step(last_ids, enc_a, past_a)

            tok_t = torch.argmax(logits_t, dim=-1).to(torch.int32)
            seqs[active_idx, t] = tok_t

            logp_t = F.log_softmax(logits_t, dim=-1)
            sum_logp[active_idx] += logp_t.gather(
                1, tok_t.to(torch.long).view(-1, 1)
            ).squeeze(1)
            lengths[active_idx] += 1

            past_next = {
                k.replace("present_", "past_", 1): v for k, v in present_t.items()
            }

            if eos_id is not None:
                new_fin = tok_t == int(eos_id)
                finished[active_idx] |= new_fin

                keep = ~new_fin
                if bool(torch.any(keep)):
                    active_idx = active_idx[keep]
                    enc_a = enc_a[keep]
                    past_a = {k: v[keep] for k, v in past_next.items()}
                else:
                    break
            else:
                past_a = past_next

        final_log_scores = _apply_length_penalty(
            sum_logp, lengths, self.beam_cfg.length_penalty
        )
        final_scores = torch.exp(final_log_scores).clamp_max(1.0)

        seqs_cpu = seqs.detach().cpu().tolist()
        lengths_cpu = lengths.detach().cpu().tolist()
        scores_cpu = final_scores.detach().cpu().tolist()

        texts: List[str] = []
        scores: List[float] = []
        eos = int(eos_id) if eos_id is not None else None

        for i in range(N):
            L = int(lengths_cpu[i])
            ids_i = seqs_cpu[i][: L + 1]

            if eos is not None:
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
        """
        P = len(plates_rgb_u8)
        if P == 0:
            return [], []
        if len(polys_per_plate) != P:
            raise ValueError(
                f"len(polys_per_plate)={len(polys_per_plate)} must equal len(plates_rgb_u8)={P}"
            )

        B = int(self.beam_cfg.num_beams)

        if crop_batch is None:
            crop_batch = int(self.cfg.get("trocr", {}).get("crop_batch", 32))
        if crop_batch <= 0:
            crop_batch = 10**9

        texts_pp: List[List[List[str]]] = []
        scores_pp: List[List[List[float]]] = []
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

            texts_i: List[List[str]] = [[""] * B for _ in range(len(polys))]
            scores_i: List[List[float]] = [[0.0] * B for _ in range(len(polys))]
            texts_pp.append(texts_i)
            scores_pp.append(scores_i)

            for pj, poly in enumerate(polys):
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

        for start in range(0, N, crop_batch):
            end = min(N, start + crop_batch)
            crops_chunk = flat_crops[start:end]
            map_chunk = flat_map[start:end]
            n_chunk = end - start

            pv = self.processor(images=crops_chunk, return_tensors="pt").pixel_values
            pv = pv.to(self.device, dtype=torch.float32, non_blocking=True)

            try:
                enc_h = self._encode(pv)
            except Exception:
                enc_list = []
                for j in range(n_chunk):
                    enc_list.append(self._encode(pv[j : j + 1]))
                enc_h = torch.cat(enc_list, dim=0)

            if B <= 1:
                try:
                    texts, scores = self._greedy_decode_local_trt_batch(enc_h)
                    for j, (pi, pj) in enumerate(map_chunk):
                        texts_pp[pi][pj] = [texts[j]]
                        scores_pp[pi][pj] = [scores[j]]
                except Exception:
                    for j, (pi, pj) in enumerate(map_chunk):
                        t1, s1 = self._greedy_decode_local_trt_batch(enc_h[j : j + 1])
                        texts_pp[pi][pj] = [t1[0]]
                        scores_pp[pi][pj] = [s1[0]]
            else:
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

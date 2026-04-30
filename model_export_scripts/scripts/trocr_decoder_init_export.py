# RUN USING THIS COMMAND:
#   python3 trocr_decoder_init_export.py --actions export benchmark evaluation
#
# Exports the TrOCR decoder *initialisation* step (no past_key_values).
# This corresponds to the very first decode step where the decoder receives
# only the BOS token and the encoder hidden states, and produces logits plus
# the initial KV-cache (present_key_values).
#
# Self-contained: installs missing Python packages and downloads the TrOCR
# model from HuggingFace automatically.
#
# Required system tool: trtexec (NVIDIA TensorRT)
# Required Python packages (auto-installed if absent):
#   transformers, torch, onnx, onnxruntime-gpu, numpy, huggingface_hub, accelerate

import argparse
import importlib
import json
import logging
import os
import platform
import pprint
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Optional heavy imports                                                        #
# --------------------------------------------------------------------------- #
try:
    import tensorrt as trt
except Exception as _exc:
    trt = None
    _TRT_IMPORT_ERROR = _exc
else:
    _TRT_IMPORT_ERROR = None

try:
    import torch
except Exception as _exc:
    torch = None
    _TORCH_IMPORT_ERROR = _exc
else:
    _TORCH_IMPORT_ERROR = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False


# =========================================================================== #
#  Logging                                                                      #
# =========================================================================== #


def setup_logging(log_path: "str | Path") -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)


# =========================================================================== #
#  Configuration                                                                #
# =========================================================================== #


@dataclass
class DecoderInitConfig:
    model_id: str = "microsoft/trocr-base-printed"
    # Encoder sequence length (577 for TrOCR-base with 384x384 input)
    encoder_seq_len: int = 577
    # Encoder / decoder hidden size
    encoder_hidden_size: int = 768
    # TRT dynamic batch range
    min_batch: int = 1
    opt_batch: int = 1
    max_batch: int = 32
    # Whether to accept int32 input_ids (TRT-friendly; cast to int64 inside)
    input_ids_int32: bool = True


# =========================================================================== #
#  Package / dependency management                                              #
# =========================================================================== #


def _pip_install(packages: List[str]) -> None:
    module_name_overrides = {
        "onnxruntime-gpu": "onnxruntime",
        "onnxruntime": "onnxruntime",
        "Pillow": "PIL",
    }

    def _requirement_name(requirement: str) -> str:
        return re.split(r"[<>=!~\\[]", requirement, maxsplit=1)[0].strip()

    for pkg in packages:
        base_name = _requirement_name(pkg)
        import_name = module_name_overrides.get(base_name, base_name.replace("-", "_"))
        if importlib.util.find_spec(import_name) is None:
            logger.info("Installing missing package: %s", pkg)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pkg])
        else:
            logger.info("Package already installed: %s", pkg)


def ensure_dependencies() -> None:
    _pip_install(
        [
            "transformers",
            "onnx",
            "onnxruntime-gpu",
            "numpy<2",
            "huggingface_hub",
            "accelerate",
        ]
    )


def _resolve_export_device(device_index: int) -> "torch.device":
    """Prefer CUDA, but safely fall back to CPU on unsupported GPU kernels."""
    if torch is None:
        raise ImportError(f"PyTorch unavailable: {_TORCH_IMPORT_ERROR}")
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available for PyTorch; exporting TrOCR ONNX on CPU.")
        return torch.device("cpu")

    try:
        major, minor = torch.cuda.get_device_capability(device_index)
        arch = f"sm_{major}{minor}"
        supported_arches = torch.cuda.get_arch_list()
        if supported_arches and arch not in supported_arches:
            logger.warning(
                "CUDA arch %s is not listed in this PyTorch build (%s). "
                "Trying CUDA export anyway and will fall back to CPU only if runtime probe/export fails.",
                arch,
                supported_arches,
            )
    except Exception as exc:
        logger.warning("Could not validate CUDA arch compatibility: %s", exc)

    try:
        torch.empty(1, device=f"cuda:{device_index}")
        return torch.device("cuda", device_index)
    except Exception as exc:
        logger.warning("CUDA device cuda:%d failed probe (%s). Falling back to CPU export.", device_index, exc)
        return torch.device("cpu")


# =========================================================================== #
#  Model acquisition                                                            #
# =========================================================================== #


def acquire_model(model_id: str, cache_dir: Path, torch_device: "torch.device"):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading TrOCR model '%s' (downloads if not cached)…", model_id)
    processor = TrOCRProcessor.from_pretrained(model_id, cache_dir=str(cache_dir))
    model = VisionEncoderDecoderModel.from_pretrained(model_id, cache_dir=str(cache_dir)).eval().to(torch_device)

    # Ensure decoder_start_token_id is set
    tok = processor.tokenizer
    start_id = model.config.decoder_start_token_id
    if start_id is None:
        start_id = tok.bos_token_id
    if start_id is None:
        start_id = tok.cls_token_id
    if start_id is None:
        raise ValueError("Could not determine decoder_start_token_id.")
    model.config.decoder_start_token_id = int(start_id)
    logger.info("decoder_start_token_id: %d", model.config.decoder_start_token_id)
    return processor, model


# =========================================================================== #
#  Decoder-init wrapper                                                         #
# =========================================================================== #


def _build_decoder_init_wrapper(model, cast_int32: bool, torch_device: "torch.device"):
    """
    Wraps the first decode step.
    Inputs : input_ids (B, T), encoder_hidden_states (B, S, D)
    Outputs: logits (B, T, V), present_0_0, present_0_1, …  (flattened)
    """
    import torch.nn as nn

    class DecoderInitWrapper(nn.Module):
        def __init__(self, m, cast):
            super().__init__()
            self.dec = m.decoder
            self.cast = cast

        def forward(self, input_ids, encoder_hidden_states):
            if self.cast:
                input_ids = input_ids.to(torch.long)
            out = self.dec(
                input_ids=input_ids,
                encoder_hidden_states=encoder_hidden_states,
                use_cache=True,
                return_dict=True,
            )
            flat: List[torch.Tensor] = []
            for layer in out.past_key_values:
                for t in layer:
                    flat.append(t)
            return (out.logits,) + tuple(flat)

    return DecoderInitWrapper(model, cast_int32).eval().to(torch_device)


def _discover_pkv_structure(model, cfg: DecoderInitConfig, torch_device: "torch.device") -> Tuple[int, int]:
    """Run one forward pass to discover num_layers and tensors-per-layer."""
    bos_dtype = torch.int32 if cfg.input_ids_int32 else torch.int64
    bos = torch.tensor([[model.config.decoder_start_token_id]], device=torch_device, dtype=bos_dtype)
    enc = torch.zeros(1, cfg.encoder_seq_len, cfg.encoder_hidden_size, device=torch_device)

    wrapper = _build_decoder_init_wrapper(model, cfg.input_ids_int32, torch_device)
    with torch.no_grad():
        out = wrapper(bos, enc)

    flat_pkv = list(out[1:])
    num_layers = getattr(model.config, "decoder_layers", None)
    if num_layers is None:
        per = 4
        if len(flat_pkv) % per != 0:
            raise RuntimeError(f"Unexpected flat pkv length {len(flat_pkv)}")
        num_layers = len(flat_pkv) // per
        per_layer_n = per
    else:
        num_layers = int(num_layers)
        per_layer_n = len(flat_pkv) // num_layers

    logger.info("Discovered: num_layers=%d, tensors_per_layer=%d", num_layers, per_layer_n)
    return num_layers, per_layer_n


# =========================================================================== #
#  ONNX export                                                                  #
# =========================================================================== #


def export_to_onnx(
    model_id: str,
    cache_dir: Path,
    onnx_path: Path,
    cfg: DecoderInitConfig,
    torch_device: "torch.device",
    opset: int = 17,
) -> Tuple[Path, int, int]:
    """Export decoder_init to ONNX. Returns (onnx_path, num_layers, per_layer_n)."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    _proc, model = acquire_model(model_id, cache_dir, torch_device)
    num_layers, per_layer_n = _discover_pkv_structure(model, cfg, torch_device)
    wrapper = _build_decoder_init_wrapper(model, cfg.input_ids_int32, torch_device)

    bos_dtype = torch.int32 if cfg.input_ids_int32 else torch.int64
    bos = torch.tensor([[model.config.decoder_start_token_id]], device=torch_device, dtype=bos_dtype)
    enc_dummy = torch.zeros(1, cfg.encoder_seq_len, cfg.encoder_hidden_size, device=torch_device)

    out_names = ["logits"]
    for i in range(num_layers):
        for j in range(per_layer_n):
            out_names.append(f"present_{i}_{j}")

    dyn = {
        "input_ids": {0: "batch", 1: "t"},
        "encoder_hidden_states": {0: "batch"},
        "logits": {0: "batch", 1: "t"},
        **{f"present_{i}_{j}": {0: "batch"} for i in range(num_layers) for j in range(per_layer_n)},
    }

    logger.info("Exporting TrOCR decoder_init to ONNX (opset %d)…", opset)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (bos, enc_dummy),
            str(onnx_path),
            input_names=["input_ids", "encoder_hidden_states"],
            output_names=out_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamic_axes=dyn,
        )

    import onnx as onnx_mod

    onnx_mod.checker.check_model(str(onnx_path))

    # Persist structure info alongside ONNX for other scripts to read
    meta_path = onnx_path.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump({"num_layers": num_layers, "per_layer_n": per_layer_n}, f)

    logger.info("ONNX export complete: %s", onnx_path)
    logger.info("=" * 80)
    return onnx_path, num_layers, per_layer_n


def inspect_onnx(onnx_path: Path) -> Tuple[List[str], List[str]]:
    import onnx as onnx_mod

    m = onnx_mod.load(str(onnx_path))
    input_names = [i.name for i in m.graph.input]
    output_names = [o.name for o in m.graph.output]
    logger.info("ONNX inputs:  %s", input_names)
    logger.info("ONNX outputs: %s", output_names)
    return input_names, output_names


def _load_meta(onnx_path: Path) -> Tuple[int, int]:
    meta_path = onnx_path.with_suffix(".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"ONNX metadata file not found: {meta_path}. " "Run with --actions export first.")
    with open(meta_path) as f:
        d = json.load(f)
    return int(d["num_layers"]), int(d["per_layer_n"])


# =========================================================================== #
#  TensorRT engine build                                                        #
# =========================================================================== #


def build_trt_engine(
    onnx_path: Path,
    trt_path: Path,
    cfg: DecoderInitConfig,
    device_index: int,
    precision: str = "fp16",
) -> Path:
    _PRECISION_FLAGS: dict[str, list[str]] = {
        "fp32":  [],
        "fp16":  ["--fp16"],
        "fp8":   ["--fp8"],
        "int8":  ["--int8"],
        "int16": ["--int16"],
    }
    trt_path.parent.mkdir(parents=True, exist_ok=True)

    S, D = cfg.encoder_seq_len, cfg.encoder_hidden_size
    min_s = f"input_ids:{cfg.min_batch}x1,encoder_hidden_states:{cfg.min_batch}x{S}x{D}"
    opt_s = f"input_ids:{cfg.opt_batch}x1,encoder_hidden_states:{cfg.opt_batch}x{S}x{D}"
    max_s = f"input_ids:{cfg.max_batch}x1,encoder_hidden_states:{cfg.max_batch}x{S}x{D}"

    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--minShapes={min_s}",
        f"--optShapes={opt_s}",
        f"--maxShapes={max_s}",
        f"--saveEngine={trt_path}",
        f"--device={device_index}",
        *_PRECISION_FLAGS.get(precision, ["--fp16"]),
        *(
            [
                "--builderOptimizationLevel=0",
                "--avgTiming=1",
            ]
            if os.environ.get("TRT_FAST_MODE") == "1"
            else []
        ),
    ]

    logger.info("Building TensorRT decoder_init engine…")
    logger.info("  Command: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    logger.info("TensorRT engine saved: %s", trt_path)
    logger.info("=" * 80)
    return trt_path


# =========================================================================== #
#  TensorRT inference helper                                                    #
# =========================================================================== #


class TRTInferenceTorch:
    def __init__(self, engine_path: Path, device):
        self.device = device
        self._trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(self._trt_logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        self.is_v3 = hasattr(self.engine, "num_io_tensors")

        if self.is_v3:
            names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.input_names = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
            self.output_names = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        else:
            names = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)]
            self.input_names = [n for i, n in enumerate(names) if self.engine.binding_is_input(i)]
            self.output_names = [n for i, n in enumerate(names) if not self.engine.binding_is_input(i)]

    @staticmethod
    def _trt_dtype_to_torch(dtype) -> "torch.dtype":
        mapping = {
            np.dtype(np.float32): torch.float32,
            np.dtype(np.float16): torch.float16,
            np.dtype(np.int32): torch.int32,
            np.dtype(np.int8): torch.int8,
            np.dtype(np.bool_): torch.bool,
        }
        np_t = np.dtype(trt.nptype(dtype))
        if np_t not in mapping:
            raise TypeError(f"Unsupported TRT dtype: {dtype}")
        return mapping[np_t]

    def infer(self, inputs: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        outputs: Dict[str, "torch.Tensor"] = {}

        if self.is_v3:
            for name, x in inputs.items():
                if not x.is_contiguous():
                    x = x.contiguous()
                self.context.set_input_shape(name, tuple(x.shape))
                self.context.set_tensor_address(name, int(x.data_ptr()))
            for name in self.output_names:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = self._trt_dtype_to_torch(self.engine.get_tensor_dtype(name))
                out = torch.empty(shape, dtype=dtype, device=self.device)
                self.context.set_tensor_address(name, int(out.data_ptr()))
                outputs[name] = out
            ok = self.context.execute_async_v3(stream_handle=stream)
        else:
            bindings = [0] * self.engine.num_bindings
            for name, x in inputs.items():
                if not x.is_contiguous():
                    x = x.contiguous()
                idx = self.engine.get_binding_index(name)
                self.context.set_binding_shape(idx, tuple(x.shape))
                bindings[idx] = int(x.data_ptr())
            for name in self.output_names:
                i = self.engine.get_binding_index(name)
                shape = tuple(self.context.get_binding_shape(i))
                dtype = self._trt_dtype_to_torch(self.engine.get_binding_dtype(i))
                out = torch.empty(shape, dtype=dtype, device=self.device)
                bindings[i] = int(out.data_ptr())
                outputs[name] = out
            ok = self.context.execute_async_v2(bindings=bindings, stream_handle=stream)

        if not ok:
            raise RuntimeError("TensorRT execute failed.")
        torch.cuda.synchronize(self.device)
        return outputs


# =========================================================================== #
#  Benchmark                                                                    #
# =========================================================================== #


def run_benchmark(
    trt_path: Path,
    cfg: DecoderInitConfig,
    device_index: int,
) -> None:
    S, D = cfg.encoder_seq_len, cfg.encoder_hidden_size
    shape = f"input_ids:{cfg.opt_batch}x1,encoder_hidden_states:{cfg.opt_batch}x{S}x{D}"
    cmd = [
        "trtexec",
        "--noDataTransfers",
        "--useCudaGraph",
        "--useSpinWait",
        f"--device={device_index}",
        f"--loadEngine={trt_path}",
        f"--shapes={shape}",
    ]
    logger.info("Running TensorRT decoder_init benchmark…")
    logger.info("  Command: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    logger.info("Benchmark complete.")
    logger.info("=" * 80)


# =========================================================================== #
#  Evaluation                                                                   #
# =========================================================================== #


def run_evaluation(
    trt_path: Path,
    onnx_path: Path,
    model_id: str,
    cache_dir: Path,
    export_dir: Path,
    device_index: int,
    cfg: DecoderInitConfig,
    num_samples: int,
) -> None:
    """Compare decoder_init TRT vs PyTorch reference (logits + KV cache)."""
    if torch is None:
        raise ImportError("PyTorch required.")
    if trt is None:
        raise ImportError("TensorRT required.")

    num_layers, per_layer_n = _load_meta(onnx_path)
    device = torch.device("cuda", device_index)
    _proc, model = acquire_model(model_id, cache_dir, device)
    wrapper = _build_decoder_init_wrapper(model, cfg.input_ids_int32, device)
    trt_runner = TRTInferenceTorch(trt_path, device=device)

    bos_dtype = torch.int32 if cfg.input_ids_int32 else torch.int64
    bos = torch.tensor([[model.config.decoder_start_token_id]], device=device, dtype=bos_dtype)

    logit_mae, logit_cos = [], []
    cache_mae_list = []
    per_sample = []

    logger.info("Evaluating decoder_init on %d random samples…", num_samples)
    for i in range(num_samples):
        enc = torch.randn(1, cfg.encoder_seq_len, cfg.encoder_hidden_size, device=device)

        with torch.no_grad():
            ref_out = wrapper(bos, enc)
        ref_logits = ref_out[0].float().cpu().numpy()
        ref_cache = [t.float().cpu().numpy() for t in ref_out[1:]]

        trt_inputs = {"input_ids": bos, "encoder_hidden_states": enc}
        trt_out = trt_runner.infer(trt_inputs)
        trt_logits = trt_out["logits"].float().cpu().numpy()
        trt_cache = [trt_out[n].float().cpu().numpy() for n in trt_runner.output_names if n != "logits"]

        # logits metrics
        diff_l = np.abs(trt_logits - ref_logits)
        mae_l = float(diff_l.mean())
        a, b = ref_logits.flatten(), trt_logits.flatten()
        cos_l = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        logit_mae.append(mae_l)
        logit_cos.append(cos_l)

        # cache metrics (mean over all tensors)
        cache_mae = float(np.mean([np.abs(r - t).mean() for r, t in zip(ref_cache, trt_cache)]))
        cache_mae_list.append(cache_mae)

        per_sample.append(
            {
                "sample": i,
                "logits_mae": mae_l,
                "logits_cosine": cos_l,
                "cache_mae": cache_mae,
            }
        )

    summary = {
        "model_id": model_id,
        "samples_evaluated": len(per_sample),
        "num_layers": num_layers,
        "per_layer_n": per_layer_n,
        "mean_logits_mae": float(np.mean(logit_mae)) if logit_mae else None,
        "mean_logits_cosine": float(np.mean(logit_cos)) if logit_cos else None,
        "mean_cache_mae": float(np.mean(cache_mae_list)) if cache_mae_list else None,
        "per_sample": per_sample,
    }

    export_dir.mkdir(parents=True, exist_ok=True)
    out_json = export_dir / "trocr_decoder_init_eval_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    printable = {k: v for k, v in summary.items() if k != "per_sample"}
    logger.info("Evaluation summary:\n%s", pprint.pformat(printable))
    logger.info("Full results saved: %s", out_json)
    logger.info("=" * 80)


# =========================================================================== #
#  Environment info                                                             #
# =========================================================================== #


def log_environment_info(device_index: int) -> None:
    logger.info("=" * 80)
    logger.info("Environment")
    logger.info("  Python:   %s", sys.version)
    logger.info("  Platform: %s", platform.platform())
    if torch is not None:
        logger.info("  PyTorch:  %s", torch.__version__)
        logger.info("  CUDA:     %s", torch.cuda.is_available())
        if torch.cuda.is_available():
            logger.info("  Device:   cuda:%d — %s", device_index, torch.cuda.get_device_name(device_index))
    else:
        logger.info("  PyTorch:  not available (%s)", _TORCH_IMPORT_ERROR)
    logger.info("  TensorRT: %s", trt.__version__ if trt else f"not available ({_TRT_IMPORT_ERROR})")
    try:
        import transformers

        logger.info("  transformers: %s", transformers.__version__)
    except Exception:
        logger.info("  transformers: not available")
    logger.info("=" * 80)


# =========================================================================== #
#  Main                                                                         #
# =========================================================================== #


def main(
    device_index: int,
    export_dir: str,
    model_name: str,
    actions: List[str],
    cfg: DecoderInitConfig,
    num_eval_samples: int,
    precision: str,
    opset: int,
) -> None:
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    log_file = export_path / f"{model_name}.log"
    setup_logging(log_file)
    logger.info("Log file: %s", log_file)
    log_environment_info(device_index)

    logger.info("Checking / installing Python dependencies…")
    ensure_dependencies()
    export_device = _resolve_export_device(device_index)
    logger.info("TrOCR decoder_init ONNX export device: %s", export_device)

    cache_dir = export_path / "hf_cache"
    onnx_path = export_path / f"{model_name}.onnx"
    trt_path = export_path / f"{model_name}.engine"

    if "export" in actions:
        export_to_onnx(cfg.model_id, cache_dir, onnx_path, cfg, export_device, opset=opset)
        build_trt_engine(onnx_path, trt_path, cfg, device_index, precision=precision)

    if "benchmark" in actions:
        if not trt_path.exists():
            raise FileNotFoundError(f"TRT engine not found: {trt_path}")
        run_benchmark(trt_path, cfg, device_index)

    if "evaluation" in actions:
        if not trt_path.exists():
            raise FileNotFoundError(f"TRT engine not found: {trt_path}")
        run_evaluation(
            trt_path=trt_path,
            onnx_path=onnx_path,
            model_id=cfg.model_id,
            cache_dir=cache_dir,
            export_dir=export_path,
            device_index=device_index,
            cfg=cfg,
            num_samples=num_eval_samples,
        )


# =========================================================================== #
#  CLI                                                                          #
# =========================================================================== #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export TrOCR decoder_init to TensorRT and evaluate / benchmark it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--export_dir", type=str, default="./exported_models/trocr_decoder_init")
    parser.add_argument("--model_name", type=str, default="decoder_init_b32_fp16")
    parser.add_argument("--model_id", type=str, default="microsoft/trocr-base-printed")
    parser.add_argument("--encoder_seq_len", type=int, default=577, help="Encoder output sequence length (tokens).")
    parser.add_argument("--encoder_hidden_size", type=int, default=768, help="Encoder/decoder hidden size.")
    parser.add_argument("--min_batch", type=int, default=1)
    parser.add_argument("--opt_batch", type=int, default=1)
    parser.add_argument("--max_batch", type=int, default=32)
    parser.add_argument(
        "--input_ids_int32",
        action="store_true",
        default=True,
        help="Accept int32 input_ids (cast to int64 inside; TRT-friendly).",
    )
    parser.add_argument("--no_input_ids_int32", dest="input_ids_int32", action="store_false")
    parser.add_argument("--num_eval_samples", type=int, default=20)
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "fp8", "int8", "int16"],
        default="fp16",
        help="TensorRT engine precision (default: fp16).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast TensorRT build mode (lower optimization/timing iterations).",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--actions",
        nargs="*",
        choices=["export", "benchmark", "evaluation"],
        default=["export"],
    )

    args = parser.parse_args()
    if args.fast:
        os.environ["TRT_FAST_MODE"] = "1"

    cfg = DecoderInitConfig(
        model_id=args.model_id,
        encoder_seq_len=args.encoder_seq_len,
        encoder_hidden_size=args.encoder_hidden_size,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
        input_ids_int32=args.input_ids_int32,
    )

    main(
        device_index=args.device,
        export_dir=args.export_dir,
        model_name=args.model_name,
        actions=args.actions,
        cfg=cfg,
        num_eval_samples=args.num_eval_samples,
        precision=args.precision,
        opset=args.opset,
    )

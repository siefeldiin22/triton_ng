# RUN USING THIS COMMAND:
#   python3 trocr_encoder_export.py --actions export benchmark evaluation
#
# Self-contained script: installs missing Python packages and downloads the
# TrOCR model from HuggingFace.  No manual download step is required.
#
# Required system tool: trtexec (NVIDIA TensorRT)
# Required Python packages (auto-installed if absent):
#   transformers, torch, onnx, onnxruntime-gpu, numpy, Pillow, huggingface_hub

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
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Optional heavy imports — guarded so the CLI prints a useful error            #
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
class EncoderConfig:
    """Encoder-specific TRT shape parameters."""

    model_id: str = "microsoft/trocr-base-printed"
    # Image spatial size (H x W) — TrOCR base uses 384x384
    image_h: int = 384
    image_w: int = 384
    # TRT dynamic batch range
    min_batch: int = 1
    opt_batch: int = 1
    max_batch: int = 32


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
            "Pillow",
            "huggingface_hub",
            "accelerate",
        ]
    )


def _resolve_export_device(device_index: int):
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


def acquire_model(model_id: str, cache_dir: Path, torch_device):
    """Download / load the TrOCR model and processor from HuggingFace."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Loading TrOCR model '%s' (downloads if not cached)…", model_id)
    processor = TrOCRProcessor.from_pretrained(model_id, cache_dir=str(cache_dir))
    model = VisionEncoderDecoderModel.from_pretrained(model_id, cache_dir=str(cache_dir)).eval().to(torch_device)
    logger.info("Model loaded.")
    return processor, model


# =========================================================================== #
#  Encoder wrapper                                                              #
# =========================================================================== #


def _build_encoder_wrapper(model, torch_device):
    """Return a plain nn.Module that runs only the encoder (+ projection if present)."""
    import torch.nn as nn

    class EncoderWrapper(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values: "torch.Tensor") -> "torch.Tensor":
            enc = self.m.encoder(pixel_values=pixel_values).last_hidden_state
            if getattr(self.m, "enc_to_dec_proj", None) is not None:
                enc = self.m.enc_to_dec_proj(enc)
            return enc  # (B, S, D_dec)

    return EncoderWrapper(model).eval().to(torch_device)


# =========================================================================== #
#  ONNX export                                                                  #
# =========================================================================== #


def export_to_onnx(
    model_id: str,
    cache_dir: Path,
    onnx_path: Path,
    cfg: EncoderConfig,
    torch_device,
    opset: int = 17,
) -> Path:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    def _do_export(device):
        _processor, model = acquire_model(model_id, cache_dir, device)
        wrapper = _build_encoder_wrapper(model, device)
        dummy = torch.randn(1, 3, cfg.image_h, cfg.image_w, device=device, dtype=torch.float32)

        logger.info("Exporting TrOCR encoder to ONNX (opset %d)…", opset)
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy,),
                str(onnx_path),
                input_names=["pixel_values"],
                output_names=["encoder_hidden_states"],
                opset_version=opset,
                do_constant_folding=True,
                dynamic_axes={
                    "pixel_values": {0: "batch"},
                    "encoder_hidden_states": {0: "batch"},
                },
            )

    try:
        _do_export(torch_device)
    except RuntimeError as exc:
        msg = str(exc).lower()
        if getattr(torch_device, "type", "") == "cuda" and "no kernel image is available" in msg:
            logger.warning("CUDA export failed with unsupported kernel image. Retrying ONNX export on CPU.")
            _do_export(torch.device("cpu"))
        else:
            raise

    import onnx as onnx_mod

    onnx_mod.checker.check_model(str(onnx_path))
    logger.info("ONNX export complete: %s", onnx_path)
    logger.info("=" * 80)
    return onnx_path


def inspect_onnx(onnx_path: Path) -> Tuple[List[str], List[str]]:
    import onnx as onnx_mod

    m = onnx_mod.load(str(onnx_path))
    input_names = [i.name for i in m.graph.input]
    output_names = [o.name for o in m.graph.output]
    logger.info("ONNX inputs:  %s", input_names)
    logger.info("ONNX outputs: %s", output_names)
    return input_names, output_names


# =========================================================================== #
#  TensorRT engine build                                                        #
# =========================================================================== #


def build_trt_engine(
    onnx_path: Path,
    trt_path: Path,
    cfg: EncoderConfig,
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

    H, W = cfg.image_h, cfg.image_w
    min_s = f"pixel_values:{cfg.min_batch}x3x{H}x{W}"
    opt_s = f"pixel_values:{cfg.opt_batch}x3x{H}x{W}"
    max_s = f"pixel_values:{cfg.max_batch}x3x{H}x{W}"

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

    logger.info("Building TensorRT encoder engine…")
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
    """Minimal TRT runner using torch CUDA buffers."""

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
    cfg: EncoderConfig,
    device_index: int,
) -> None:
    shape = f"pixel_values:{cfg.opt_batch}x3x{cfg.image_h}x{cfg.image_w}"
    cmd = [
        "trtexec",
        "--noDataTransfers",
        "--useCudaGraph",
        "--useSpinWait",
        f"--device={device_index}",
        f"--loadEngine={trt_path}",
        f"--shapes={shape}",
    ]
    logger.info("Running TensorRT encoder benchmark…")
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
    model_id: str,
    cache_dir: Path,
    export_dir: Path,
    device_index: int,
    cfg: EncoderConfig,
    num_samples: int,
) -> None:
    """Compare encoder TRT output vs PyTorch reference on random inputs."""
    if torch is None:
        raise ImportError("PyTorch is required for evaluation.")
    if trt is None:
        raise ImportError("TensorRT is required for evaluation.")

    device = torch.device("cuda", device_index)
    _processor, model = acquire_model(model_id, cache_dir, device)
    wrapper = _build_encoder_wrapper(model, device)
    trt_runner = TRTInferenceTorch(trt_path, device=device)

    mae_list, rmse_list, maxd_list, cos_list = [], [], [], []
    per_sample = []

    logger.info("Evaluating encoder on %d random samples…", num_samples)
    for i in range(num_samples):
        x = torch.randn(1, 3, cfg.image_h, cfg.image_w, device=device)

        with torch.no_grad():
            ref = wrapper(x).float().cpu().numpy()

        trt_out = trt_runner.infer({"pixel_values": x})["encoder_hidden_states"].float().cpu().numpy()

        if ref.shape != trt_out.shape:
            logger.warning("Shape mismatch sample %d: ref %s vs trt %s — skipping.", i, ref.shape, trt_out.shape)
            continue

        diff = np.abs(trt_out - ref)
        mae = float(diff.mean())
        maxd = float(diff.max())
        rmse = float(np.sqrt(np.mean((trt_out - ref) ** 2)))

        # cosine similarity (flatten)
        a, b = ref.flatten(), trt_out.flatten()
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

        mae_list.append(mae)
        maxd_list.append(maxd)
        rmse_list.append(rmse)
        cos_list.append(cos)
        per_sample.append({"sample": i, "mae": mae, "max_abs_diff": maxd, "rmse": rmse, "cosine_similarity": cos})

    summary = {
        "model_id": model_id,
        "samples_evaluated": len(per_sample),
        "input_shape": f"1x3x{cfg.image_h}x{cfg.image_w}",
        "mean_mae": float(np.mean(mae_list)) if mae_list else None,
        "std_mae": float(np.std(mae_list)) if mae_list else None,
        "mean_max_diff": float(np.mean(maxd_list)) if maxd_list else None,
        "mean_rmse": float(np.mean(rmse_list)) if rmse_list else None,
        "mean_cosine_similarity": float(np.mean(cos_list)) if cos_list else None,
        "per_sample": per_sample,
    }

    export_dir.mkdir(parents=True, exist_ok=True)
    out_json = export_dir / "trocr_encoder_eval_summary.json"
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
    cfg: EncoderConfig,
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
    logger.info("TrOCR ONNX export device: %s", export_device)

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
        description="Export TrOCR encoder to TensorRT and evaluate / benchmark it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--export_dir",
        type=str,
        default="./exported_models/trocr_encoder",
        help="Output directory for ONNX, TRT engine, logs, and eval results.",
    )
    parser.add_argument(
        "--model_name", type=str, default="trocr_encoder_b32_fp16", help="Base filename for artefacts."
    )
    parser.add_argument("--model_id", type=str, default="microsoft/trocr-base-printed", help="HuggingFace model ID.")
    parser.add_argument("--image_h", type=int, default=384, help="Input image height.")
    parser.add_argument("--image_w", type=int, default=384, help="Input image width.")
    parser.add_argument("--min_batch", type=int, default=1, help="Minimum batch size.")
    parser.add_argument("--opt_batch", type=int, default=1, help="Optimal batch size.")
    parser.add_argument("--max_batch", type=int, default=32, help="Maximum batch size.")
    parser.add_argument("--num_eval_samples", type=int, default=20, help="Number of random samples for evaluation.")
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
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument(
        "--actions",
        nargs="*",
        choices=["export", "benchmark", "evaluation"],
        default=["export"],
    )

    args = parser.parse_args()
    if args.fast:
        os.environ["TRT_FAST_MODE"] = "1"

    cfg = EncoderConfig(
        model_id=args.model_id,
        image_h=args.image_h,
        image_w=args.image_w,
        min_batch=args.min_batch,
        opt_batch=args.opt_batch,
        max_batch=args.max_batch,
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

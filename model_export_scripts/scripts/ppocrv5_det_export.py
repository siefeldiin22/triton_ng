# RUN USING THIS COMMAND: python3 model_export_scripts/ppocrv5_det_export.py
# --actions export benchmark evaluation
# --export_dir /workspace/exported_models
# --eval_dir /workspace/testing_data/ANPR/Plates
# --onnx_model_dir /workspace/model_export_scripts/onnx_out/ppocrv5_det.onnx
import argparse
import json
import logging
import os
import platform
import pprint
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import tensorrt as trt
except Exception as exc:  # pragma: no cover
    trt = None
    TRT_IMPORT_ERROR = exc
else:
    TRT_IMPORT_ERROR = None

try:
    from transformers import AutoModelForObjectDetection
except Exception as exc:  # pragma: no cover
    AutoModelForObjectDetection = None
    TRANSFORMERS_IMPORT_ERROR = exc
else:
    TRANSFORMERS_IMPORT_ERROR = None

try:
    from transformers import PPOCRV5ServerDetForObjectDetection
except Exception:  # pragma: no cover
    PPOCRV5ServerDetForObjectDetection = None

# NOTE:
# Use these in terminal:
# ! pip install -U paddlex
# ! paddlex --install paddle2onnx
#
# This command cannot be run on Orin.
# It is useful for exporting the ONNX version on AMD architecture.
# !paddlex \
#   --paddle2onnx \
#   --paddle_model_dir ./PP-OCRv5_server_det_infer \
#   --onnx_model_dir ./onnx_out \
#   --opset_version 11
#
# TensorRT build command used by this script:
# !trtexec \
#   --onnx=./inference.onnx \
#   --minShapes=x:1x3x32x32 \
#   --optShapes=x:1x3x320x320 \
#   --maxShapes=x:16x3x320x320 \
#   --saveEngine=./pp_det_16b.trt \
#   --device=0


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False


def setup_logging(log_path: str | Path) -> None:
    log_path = Path(log_path)

    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)


def resolve_trtexec() -> str:
    path = shutil.which("trtexec")
    if not path:
        raise FileNotFoundError(
            "trtexec was not found in PATH. Install TensorRT and ensure trtexec is available."
        )
    return path


@dataclass
class PPDetConfig:
    input_h: int = 320
    input_w: int = 320
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    threshold: float = 0.3


class ImageDataset:
    def __init__(self, root: str | Path, suffixes: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        self.root = Path(root)
        self.images = sorted([p for p in self.root.glob("**/*") if p.suffix.lower() in suffixes])
        if not self.images:
            raise FileNotFoundError(f"No images were found under: {self.root}")

    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self):
        return iter(self.images)


class TRTInferenceTorch:
    """Minimal TensorRT runner using torch CUDA tensors for buffer management."""

    def __init__(self, engine_path: str | Path, device: torch.device):
        if trt is None:
            raise ImportError(f"Failed to import TensorRT Python package: {TRT_IMPORT_ERROR}")
        if device.type != "cuda":
            raise ValueError("TRTInferenceTorch requires a CUDA device.")

        self.device = device
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        engine_path = Path(engine_path)
        if not engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine was not found: {engine_path}")

        with open(engine_path, "rb") as f:
            engine_bytes = f.read()
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create TensorRT execution context.")

        self.is_v3 = hasattr(self.engine, "num_io_tensors")

        if self.is_v3:
            self.tensor_names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
            self.input_names = [
                name for name in self.tensor_names if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            ]
            self.output_names = [
                name for name in self.tensor_names if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
            ]
        else:
            self.tensor_names = [self.engine.get_binding_name(i) for i in range(self.engine.num_bindings)]
            self.input_names = [name for i, name in enumerate(self.tensor_names) if self.engine.binding_is_input(i)]
            self.output_names = [
                name for i, name in enumerate(self.tensor_names) if not self.engine.binding_is_input(i)
            ]

        if len(self.input_names) != 1:
            raise ValueError(f"Expected exactly one input tensor, got: {self.input_names}")
        if len(self.output_names) < 1:
            raise ValueError("Expected at least one output tensor.")

    @staticmethod
    def _torch_dtype_from_trt_dtype(dtype) -> torch.dtype:
        np_dtype = np.dtype(trt.nptype(dtype))
        mapping = {
            np.dtype(np.float32): torch.float32,
            np.dtype(np.float16): torch.float16,
            np.dtype(np.int32): torch.int32,
            np.dtype(np.int8): torch.int8,
            np.dtype(np.bool_): torch.bool,
        }
        if np_dtype not in mapping:
            raise TypeError(f"Unsupported TensorRT dtype: {dtype} / numpy dtype: {np_dtype}")
        return mapping[np_dtype]

    def infer(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        input_name = self.input_names[0]
        if input_name not in inputs:
            raise KeyError(f"Missing input '{input_name}'. Provided inputs: {list(inputs.keys())}")

        x = inputs[input_name]
        if x.device.type != "cuda":
            raise ValueError("Input tensor must be on CUDA.")
        if not x.is_contiguous():
            x = x.contiguous()

        outputs: Dict[str, torch.Tensor] = {}
        stream = torch.cuda.current_stream(device=self.device).cuda_stream

        if self.is_v3:
            self.context.set_input_shape(input_name, tuple(x.shape))
            self.context.set_tensor_address(input_name, int(x.data_ptr()))

            for name in self.output_names:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = self._torch_dtype_from_trt_dtype(self.engine.get_tensor_dtype(name))
                out = torch.empty(shape, dtype=dtype, device=self.device)
                self.context.set_tensor_address(name, int(out.data_ptr()))
                outputs[name] = out

            ok = self.context.execute_async_v3(stream_handle=stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed.")
        else:
            bindings: List[int] = [0] * self.engine.num_bindings
            input_index = self.engine.get_binding_index(input_name)
            self.context.set_binding_shape(input_index, tuple(x.shape))
            bindings[input_index] = int(x.data_ptr())

            for name in self.output_names:
                idx = self.engine.get_binding_index(name)
                shape = tuple(self.context.get_binding_shape(idx))
                dtype = self._torch_dtype_from_trt_dtype(self.engine.get_binding_dtype(idx))
                out = torch.empty(shape, dtype=dtype, device=self.device)
                bindings[idx] = int(out.data_ptr())
                outputs[name] = out

            ok = self.context.execute_async_v2(bindings=bindings, stream_handle=stream)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v2 failed.")

        torch.cuda.synchronize(self.device)
        return outputs


def log_environment_info(device_index: int) -> None:
    logger.info("=" * 100)
    logger.info("Environment information")
    logger.info(f"Python: {sys.version}")
    logger.info(f"Platform: {platform.platform()}")
    logger.info(f"PyTorch: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"CUDA device count: {torch.cuda.device_count()}")
        logger.info(f"Selected device: cuda:{device_index}")
        logger.info(f"Device name: {torch.cuda.get_device_name(device_index)}")
    logger.info(f"TensorRT import ok: {trt is not None}")
    if trt is not None:
        logger.info(f"TensorRT: {trt.__version__}")
    else:
        logger.info(f"TensorRT import error: {TRT_IMPORT_ERROR}")
    logger.info(
        f"Transformers import ok: {AutoModelForObjectDetection is not None or PPOCRV5ServerDetForObjectDetection is not None}"
    )
    if AutoModelForObjectDetection is None and PPOCRV5ServerDetForObjectDetection is None:
        logger.info(f"Transformers import error: {TRANSFORMERS_IMPORT_ERROR}")
    logger.info("=" * 100)


def find_onnx_file(onnx_model_dir: str | Path) -> Path:
    onnx_model_dir = Path(onnx_model_dir)
    if onnx_model_dir.is_file():
        if onnx_model_dir.suffix.lower() != ".onnx":
            raise FileNotFoundError(f"Provided ONNX file does not end with .onnx: {onnx_model_dir}")
        return onnx_model_dir

    candidates = sorted(onnx_model_dir.glob("*.onnx"))
    if not candidates:
        raise FileNotFoundError(f"No ONNX file was found in: {onnx_model_dir}")
    if len(candidates) > 1:
        logger.info(f"Multiple ONNX files found. Using the first one: {candidates[0]}")
    return candidates[0]


def resolve_onnx_path(
    exported_onnx_path: Optional[str | Path],
    onnx_path: Optional[str | Path],
    onnx_model_dir: str | Path,
) -> Path:
    """
    Export-agnostic ONNX resolver:
    1) use the path returned by run_paddle2onnx_export if it returned one,
    2) otherwise use --onnx_path if provided,
    3) otherwise search inside --onnx_model_dir.
    """
    if exported_onnx_path:
        resolved = Path(exported_onnx_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Returned ONNX path does not exist: {resolved}")
        return resolved

    if onnx_path:
        resolved = Path(onnx_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Provided ONNX path does not exist: {resolved}")
        return resolved

    return find_onnx_file(onnx_model_dir)


def download_pp_det_onnx(target_path: Path) -> Path:
    """Discover and download a PP-OCR detector ONNX from Hugging Face."""
    from huggingface_hub import HfApi, hf_hub_download

    seed_candidates = [
        "PaddlePaddle/PP-OCRV5_server_det_safetensors",
        "PaddlePaddle/PP-OCRv5_server_det",
        "PaddlePaddle/PP-OCRv5_server_det_infer",
    ]
    api = HfApi()

    dynamic_candidates: list[str] = []
    for term in ("pp-ocrv5", "ppocrv5", "pp-ocr", "paddleocr"):
        try:
            found = api.list_models(search=term, limit=200)
        except Exception:
            continue
        for model in found:
            model_id = getattr(model, "id", None)
            if model_id:
                low = model_id.lower()
                if "det" in low and ("ocr" in low or "pp" in low):
                    dynamic_candidates.append(model_id)

    seen: set[str] = set()
    candidates: list[str] = []
    for rid in [*seed_candidates, *dynamic_candidates]:
        if rid not in seen:
            seen.add(rid)
            candidates.append(rid)

    def _rank(file_name: str) -> tuple[int, int, str]:
        base = file_name.lower()
        score = 0
        if "det" in base:
            score += 4
        if "ocr" in base:
            score += 2
        if "infer" in base or "inference" in base:
            score += 2
        return (-score, len(base), base)

    for repo_id in candidates:
        try:
            repo_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        except Exception:
            continue

        onnx_files = [
            f for f in repo_files
            if f.lower().endswith(".onnx") and any(k in f.lower() for k in ("det", "ocr", "infer", "inference"))
        ]
        if not onnx_files:
            continue

        onnx_files.sort(key=_rank)
        selected = onnx_files[0]
        logger.info("Auto-downloading pp_det ONNX from %s: %s", repo_id, selected)

        downloaded = hf_hub_download(repo_id=repo_id, filename=selected, repo_type="model")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(Path(downloaded).read_bytes())
        logger.info("Saved pp_det ONNX to: %s", target_path)
        return target_path

    raise RuntimeError(
        "Could not auto-download a pp_det ONNX from known Hugging Face repos. "
        "Pass --onnx_path explicitly if needed."
    )


def load_bgr_image(image_path: str | Path) -> np.ndarray:
    image_path = Path(image_path)
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Failed to read image: {image_path}")
    return image_bgr


def preprocess_bgr_image(image_bgr: np.ndarray, cfg: PPDetConfig) -> np.ndarray:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = cv2.resize(image_rgb, (cfg.input_w, cfg.input_h), interpolation=cv2.INTER_LINEAR)
    image_rgb = image_rgb.astype(np.float32) / 255.0
    image_rgb = (image_rgb - np.asarray(cfg.mean, dtype=np.float32)) / np.asarray(cfg.std, dtype=np.float32)
    image_chw = image_rgb.transpose(2, 0, 1)
    image_nchw = np.expand_dims(image_chw, axis=0)
    return image_nchw.astype(np.float32, copy=False)


def preprocess_image(image_path: str | Path, cfg: PPDetConfig) -> np.ndarray:
    """Convenience wrapper kept so the script has a single-path preprocess function."""
    image_bgr = load_bgr_image(image_path)
    return preprocess_bgr_image(image_bgr, cfg)


def run_paddle2onnx_export(
    paddle_model_dir: str | Path,
    onnx_model_dir: str | Path,
    opset_version: int = 11,
) -> Optional[Path]:
    """
    Run PaddleX export inside Python instead of notebook shell syntax.

    If you comment out the subprocess block in this function and leave it returning None,
    the rest of the script will still work as long as --onnx_path or --onnx_model_dir
    points to an existing ONNX file.
    """
    onnx_model_dir = Path(onnx_model_dir)
    onnx_model_dir.mkdir(parents=True, exist_ok=True)

    paddle_model_dir = Path(paddle_model_dir)
    paddlex_path = shutil.which("paddlex")
    if not paddlex_path or not paddle_model_dir.exists():
        logger.info("Skipping PaddleX export (paddlex missing or paddle model dir not found).")
        return None

    logger.info("Exporting Paddle model to ONNX using PaddleX...")
    result = subprocess.run(
        [
            paddlex_path,
            "--paddle2onnx",
            "--paddle_model_dir",
            str(paddle_model_dir),
            "--onnx_model_dir",
            str(onnx_model_dir),
            "--opset_version",
            str(opset_version),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    logger.info(result.stdout)
    logger.info(result.stderr)

    onnx_file = find_onnx_file(onnx_model_dir)
    logger.info(f"ONNX export complete: {onnx_file}")
    logger.info("=" * 100)
    return onnx_file
    return None


def build_trt_engine(
    onnx_path: str | Path,
    trt_path: str | Path,
    device_index: int,
    min_shape: str = "x:1x3x32x32",
    opt_shape: str = "x:1x3x320x320",
    max_shape: str = "x:16x3x320x320",
    precision: str = "fp16",
) -> Path:
    _PRECISION_FLAGS: dict[str, list[str]] = {
        "fp32":  [],
        "fp16":  ["--fp16"],
        "fp8":   ["--fp8"],
        "int8":  ["--int8"],
        "int16": ["--int16"],
    }
    trt_path = Path(trt_path)
    trt_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Building TensorRT engine from ONNX: {onnx_path}")
    logger.info(f"Saving TensorRT engine at: {trt_path}")
    trtexec = resolve_trtexec()
    result = subprocess.run(
        [
            trtexec,
            f"--onnx={onnx_path}",
            f"--minShapes={min_shape}",
            f"--optShapes={opt_shape}",
            f"--maxShapes={max_shape}",
            f"--saveEngine={trt_path}",
            f"--device={device_index}",
            *_PRECISION_FLAGS.get(precision, ["--fp16"]),
            *(
                [
                    "--builderOptimizationLevel=0",
                    "--minTiming=1",
                    "--avgTiming=1",
                ]
                if os.environ.get("TRT_FAST_MODE") == "1"
                else []
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    logger.info(result.stdout)
    logger.info(result.stderr)
    logger.info("TensorRT engine build complete.")
    logger.info("=" * 100)
    return trt_path


def load_hf_model(hf_model_name: str, device: torch.device):
    if PPOCRV5ServerDetForObjectDetection is not None:
        logger.info(f"Loading HF reference model with PPOCRV5ServerDetForObjectDetection: {hf_model_name}")
        hf_model = PPOCRV5ServerDetForObjectDetection.from_pretrained(hf_model_name)
    elif AutoModelForObjectDetection is not None:
        logger.info(f"Loading HF reference model with AutoModelForObjectDetection: {hf_model_name}")
        hf_model = AutoModelForObjectDetection.from_pretrained(hf_model_name)
    else:
        raise ImportError("transformers is required for HF evaluation. " f"Import error: {TRANSFORMERS_IMPORT_ERROR}")

    hf_model = hf_model.to(device).eval()
    logger.info("HF model loaded.")
    logger.info("=" * 100)
    return hf_model


def extract_hf_raw_map(hf_outputs) -> torch.Tensor:
    if hasattr(hf_outputs, "logits") and hf_outputs.logits is not None:
        return hf_outputs.logits
    if hasattr(hf_outputs, "last_hidden_state") and hf_outputs.last_hidden_state is not None:
        return hf_outputs.last_hidden_state
    if isinstance(hf_outputs, dict):
        if "logits" in hf_outputs and hf_outputs["logits"] is not None:
            return hf_outputs["logits"]
        if "last_hidden_state" in hf_outputs and hf_outputs["last_hidden_state"] is not None:
            return hf_outputs["last_hidden_state"]
    if isinstance(hf_outputs, (tuple, list)) and len(hf_outputs) > 0 and isinstance(hf_outputs[0], torch.Tensor):
        return hf_outputs[0]

    raise AttributeError(
        "HF model output does not contain a usable raw map. "
        "Expected 'logits' for PPOCRV5ServerDetForObjectDetection or 'last_hidden_state' for the base model."
    )


def compute_binary_metrics(ref_bin: np.ndarray, pred_bin: np.ndarray) -> Dict[str, float]:
    ref_bin = ref_bin.astype(np.bool_)
    pred_bin = pred_bin.astype(np.bool_)

    tp = np.logical_and(ref_bin, pred_bin).sum(dtype=np.int64)
    tn = np.logical_and(~ref_bin, ~pred_bin).sum(dtype=np.int64)
    fp = np.logical_and(~ref_bin, pred_bin).sum(dtype=np.int64)
    fn = np.logical_and(ref_bin, ~pred_bin).sum(dtype=np.int64)

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)

    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
    }


def accumulate_metrics(all_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    tp = sum(m["tp"] for m in all_metrics)
    tn = sum(m["tn"] for m in all_metrics)
    fp = sum(m["fp"] for m in all_metrics)
    fn = sum(m["fn"] for m in all_metrics)

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)

    return {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
    }


def run_benchmark(
    trt_path: str | Path,
    device_index: int,
    input_name: str = "x",
    input_h: int = 320,
    input_w: int = 320,
    batch_size: int = 1,
) -> None:
    logger.info("Running TensorRT performance benchmark...")
    cmd = [
        resolve_trtexec(),
        "--noDataTransfers",
        "--useCudaGraph",
        "--useSpinWait",
        f"--device={device_index}",
        f"--loadEngine={trt_path}",
        f"--shapes={input_name}:{batch_size}x3x{input_h}x{input_w}",
    ]
    logger.info("Benchmark command: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    logger.info(result.stdout)
    logger.info(result.stderr)
    logger.info("Performance benchmark complete.")
    logger.info("=" * 100)


def run_evaluation(
    trt_path: str | Path,
    eval_dir: str | Path,
    export_dir: str | Path,
    device_index: int,
    cfg: PPDetConfig,
    hf_model_name: str,
    max_images: Optional[int] = None,
) -> None:
    logger.info("Evaluating TensorRT output against Hugging Face model output...")

    dataset = ImageDataset(eval_dir)
    device = torch.device("cuda", device_index)

    hf_model = load_hf_model(hf_model_name=hf_model_name, device=device)
    trt_model = TRTInferenceTorch(trt_path, device=device)
    trt_input_name = trt_model.input_names[0]
    trt_output_name = trt_model.output_names[0]

    binary_metrics: List[Dict[str, float]] = []
    per_image_summary: List[Dict[str, float | str]] = []
    abs_diffs: List[float] = []
    max_diffs: List[float] = []
    rmse_values: List[float] = []

    image_paths = list(dataset.images)
    if max_images is not None:
        image_paths = image_paths[:max_images]

    for image_path in image_paths:
        input_nchw = preprocess_image(image_path, cfg)
        x_torch = torch.from_numpy(input_nchw).to(device)

        with torch.inference_mode():
            hf_outputs = hf_model(pixel_values=x_torch)
            hf_out = extract_hf_raw_map(hf_outputs).detach().float().cpu().numpy()

        trt_out = trt_model.infer({trt_input_name: x_torch})[trt_output_name].detach().float().cpu().numpy()

        if hf_out.shape != trt_out.shape:
            raise ValueError(f"Shape mismatch for {image_path.name}: HF {hf_out.shape} vs TRT {trt_out.shape}")

        diff = np.abs(trt_out - hf_out)
        abs_diffs.append(float(diff.mean()))
        max_diffs.append(float(diff.max()))
        rmse_values.append(float(np.sqrt(np.mean((trt_out - hf_out) ** 2))))

        ref_bin = hf_out >= cfg.threshold
        pred_bin = trt_out >= cfg.threshold
        current_metrics = compute_binary_metrics(ref_bin, pred_bin)
        binary_metrics.append(current_metrics)

        per_image_summary.append(
            {
                "image": str(image_path),
                "mean_abs_diff": float(diff.mean()),
                "max_abs_diff": float(diff.max()),
                "rmse": float(np.sqrt(np.mean((trt_out - hf_out) ** 2))),
                "pixel_accuracy": current_metrics["accuracy"],
                "pixel_iou": current_metrics["iou"],
            }
        )

    summary_metrics = accumulate_metrics(binary_metrics)

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    with open(export_dir / "ppocrv5_det_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "hf_model_name": hf_model_name,
                "images_evaluated": len(image_paths),
                "mean_abs_diff": float(np.mean(abs_diffs)) if abs_diffs else None,
                "std_abs_diff": float(np.std(abs_diffs)) if abs_diffs else None,
                "mean_max_abs_diff": float(np.mean(max_diffs)) if max_diffs else None,
                "mean_rmse": float(np.mean(rmse_values)) if rmse_values else None,
                "binary_metrics": summary_metrics,
                "per_image_summary": per_image_summary,
            },
            f,
            indent=2,
        )

    logger.info("Evaluation summary:")
    logger.info(
        pprint.pformat(
            {
                "hf_model_name": hf_model_name,
                "images_evaluated": len(image_paths),
                "mean_abs_diff": float(np.mean(abs_diffs)) if abs_diffs else None,
                "std_abs_diff": float(np.std(abs_diffs)) if abs_diffs else None,
                "mean_max_abs_diff": float(np.mean(max_diffs)) if max_diffs else None,
                "mean_rmse": float(np.mean(rmse_values)) if rmse_values else None,
                "binary_metrics": summary_metrics,
            }
        )
    )
    logger.info("Evaluation complete.")
    logger.info("=" * 100)


def main(
    device_index: int,
    export_dir: str,
    model_name: str,
    paddle_model_dir: str,
    onnx_model_dir: str,
    onnx_path: Optional[str],
    eval_dir: str,
    hf_model_name: str,
    actions: List[str],
    input_h: int,
    input_w: int,
    threshold: float,
    max_images: Optional[int],
    benchmark_batch_size: int,
    benchmark_input_name: str,
    precision: str = "fp16",
) -> None:
    if "export" in actions:
        # This prevents silent CPU usage or opaque TensorRT failures later.
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for TensorRT export but no CUDA device is available.")

    cfg = PPDetConfig(input_h=input_h, input_w=input_w, threshold=threshold)

    export_dir_path = Path(export_dir)
    export_dir_path.mkdir(parents=True, exist_ok=True)

    model_stem = Path(model_name).stem
    log_path = export_dir_path / f"{model_stem}.log"
    setup_logging(log_path)
    log_environment_info(device_index)
    logger.info("Logging to: %s", log_path)
    trt_path = export_dir_path / f"{model_stem}.trt"
    exported_onnx_path = None

    if "export" in actions:
        exported_onnx_path = run_paddle2onnx_export(
            paddle_model_dir=paddle_model_dir,
            onnx_model_dir=onnx_model_dir,
            opset_version=11,
        )

        try:
            resolved_onnx_path = resolve_onnx_path(
                exported_onnx_path=exported_onnx_path,
                onnx_path=onnx_path,
                onnx_model_dir=onnx_model_dir,
            )
        except FileNotFoundError:
            resolved_onnx_path = download_pp_det_onnx(export_dir_path / f"{model_stem}.onnx")

        build_trt_engine(
            onnx_path=resolved_onnx_path,
            trt_path=trt_path,
            device_index=device_index,
            min_shape="x:1x3x32x32",
            opt_shape=f"x:1x3x{input_h}x{input_w}",
            max_shape=f"x:16x3x{input_h}x{input_w}",
            precision=precision,
        )

    if "benchmark" in actions:
        if not trt_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found for benchmark: {trt_path}")
        run_benchmark(
            trt_path=trt_path,
            device_index=device_index,
            input_name=benchmark_input_name,
            input_h=input_h,
            input_w=input_w,
            batch_size=benchmark_batch_size,
        )

    if "evaluation" in actions:
        if not trt_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found for evaluation: {trt_path}")
        run_evaluation(
            trt_path=trt_path,
            eval_dir=eval_dir,
            export_dir=export_dir,
            device_index=device_index,
            cfg=cfg,
            hf_model_name=hf_model_name,
            max_images=max_images,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--export_dir",
        type=str,
        default="./exported_models/",
        help="Save directory for TRT and eval outputs.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="pp_det_b16",
        help="Base name for the TensorRT engine file inside export_dir.",
    )
    parser.add_argument(
        "--paddle_model_dir",
        type=str,
        default="./PP-OCRv5_server_det_infer",
        help="Path to Paddle inference model directory.",
    )
    parser.add_argument(
        "--onnx_model_dir",
        type=str,
        default="./onnx_out/",
        help="Directory where PaddleX saves the ONNX model.",
    )
    parser.add_argument(
        "--onnx_path",
        type=str,
        default=None,
        help="Optional direct ONNX file path. Used when export function returns None or export is skipped.",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="./evaluation_data/",
        help="Folder containing evaluation images.",
    )
    parser.add_argument(
        "--hf_model_name",
        type=str,
        default="PaddlePaddle/PP-OCRV5_server_det_safetensors",
        help="HF reference model used during evaluation.",
    )
    parser.add_argument("--input_h", type=int, default=320, help="Preprocess height for TRT / HF evaluation.")
    parser.add_argument("--input_w", type=int, default=320, help="Preprocess width for TRT / HF evaluation.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Threshold used to compare binarized HF and TRT maps.",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Optional cap on the number of evaluation images.",
    )
    parser.add_argument(
        "--benchmark_batch_size",
        type=int,
        default=1,
        help="Batch size used in trtexec benchmark shapes.",
    )
    parser.add_argument(
        "--benchmark_input_name",
        type=str,
        default="x",
        help="Input tensor name used in trtexec benchmark shapes.",
    )
    parser.add_argument(
        "--actions",
        nargs="*",
        choices=["export", "benchmark", "evaluation"],
        default=["export"],
        help="Actions to run.",
    )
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

    args = parser.parse_args()
    if args.fast:
        os.environ["TRT_FAST_MODE"] = "1"
    main(
        device_index=args.device,
        export_dir=args.export_dir,
        model_name=args.model_name,
        paddle_model_dir=args.paddle_model_dir,
        onnx_model_dir=args.onnx_model_dir,
        onnx_path=args.onnx_path,
        eval_dir=args.eval_dir,
        hf_model_name=args.hf_model_name,
        actions=args.actions,
        input_h=args.input_h,
        input_w=args.input_w,
        threshold=args.threshold,
        max_images=args.max_images,
        benchmark_batch_size=args.benchmark_batch_size,
        benchmark_input_name=args.benchmark_input_name,
        precision=args.precision,
    )

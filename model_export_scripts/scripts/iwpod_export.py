# RUN USING THIS COMMAND:
#   python3 iwpod_export.py --actions export benchmark evaluation
#
# The script is self-contained: it installs missing Python packages and downloads
# the IWPOD-NET weights from the bundled local package (or from the public repo
# as a fallback).  No manual download step is required.
#
# Required system tool: trtexec (NVIDIA TensorRT)
# Required Python packages (auto-installed if absent):
#   tensorflow, tf2onnx, onnx, onnxruntime, numpy, opencv-python, torch

import argparse
import importlib
import json
import logging
import os
import platform
import pprint
import subprocess
import sys
import tempfile
from dataclasses import dataclass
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


def setup_logging(log_path: str | Path) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Remove existing log file if it exists to avoid permission issues
    if log_path.exists():
        try:
            log_path.unlink()
        except (PermissionError, OSError) as e:
            logger.warning(f"Could not remove old log file {log_path}: {e}")

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    try:
        fh = logging.FileHandler(log_path, mode="w")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    except (PermissionError, OSError) as e:
        logger.warning(f"Could not open log file {log_path}: {e}. Logging to stdout only.")

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)


# =========================================================================== #
#  Configuration                                                                #
# =========================================================================== #


@dataclass
class IWPodConfig:
    """Preprocessing and detection parameters."""

    # Detection probability threshold
    threshold: float = 0.35
    # Default optimisation shape for trtexec (H x W)
    opt_h: int = 480
    opt_w: int = 640
    # Min / max shapes for TRT dynamic engine
    min_h: int = 16
    min_w: int = 16
    max_h: int = 640
    max_w: int = 640
    # Max batch size for the TRT engine
    max_batch: int = 16
    # TensorRT builder memory/tactic knobs for lower-GPU-memory environments
    trt_workspace_mb: int = 512
    trt_builder_opt_level: int = 2


# =========================================================================== #
#  Package / dependency management                                              #
# =========================================================================== #


def _pip_install(packages: List[str]) -> None:
    """Install a list of PyPI packages via pip if they are not already importable."""
    module_name_overrides = {
        "opencv-python": "cv2",
        "onnxruntime": "onnxruntime",
        "onnxruntime-gpu": "onnxruntime",
        "tf_keras": "tf_keras",
    }
    for pkg in packages:
        base_name = pkg.split("==")[0].split("[")[0]
        import_name = module_name_overrides.get(base_name, base_name.replace("-", "_"))
        if importlib.util.find_spec(import_name) is None:
            logger.info("Installing missing package: %s", pkg)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", pkg])
            # Invalidate import cache after installation so modules can be found
            importlib.invalidate_caches()
        else:
            logger.info("Package already installed: %s", pkg)


def ensure_dependencies() -> None:
    """Install every Python package that this script needs (except TensorRT)."""
    _pip_install(
        [
            "tensorflow==2.16.1",
            "tf_keras",
            "tf2onnx",
            "onnx",
            "onnxruntime==1.18.0",
            "numpy==1.26.4",
            "opencv-python==4.10.0.84",
        ]
    )


# =========================================================================== #
#  Weight acquisition                                                           #
# =========================================================================== #

# The IWPOD-NET weights ship inside the 'iwpodnet' Python package.
# Primary path: install the local copy found next to this script.
# Fallback path: read the H5 / JSON files that are already on disk next to
#                this script (workspace layout).
_WEIGHTS_URLS = {
    "iwpod_net.json": "https://raw.githubusercontent.com/claudiojung/iwpod-net/main/weights/iwpod_net.json",
    "iwpod_net.h5": "https://raw.githubusercontent.com/claudiojung/iwpod-net/main/weights/iwpod_net.h5",
}


def _download_file(url: str, dest: Path) -> None:
    """Download *url* to *dest*, showing progress via logging."""
    import urllib.request

    logger.info("Downloading %s -> %s", url, dest)

    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0 and block_num % 50 == 0:
            downloaded = min(block_num * block_size, total_size)
            pct = downloaded / total_size * 100
            logger.info("  %.1f %%  (%d / %d bytes)", pct, downloaded, total_size)

    urllib.request.urlretrieve(url, str(dest), reporthook=_reporthook)
    logger.info("Download complete: %s (%d bytes)", dest, dest.stat().st_size)


def acquire_weights(out_dir: Path) -> Tuple[Path, Path]:
    """
    Return (json_path, h5_path) for the IWPOD-NET Keras model.

    Files are downloaded from the official GitHub repository the first time
    and cached in *out_dir* for subsequent runs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "iwpod_net.json"
    h5_out = out_dir / "iwpod_net.h5"

    for filename, url in _WEIGHTS_URLS.items():
        dest = out_dir / filename
        if dest.exists():
            logger.info("Weight file already cached: %s", dest)
        else:
            _download_file(url, dest)

    logger.info("Weights ready: %s, %s", json_out, h5_out)
    return json_out, h5_out


# =========================================================================== #
#  Keras model loading                                                          #
# =========================================================================== #


def load_keras_model(json_path: Path, h5_path: Path):
    """Load IWPOD-NET from JSON architecture + H5 weights."""
    # tf_keras is the legacy Keras 2 package required to load old-format model
    # JSON configs in environments running TF 2.16+ (Keras 3).
    try:
        import tf_keras as keras_mod

        logger.info("Using tf_keras (legacy Keras 2 API) to load model.")
    except ImportError:
        import tensorflow as tf

        keras_mod = tf.keras
        logger.info("tf_keras not available; falling back to tf.keras.")

    logger.info("Loading Keras model from: %s + %s", json_path, h5_path)
    with open(json_path, "r", encoding="utf-8") as f:
        model = keras_mod.models.model_from_json(f.read())
    model.load_weights(str(h5_path))
    model.trainable = False
    logger.info("Keras model loaded.  Input: %s  Output: %s", model.input_shape, model.output_shape)
    return model


# =========================================================================== #
#  ONNX export                                                                  #
# =========================================================================== #


def export_to_onnx(
    json_path: Path,
    h5_path: Path,
    onnx_path: Path,
    opset: int = 15,
) -> Path:
    """
    Export the IWPOD-NET Keras model to ONNX via tf2onnx.

    The model has dynamic spatial dimensions (H, W), so we use an explicit
    input signature with None for those axes.
    """
    import tensorflow as tf
    import tf2onnx
    import onnx as onnx_mod

    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Exporting IWPOD-NET to ONNX (opset %d)…", opset)
    model = load_keras_model(json_path, h5_path)

    # Dynamic H / W so the engine supports arbitrary resolutions at run-time
    spec = (tf.TensorSpec([None, None, None, 3], tf.float32, name="input"),)

    def _convert():
        return tf2onnx.convert.from_keras(
            model,
            input_signature=spec,
            opset=opset,
            output_path=str(onnx_path),
        )

    try:
        onnx_model, _ = _convert()
    except RuntimeError as exc:
        err = str(exc)
        if "CUDA Runtime error" not in err and "Error loading CUDA libraries" not in err:
            raise
        logger.warning(
            "TensorFlow GPU runtime is unavailable; retrying ONNX export on CPU. "
            "TensorRT engine build still runs on GPU via trtexec."
        )
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        onnx_model, _ = _convert()

    # Validate
    onnx_mod.checker.check_model(onnx_model)
    logger.info("ONNX export complete: %s", onnx_path)
    logger.info("=" * 80)
    return onnx_path


def inspect_onnx(onnx_path: Path) -> Tuple[List[str], List[str]]:
    """Return (input_names, output_names) of an ONNX model."""
    import onnx as onnx_mod

    model = onnx_mod.load(str(onnx_path))
    input_names = [inp.name for inp in model.graph.input]
    output_names = [out.name for out in model.graph.output]
    logger.info("ONNX inputs:  %s", input_names)
    logger.info("ONNX outputs: %s", output_names)
    return input_names, output_names


# =========================================================================== #
#  TensorRT engine build                                                        #
# =========================================================================== #


def build_trt_engine(
    onnx_path: Path,
    trt_path: Path,
    cfg: IWPodConfig,
    device_index: int,
    precision: str = "fp16",
) -> Path:
    """Build a TensorRT engine with dynamic batch and spatial shapes."""
    _PRECISION_FLAGS: dict[str, list[str]] = {
        "fp32":  [],
        "fp16":  ["--fp16"],
        "fp8":   ["--fp8"],
        "int8":  ["--int8"],
        "int16": ["--int16"],
    }
    trt_path.parent.mkdir(parents=True, exist_ok=True)

    input_name = inspect_onnx(onnx_path)[0][0]  # first input tensor name

    min_shape = f"{input_name}:1x{cfg.min_h}x{cfg.min_w}x3"
    opt_shape = f"{input_name}:1x{cfg.opt_h}x{cfg.opt_w}x3"
    max_shape = f"{input_name}:{cfg.max_batch}x{cfg.max_h}x{cfg.max_w}x3"

    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--minShapes={min_shape}",
        f"--optShapes={opt_shape}",
        f"--maxShapes={max_shape}",
        f"--memPoolSize=workspace:{cfg.trt_workspace_mb}",
        f"--builderOptimizationLevel={cfg.trt_builder_opt_level}",
        f"--saveEngine={trt_path}",
        f"--device={device_index}",
        *_PRECISION_FLAGS.get(precision, ["--fp16"]),
        *(
            ["--minTiming=1", "--avgTiming=1"]
            if os.environ.get("TRT_FAST_MODE") == "1"
            else []
        ),
    ]

    logger.info("Building TensorRT engine…")
    logger.info("  Command: %s", " ".join(cmd))

    result = subprocess.run(cmd)
    
    if result.returncode != 0:
        error_msg = f"trtexec failed with exit code {result.returncode}"
        raise RuntimeError(error_msg)
    
    logger.info("TensorRT engine saved: %s", trt_path)
    logger.info("=" * 80)
    return trt_path


# =========================================================================== #
#  TensorRT inference (torch buffers)                                           #
# =========================================================================== #


class TRTInferenceTorch:
    """Run a TensorRT engine using torch CUDA tensors (NHWC-friendly)."""

    def __init__(self, engine_path: Path, device):
        if trt is None:
            raise ImportError(f"TensorRT is not available: {_TRT_IMPORT_ERROR}")
        if torch is None:
            raise ImportError(f"PyTorch is not available: {_TORCH_IMPORT_ERROR}")
        if device.type != "cuda":
            raise ValueError("TRTInferenceTorch requires a CUDA device.")

        self.device = device
        self._trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(self._trt_logger)

        engine_path = Path(engine_path)
        if not engine_path.exists():
            raise FileNotFoundError(f"TRT engine not found: {engine_path}")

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
        input_name = self.input_names[0]
        x = inputs[input_name]
        if not x.is_contiguous():
            x = x.contiguous()

        stream = torch.cuda.current_stream(self.device).cuda_stream
        outputs: Dict[str, "torch.Tensor"] = {}

        if self.is_v3:
            self.context.set_input_shape(input_name, tuple(x.shape))
            self.context.set_tensor_address(input_name, int(x.data_ptr()))
            for name in self.output_names:
                shape = tuple(self.context.get_tensor_shape(name))
                dtype = self._trt_dtype_to_torch(self.engine.get_tensor_dtype(name))
                out = torch.empty(shape, dtype=dtype, device=self.device)
                self.context.set_tensor_address(name, int(out.data_ptr()))
                outputs[name] = out
            ok = self.context.execute_async_v3(stream_handle=stream)
        else:
            bindings = [0] * self.engine.num_bindings
            idx = self.engine.get_binding_index(input_name)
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
#  Image dataset                                                                #
# =========================================================================== #


class ImageDataset:
    _SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.images = sorted(p for p in self.root.glob("**/*") if p.suffix.lower() in self._SUFFIXES)
        if not self.images:
            raise FileNotFoundError(f"No images found under: {self.root}")

    def __len__(self) -> int:
        return len(self.images)

    def __iter__(self):
        return iter(self.images)


# =========================================================================== #
#  Pre-processing                                                               #
# =========================================================================== #


def preprocess_image(
    image_path: Path,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    """
    Load an image and prepare a 1xHxWx3 float32 NHWC tensor (values in [0, 1]).

    The spatial dimensions are padded to multiples of 16 (IWPOD's network stride)
    before resizing so TRT shape constraints are always respected.
    """
    import cv2

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Ensure dimensions are multiples of 16 (network stride)
    h = target_h + (target_h % 16 != 0) * (16 - target_h % 16)
    w = target_w + (target_w % 16 != 0) * (16 - target_w % 16)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    img = img.astype(np.float32) / 255.0  # scale to [0, 1]
    return np.expand_dims(img, axis=0)  # 1 x H x W x 3


# =========================================================================== #
#  Benchmark                                                                    #
# =========================================================================== #


def run_benchmark(
    trt_path: Path,
    cfg: IWPodConfig,
    device_index: int,
    input_name: str = "input",
) -> None:
    """Run trtexec latency / throughput benchmark at the optimal shape."""
    h, w = cfg.opt_h, cfg.opt_w
    shape = f"{input_name}:1x{h}x{w}x3"

    cmd = [
        "trtexec",
        "--noDataTransfers",
        "--useCudaGraph",
        "--useSpinWait",
        f"--device={device_index}",
        f"--loadEngine={trt_path}",
        f"--shapes={shape}",
    ]
    logger.info("Running TensorRT benchmark…")
    logger.info("  Command: %s", " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    logger.info(result.stdout)
    if result.stderr:
        logger.info(result.stderr)
    logger.info("Benchmark complete.")
    logger.info("=" * 80)


# =========================================================================== #
#  Metrics helpers                                                              #
# =========================================================================== #


def _pixel_metrics(ref_bin: np.ndarray, pred_bin: np.ndarray) -> Dict[str, float]:
    ref = ref_bin.astype(np.bool_)
    pred = pred_bin.astype(np.bool_)
    tp = int(np.logical_and(ref, pred).sum())
    tn = int(np.logical_and(~ref, ~pred).sum())
    fp = int(np.logical_and(~ref, pred).sum())
    fn = int(np.logical_and(ref, ~pred).sum())
    total = tp + tn + fp + fn
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / max(total, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": tp / max(tp + fp + fn, 1),
    }


def _accumulate_pixel_metrics(all_m: List[Dict]) -> Dict[str, float]:
    tp = sum(m["tp"] for m in all_m)
    tn = sum(m["tn"] for m in all_m)
    fp = sum(m["fp"] for m in all_m)
    fn = sum(m["fn"] for m in all_m)
    total = tp + tn + fp + fn
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / max(total, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": tp / max(tp + fp + fn, 1),
    }


def _detection_overlap(ref_dets: int, trt_dets: int) -> Dict[str, float]:
    """Simple count-level detection agreement metrics."""
    agreed = min(ref_dets, trt_dets)
    return {
        "ref_detections": ref_dets,
        "trt_detections": trt_dets,
        "agreed_count": agreed,
        "detection_match": float(ref_dets == trt_dets),
    }


def _decode_prob_map(output: np.ndarray, threshold: float) -> int:
    """Count the number of detections from a raw IWPOD output map."""
    prob_map = np.squeeze(output, axis=0)[..., 0]  # H' x W'
    return int((prob_map >= threshold).sum())


# =========================================================================== #
#  Evaluation                                                                   #
# =========================================================================== #


def run_evaluation(
    trt_path: Path,
    json_path: Path,
    h5_path: Path,
    eval_dir: Path,
    export_dir: Path,
    device_index: int,
    cfg: IWPodConfig,
    eval_h: int,
    eval_w: int,
    max_images: Optional[int],
) -> None:
    """
    Compare IWPOD-NET TensorRT output against the original Keras model output.

    Metrics reported per image and as dataset-level aggregates:
      • Raw output map: MAE, max-abs-diff, RMSE
      • Probability channel: pixel-level precision / recall / F1 / IoU
        after binarisation at ``cfg.threshold``
      • Detection-level: whether the two models agree on the number of detections
    """
    import tensorflow as tf

    if torch is None:
        raise ImportError("PyTorch is required for TRT inference evaluation.")

    dataset = ImageDataset(eval_dir)
    device = torch.device("cuda", device_index)

    keras_model = load_keras_model(json_path, h5_path)
    trt_runner = TRTInferenceTorch(trt_path, device=device)
    trt_in_name = trt_runner.input_names[0]
    trt_out_name = trt_runner.output_names[0]

    per_image: List[Dict] = []
    pixel_metrics_list: List[Dict] = []
    mae_list: List[float] = []
    rmse_list: List[float] = []
    maxd_list: List[float] = []
    det_match_list: List[float] = []

    paths = list(dataset.images)
    if max_images is not None:
        paths = paths[:max_images]

    logger.info("Evaluating on %d images …", len(paths))

    for image_path in paths:
        x_np = preprocess_image(image_path, eval_h, eval_w)  # 1xHxWx3 float32
        x_tf = tf.constant(x_np)

        # Keras reference
        keras_out = keras_model.predict(x_np, verbose=0).astype(np.float32)  # 1xH'xW'x7

        # TRT inference
        x_torch = torch.from_numpy(x_np).to(device)
        trt_out = trt_runner.infer({trt_in_name: x_torch})[trt_out_name].detach().float().cpu().numpy()

        if keras_out.shape != trt_out.shape:
            logger.warning(
                "Shape mismatch on %s: Keras %s vs TRT %s — skipping.",
                image_path.name,
                keras_out.shape,
                trt_out.shape,
            )
            continue

        # ── continuous-output metrics ─────────────────────────────────────────
        diff = np.abs(trt_out - keras_out)
        mae = float(diff.mean())
        maxd = float(diff.max())
        rmse = float(np.sqrt(np.mean((trt_out - keras_out) ** 2)))

        mae_list.append(mae)
        maxd_list.append(maxd)
        rmse_list.append(rmse)

        # ── probability-map (channel 0) binary metrics ────────────────────────
        ref_prob = keras_out[..., 0]
        pred_prob = trt_out[..., 0]
        pm = _pixel_metrics(ref_prob >= cfg.threshold, pred_prob >= cfg.threshold)
        pixel_metrics_list.append(pm)

        # ── detection-count agreement ─────────────────────────────────────────
        ref_n = _decode_prob_map(keras_out, cfg.threshold)
        trt_n = _decode_prob_map(trt_out, cfg.threshold)
        dm = _detection_overlap(ref_n, trt_n)
        det_match_list.append(dm["detection_match"])

        per_image.append(
            {
                "image": str(image_path.name),
                "mae": mae,
                "max_abs_diff": maxd,
                "rmse": rmse,
                "pixel_accuracy": pm["accuracy"],
                "pixel_iou": pm["iou"],
                "pixel_f1": pm["f1"],
                "ref_detections": ref_n,
                "trt_detections": trt_n,
                "det_match": dm["detection_match"],
            }
        )

    # ── aggregate metrics ─────────────────────────────────────────────────────
    agg_pixel = _accumulate_pixel_metrics(pixel_metrics_list) if pixel_metrics_list else {}
    summary = {
        "images_evaluated": len(per_image),
        "eval_resolution": f"{eval_h}x{eval_w}",
        "threshold": cfg.threshold,
        "mean_mae": float(np.mean(mae_list)) if mae_list else None,
        "std_mae": float(np.std(mae_list)) if mae_list else None,
        "mean_max_diff": float(np.mean(maxd_list)) if maxd_list else None,
        "mean_rmse": float(np.mean(rmse_list)) if rmse_list else None,
        "detection_match_rate": float(np.mean(det_match_list)) if det_match_list else None,
        "pixel_metrics": agg_pixel,
        "per_image": per_image,
    }

    export_dir.mkdir(parents=True, exist_ok=True)
    out_json = export_dir / "iwpod_eval_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    printable = {k: v for k, v in summary.items() if k != "per_image"}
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
        import tensorflow as tf

        logger.info("  TensorFlow: %s", tf.__version__)
    except Exception:
        logger.info("  TensorFlow: not available")
    try:
        import tf2onnx

        logger.info("  tf2onnx:    %s", tf2onnx.__version__)
    except Exception:
        logger.info("  tf2onnx:    not available")
    logger.info("=" * 80)


# =========================================================================== #
#  Main entry point                                                             #
# =========================================================================== #


def main(
    device_index: int,
    export_dir: str,
    model_name: str,
    eval_dir: str,
    actions: List[str],
    cfg: IWPodConfig,
    eval_h: int,
    eval_w: int,
    max_images: Optional[int],
    precision: str,
    opset: int,
) -> None:
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    log_file = export_path / f"{model_name}.log"
    setup_logging(log_file)
    logger.info("Log file: %s", log_file)

    log_environment_info(device_index)

    # ── 0. ensure Python dependencies are installed ──────────────────────────
    logger.info("Checking / installing Python dependencies…")
    ensure_dependencies()

    # ── 1. acquire weights ───────────────────────────────────────────────────
    weights_dir = export_path / "weights"
    json_path, h5_path = acquire_weights(weights_dir)

    trt_path = export_path / f"{model_name}.engine"
    onnx_path = export_path / f"{model_name}.onnx"

    # ── 2. export ────────────────────────────────────────────────────────────
    if "export" in actions:
        export_to_onnx(json_path, h5_path, onnx_path, opset=opset)
        build_trt_engine(onnx_path, trt_path, cfg, device_index, precision=precision)

    # ── 3. benchmark ─────────────────────────────────────────────────────────
    if "benchmark" in actions:
        if not trt_path.exists():
            raise FileNotFoundError(f"TRT engine not found for benchmark: {trt_path}")
        # Discover the actual input tensor name from the ONNX file
        if onnx_path.exists():
            input_name = inspect_onnx(onnx_path)[0][0]
        else:
            input_name = "input"
        run_benchmark(trt_path, cfg, device_index, input_name=input_name)

    # ── 4. evaluation ─────────────────────────────────────────────────────────
    if "evaluation" in actions:
        if not trt_path.exists():
            raise FileNotFoundError(f"TRT engine not found for evaluation: {trt_path}")
        run_evaluation(
            trt_path=trt_path,
            json_path=json_path,
            h5_path=h5_path,
            eval_dir=Path(eval_dir),
            export_dir=export_path,
            device_index=device_index,
            cfg=cfg,
            eval_h=eval_h,
            eval_w=eval_w,
            max_images=max_images,
        )


# =========================================================================== #
#  CLI                                                                          #
# =========================================================================== #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export IWPOD-NET to TensorRT and evaluate / benchmark it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--export_dir",
        type=str,
        default="./exported_models/iwpod",
        help="Output directory for weights, ONNX, TRT engine, logs, and eval results.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="iwpod_bs16_480x640",
        help="Base filename for the TRT engine and ONNX artefacts.",
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        default="./iwpod/test_data",
        help="Directory of evaluation images (searched recursively).",
    )
    parser.add_argument("--eval_h", type=int, default=480, help="Image height (pixels) used for evaluation inference.")
    parser.add_argument("--eval_w", type=int, default=640, help="Image width  (pixels) used for evaluation inference.")
    parser.add_argument("--opt_h", type=int, default=480, help="Optimisation shape height for TensorRT.")
    parser.add_argument("--opt_w", type=int, default=640, help="Optimisation shape width for TensorRT.")
    parser.add_argument("--max_h", type=int, default=640, help="Maximum spatial height for the dynamic TRT engine.")
    parser.add_argument("--max_w", type=int, default=640, help="Maximum spatial width for the dynamic TRT engine.")
    parser.add_argument("--max_batch", type=int, default=16, help="Maximum batch size for the dynamic TRT engine.")
    parser.add_argument(
        "--trt_workspace_mb",
        type=int,
        default=512,
        help="TensorRT workspace memory pool limit in MB (lower reduces build-time memory usage).",
    )
    parser.add_argument(
        "--trt_builder_opt_level",
        type=int,
        default=2,
        choices=[0, 1, 2, 3, 4, 5],
        help="TensorRT builder optimization level (lower usually uses less build memory).",
    )
    parser.add_argument("--threshold", type=float, default=0.35, help="Detection probability threshold.")
    parser.add_argument(
        "--max_images", type=int, default=None, help="Cap the number of evaluation images (None = use all)."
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
    parser.add_argument("--opset", type=int, default=15, help="ONNX opset version for tf2onnx export.")
    parser.add_argument(
        "--actions",
        nargs="*",
        choices=["export", "benchmark", "evaluation"],
        default=["export"],
        help="Which pipeline stages to run.",
    )

    args = parser.parse_args()

    if args.fast:
        os.environ["TRT_FAST_MODE"] = "1"

    cfg = IWPodConfig(
        threshold=args.threshold,
        opt_h=args.opt_h,
        opt_w=args.opt_w,
        max_h=args.max_h,
        max_w=args.max_w,
        max_batch=args.max_batch,
        trt_workspace_mb=args.trt_workspace_mb,
        trt_builder_opt_level=args.trt_builder_opt_level,
    )

    main(
        device_index=args.device,
        export_dir=args.export_dir,
        model_name=args.model_name,
        eval_dir=args.eval_dir,
        actions=args.actions,
        cfg=cfg,
        eval_h=args.eval_h,
        eval_w=args.eval_w,
        max_images=args.max_images,
        precision=args.precision,
        opset=args.opset,
    )

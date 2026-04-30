import numpy as np
import cv2
import json
from concurrent.futures import ThreadPoolExecutor
import triton_python_backend_utils as pb_utils

_H, _W = 224, 224
_SCALE = (1.0 / 255.0) / np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
_SHIFT = (-np.array([0.485, 0.456, 0.406], dtype=np.float32) / np.array([0.229, 0.224, 0.225], dtype=np.float32)).reshape(1, 1, 3)


def _process_one(frames: np.ndarray) -> np.ndarray:
    """frames: (T, H, W, C) uint8 → (C, T, H, W) float32"""
    T = frames.shape[0]
    scratch = np.empty((T, _H, _W, 3), dtype=np.float32)
    for t in range(T):
        cv2.resize(frames[t], (_W, _H), dst=scratch[t], interpolation=cv2.INTER_LINEAR)
    scratch *= _SCALE
    scratch += _SHIFT
    return scratch.transpose(3, 0, 1, 2)  # (C, T, H, W)


def _process_request(request):
    frames = pb_utils.get_input_tensor_by_name(request, "frames").as_numpy()
    # frames shape from Triton: (B, T, H, W, C) where B is the dynamic batch dim
    B, T, H, W, C = frames.shape
    out = np.empty((B, 3, T, _H, _W), dtype=np.float32)
    for b in range(B):
        out[b] = _process_one(frames[b])
    return pb_utils.InferenceResponse(
        output_tensors=[pb_utils.Tensor("pixel_values", out)]
    )


class TritonPythonModel:

    def initialize(self, args: dict) -> None:
        params = json.loads(args.get("model_config", "{}")).get("parameters", {})
        max_workers = int(params.get("max_workers", {}).get("string_value", "3"))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="videomae_prep",
        )
        # Warmup: page-fault buffers and prime cv2 resize path
        dummy = np.zeros((1, 16, 480, 640, 3), dtype=np.uint8)
        _process_one(dummy[0])

    def execute(self, requests) -> list:
        return list(self._executor.map(_process_request, requests))

    def finalize(self) -> None:
        self._executor.shutdown(wait=True)
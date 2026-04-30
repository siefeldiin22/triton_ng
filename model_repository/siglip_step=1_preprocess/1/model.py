from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import List

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import triton_python_backend_utils as pb_utils  # type: ignore[import-not-found]

_SIZE = (384, 384)
# Fused scale: /255 then (x-0.5)/0.5  →  x*(2/255) - 1
_SCALE = np.float32(2.0 / 255.0)
_SHIFT = np.float32(-1.0)


def _preprocess(frame: np.ndarray) -> np.ndarray:
    """HWC uint8 [1,H,W,3] or [H,W,3] → (1,3,384,384) float32 in [-1, 1]."""
    if frame.ndim == 4:
        frame = frame[0]
    resized = cv2.resize(frame, _SIZE, interpolation=cv2.INTER_CUBIC)
    x = resized.astype(np.float32) * _SCALE + _SHIFT
    return np.ascontiguousarray(x.transpose(2, 0, 1)[np.newaxis], dtype=np.float32)


def _process_request(request) -> "pb_utils.InferenceResponse":
    frame = pb_utils.get_input_tensor_by_name(request, "frame").as_numpy()
    pixel_values = _preprocess(frame)
    return pb_utils.InferenceResponse(
        output_tensors=[pb_utils.Tensor("pixel_values", pixel_values)]
    )


class TritonPythonModel:

    def initialize(self, args: dict) -> None:
        params = json.loads(args.get("model_config", "{}")).get("parameters", {})
        max_workers = int(params.get("max_workers", {}).get("string_value", "4"))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="siglip_prep",
        )
        # Warmup cv2 and NumPy paths
        dummy = np.zeros((384, 384, 3), dtype=np.uint8)
        _preprocess(dummy)

    def execute(self, requests) -> List["pb_utils.InferenceResponse"]:
        return list(self._executor.map(_process_request, requests))

    def finalize(self) -> None:
        self._executor.shutdown(wait=True)

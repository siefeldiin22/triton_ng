from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import List

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import triton_python_backend_utils as pb_utils  # type: ignore[import-not-found]


def _process_request(request) -> "pb_utils.InferenceResponse":
    frame = pb_utils.get_input_tensor_by_name(request, "frame").as_numpy()  # [1,H,W,3]
    if frame.ndim == 4:
        frame = frame[0]
    orig_h, orig_w = frame.shape[0], frame.shape[1]
    resized = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR)
    pixel_values = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis]  # [1,3,640,640]
    orig_target_sizes = np.array([[orig_h, orig_w]], dtype=np.int32)
    return pb_utils.InferenceResponse(
        output_tensors=[
            pb_utils.Tensor("pixel_values", pixel_values),
            pb_utils.Tensor("orig_target_sizes", orig_target_sizes),
        ]
    )


class TritonPythonModel:

    def initialize(self, args: dict) -> None:
        params = json.loads(args.get("model_config", "{}")).get("parameters", {})
        max_workers = int(params.get("max_workers", {}).get("string_value", "4"))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="dfine_prep",
        )
        # Warmup cv2 path
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.resize(dummy, (640, 640))

    def execute(self, requests) -> List["pb_utils.InferenceResponse"]:
        return list(self._executor.map(_process_request, requests))

    def finalize(self) -> None:
        self._executor.shutdown(wait=True)
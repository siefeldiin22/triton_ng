from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import triton_python_backend_utils as pb_utils  # type: ignore[import-not-found]


def ultralytics_letterbox(
    im: np.ndarray,
    new_shape=(640, 640),
    color=(114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scale_up: bool = True,
    stride: int = 32,
    center: bool = True,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Ultralytics-style LetterBox for HWC image (BGR). Returns (img, ratio, (padx, pady))."""
    shape = im.shape[:2]  # (h, w)

    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scale_up:
        r = min(r, 1.0)

    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)

    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    if auto:
        dw %= stride
        dh %= stride

    if scale_fill:
        dw, dh = 0, 0
        new_unpad = (new_shape[1], new_shape[0])

    if center:
        dw /= 2
        dh /= 2
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
    else:
        left, top = 0, 0
        right, bottom = int(round(dw)), int(round(dh))

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (left, top)


def _process_request(request) -> "pb_utils.InferenceResponse":
    frame_t = pb_utils.get_input_tensor_by_name(request, "frame")
    frame = frame_t.as_numpy()
    if frame.ndim == 4:
        frame = frame[0]
    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8, copy=False)

    orig_h, orig_w = frame.shape[:2]

    lb, r, (padx, pady) = ultralytics_letterbox(
        frame,
        new_shape=(640, 640),
        color=(114, 114, 114),
        auto=False,
        scale_fill=False,
        scale_up=True,
        stride=32,
        center=True,
    )

    x = np.transpose(lb, (2, 0, 1))
    x = np.ascontiguousarray(x)
    x = x.astype(np.float32) / 255.0
    x = x[None, ...]                                           # [1,3,640,640]
    orig_target_sizes = np.asarray([[orig_h, orig_w]], dtype=np.int32)

    return pb_utils.InferenceResponse(
        output_tensors=[
            pb_utils.Tensor("images", x),
            pb_utils.Tensor("orig_target_sizes", orig_target_sizes),
        ]
    )


class TritonPythonModel:

    def initialize(self, args: dict) -> None:
        params = json.loads(args.get("model_config", "{}")).get("parameters", {})
        max_workers = int(params.get("max_workers", {}).get("string_value", "4"))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="yolofd_prep",
        )
        # Warmup cv2 path
        dummy = np.full((1080, 1920, 3), 114, dtype=np.uint8)
        ultralytics_letterbox(dummy)

    def execute(self, requests) -> List["pb_utils.InferenceResponse"]:
        return list(self._executor.map(_process_request, requests))

    def finalize(self) -> None:
        self._executor.shutdown(wait=True)

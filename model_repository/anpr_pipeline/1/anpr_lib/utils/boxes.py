"""
Polygon/box utilities used by the ANPR orchestrator.
Purpose:
- Convert polygon -> bounding box
- Clip bbox to image bounds
- Crop a polygon region from a plate image (bbox crop with padding)
"""

from __future__ import annotations

from typing import List, Tuple, Any
from PIL import Image
import numpy as np


from .image import to_rgb_u8

Polys = List[List[List[int]]]

def poly_to_bbox(poly: Polys) -> Tuple[int, int, int, int]:
    """poly -> (x0, y0, x1, y1) in pixel coordinates."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))

def pts_to_bbox_xyxy(pts_2x4: np.ndarray, frame_w: int, frame_h: int):
    """
    pts_2x4 expected normalized (0..1) like IWPOD label.pts.
    Returns (x0,y0,x1,y1) in original frame pixels, clipped.
    """
    xs = pts_2x4[0, :] * float(frame_w)
    ys = pts_2x4[1, :] * float(frame_h)

    x0 = int(np.floor(xs.min()))
    y0 = int(np.floor(ys.min()))
    x1 = int(np.ceil(xs.max()))
    y1 = int(np.ceil(ys.max()))

    return clip_bbox(x0, y0, x1, y1, frame_w, frame_h)

def clip_bbox(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> Tuple[int, int, int, int]:
    """
    Clip bbox to [0..w]x[0..h]. Ensures x1>x0 and y1>y0.
    Convention: x1,y1 are allowed to equal w,h (good for numpy slicing).
    """
    x0 = max(0, min(int(x0), w - 1))
    y0 = max(0, min(int(y0), h - 1))
    x1 = max(1, min(int(x1), w))
    y1 = max(1, min(int(y1), h))

    if x1 <= x0:
        x1 = min(w, x0 + 1)
    if y1 <= y0:
        y1 = min(h, y0 + 1)

    return x0, y0, x1, y1


def crop_poly_bbox_rgb_u8(plate: Any, poly: Polys, pad: int = 2) -> np.ndarray:
    """
    Crop a text region from the plate using the polygon's bbox + padding.

    Input:
      - plate: np.ndarray (H,W,3) or (H,W) OR PIL.Image
      - poly : polygon points [[x,y], ...]
    Output:
      - crop: np.ndarray RGB uint8 HWC
    """
    plate_np = to_rgb_u8(plate)  # <-- use your existing helper (path/PIL/np -> RGB uint8)
    h, w = plate_np.shape[:2]

    x0, y0, x1, y1 = poly_to_bbox(poly)

    x0 -= pad
    y0 -= pad
    x1 += pad
    y1 += pad

    x0, y0, x1, y1 = clip_bbox(x0, y0, x1, y1, w, h)

    # If bbox collapses, return empty crop safely
    if x1 <= x0 or y1 <= y0:
        return plate_np[0:0, 0:0, :]

    crop = plate_np[y0:y1, x0:x1].copy()
    return crop


def poly_xy_to_bbox_xyxy(poly_xy, w: int, h: int):
    p = np.asarray(poly_xy, dtype=np.float32).reshape(-1, 2)  # (4,2)
    xs = p[:, 0]
    ys = p[:, 1]
    x0 = int(np.floor(xs.min()))
    y0 = int(np.floor(ys.min()))
    x1 = int(np.ceil(xs.max()))
    y1 = int(np.ceil(ys.max()))
    # clip
    x0 = max(0, min(w - 1, x0))
    y0 = max(0, min(h - 1, y0))
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    return np.array([x0, y0, x1, y1])
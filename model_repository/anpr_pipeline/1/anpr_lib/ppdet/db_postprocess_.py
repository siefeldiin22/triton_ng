"""
DB-style postprocess for text detection.

Goal:
- Take a probability map (H,W) float32 in [0,1]
- Produce polygons list[list[list[int]]]

No PaddleOCR dependency.

Unclip:
- Prefer pyclipper if installed
- Fallback to mask dilation if not
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

# Optional torch support (if upstream returns torch.Tensor)
try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


@dataclass(frozen=True)
class DBPostProcessConfig:
    thresh: float = 0.12
    box_thresh: float = 0.30
    unclip_ratio: float = 1.15
    max_candidates: int = 300
    min_size: int = 3  # minimum short side of a box/poly


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _unclip_poly_pyclipper(poly: np.ndarray, unclip_ratio: float) -> List[np.ndarray]:
    # poly: (N,2) float32
    import pyclipper  # type: ignore

    area = float(cv2.contourArea(poly))
    length = float(cv2.arcLength(poly, True))
    if length <= 1e-6 or area <= 1e-6:
        return []

    distance = area * float(unclip_ratio) / length
    subj = [tuple(p) for p in poly.astype(np.float64)]
    pco = pyclipper.PyclipperOffset()
    pco.AddPath(subj, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = pco.Execute(distance)

    out: List[np.ndarray] = []
    for path in expanded:
        arr = np.array(path, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 4:
            out.append(arr)
    return out


def _unclip_poly_dilate(bitmap: np.ndarray, contour: np.ndarray, unclip_ratio: float) -> np.ndarray | None:
    # Fallback: draw contour mask then dilate based on estimated distance
    area = float(cv2.contourArea(contour))
    length = float(cv2.arcLength(contour, True))
    if length <= 1e-6 or area <= 1e-6:
        return None

    distance = area * float(unclip_ratio) / length
    k = int(max(1.0, min(20.0, distance)))  # clamp to keep stable
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))

    mask = np.zeros_like(bitmap, dtype=np.uint8)
    cv2.fillPoly(mask, [contour.astype(np.int32)], 1)
    mask = cv2.dilate(mask, kernel, iterations=1)

    cnts, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def _box_score(prob: np.ndarray, contour: np.ndarray) -> float:
    # mean prob inside contour
    h, w = prob.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [contour.astype(np.int32)], 1)
    return float(cv2.mean(prob, mask=mask)[0])


def _clip_poly(poly: np.ndarray, w: int, h: int) -> np.ndarray:
    poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
    poly[:, 1] = np.clip(poly[:, 1], 0, h - 1)
    return poly


def _min_side_len(poly: np.ndarray) -> float:
    rect = cv2.minAreaRect(poly.astype(np.float32))
    (rw, rh) = rect[1]
    return float(min(rw, rh))


class DBPostProcess:
    def __init__(self, cfg: DBPostProcessConfig):
        self.cfg = cfg

    def __call__(
        self,
        prob_map,  # np.ndarray (H,W) OR torch.Tensor (H,W) on CPU/GPU
        *,
        src_w: int,
        src_h: int,
        ratio_w: float,
        ratio_h: float,
        valid_w: int,
        valid_h: int,
    ) -> List[List[List[int]]]:
        """
        ratio_w/ratio_h: resize ratios (resized/original)
        valid_w/valid_h: size BEFORE padding (so we can ignore padding area)
        """

        # If upstream returns torch.Tensor, convert once to CPU numpy for OpenCV.
        if torch is not None and isinstance(prob_map, torch.Tensor):
            prob_map = prob_map.detach().cpu().numpy()

        if not isinstance(prob_map, np.ndarray):
            raise TypeError(f"prob_map must be np.ndarray or torch.Tensor, got {type(prob_map)}")

        if prob_map.ndim != 2:
            raise ValueError(f"prob_map must be 2D (H,W), got {prob_map.shape}")

        # Ensure float32 contiguous
        prob = np.ascontiguousarray(prob_map, dtype=np.float32)

        # if model output is logits, squash to [0,1]
        if prob.size and (prob.max() > 1.5 or prob.min() < -0.5):
            prob = _sigmoid(prob)

        # binarize
        bitmap = (prob > float(self.cfg.thresh)).astype(np.uint8)

        # remove padding area influence
        if valid_h < bitmap.shape[0] or valid_w < bitmap.shape[1]:
            pad_mask = np.zeros_like(bitmap, dtype=np.uint8)
            pad_mask[:valid_h, :valid_w] = 1
            bitmap = bitmap * pad_mask

        cnts, _ = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []

        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[: int(self.cfg.max_candidates)]

        polys: List[Tuple[float, List[List[int]]]] = []
        H, W = prob.shape

        for c in cnts:
            if c is None or len(c) < 3:
                continue

            score = _box_score(prob, c)
            if score < float(self.cfg.box_thresh):
                continue

            # approximate contour to reduce noise
            eps = 0.01 * cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, eps, True)
            if approx is None or len(approx) < 3:
                continue
            approx = approx.reshape(-1, 2).astype(np.float32)

            # unclip
            unclipped: np.ndarray | None = None
            try:
                expanded_list = _unclip_poly_pyclipper(approx, float(self.cfg.unclip_ratio))
                if expanded_list:
                    unclipped = max(expanded_list, key=lambda p: cv2.contourArea(p.astype(np.float32)))
            except Exception:
                new_c = _unclip_poly_dilate(bitmap, approx.astype(np.int32), float(self.cfg.unclip_ratio))
                if new_c is not None:
                    unclipped = new_c.reshape(-1, 2).astype(np.float32)

            if unclipped is None or unclipped.shape[0] < 4:
                continue

            unclipped = _clip_poly(unclipped, W, H)

            # filter tiny
            if _min_side_len(unclipped) < float(self.cfg.min_size):
                continue

            # map back to original plate coords
            poly_orig = np.zeros_like(unclipped)
            poly_orig[:, 0] = unclipped[:, 0] / float(ratio_w)
            poly_orig[:, 1] = unclipped[:, 1] / float(ratio_h)
            poly_orig[:, 0] = np.clip(poly_orig[:, 0], 0, src_w - 1)
            poly_orig[:, 1] = np.clip(poly_orig[:, 1], 0, src_h - 1)

            poly_int = poly_orig.astype(np.int32).tolist()
            polys.append((score, poly_int))

        # sort by score desc
        polys.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in polys]

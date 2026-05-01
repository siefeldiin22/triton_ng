"""
Vectorized NMS for IWPOD DLabel objects.

Replaces the O(N²) Python pair loop in utils.nms with a batched
NumPy IoU matrix — same result, significantly faster when N > ~10.
"""
import numpy as np
from typing import List


def _iou_matrix(tl: np.ndarray, br: np.ndarray) -> np.ndarray:
    """
    Compute NxN IoU matrix for N boxes given top-left and bottom-right corners.
    tl, br: (N, 2) float arrays.
    Returns (N, N) float32 IoU matrix.
    """
    wh = br - tl  # (N, 2)
    area = wh[:, 0] * wh[:, 1]  # (N,)

    # intersection
    inter_tl = np.maximum(tl[:, np.newaxis, :], tl[np.newaxis, :, :])  # (N,N,2)
    inter_br = np.minimum(br[:, np.newaxis, :], br[np.newaxis, :, :])  # (N,N,2)
    inter_wh = np.maximum(inter_br - inter_tl, 0.0)
    inter_area = inter_wh[:, :, 0] * inter_wh[:, :, 1]  # (N,N)

    union_area = area[:, np.newaxis] + area[np.newaxis, :] - inter_area
    iou = np.where(union_area > 0, inter_area / union_area, 0.0)
    return iou.astype(np.float32)


def nms_fast(labels: list, iou_threshold: float = 0.5) -> list:
    """
    Vectorized NMS — drop-in replacement for utils.nms.

    Falls back to the original O(N²) loop for very small N (≤4)
    where the NumPy overhead exceeds the saving.
    """
    N = len(labels)
    if N == 0:
        return []
    if N <= 4:
        # original loop is faster for tiny counts
        from anpr_lib.iwpod.utils import nms
        return nms(labels, iou_threshold)

    # Sort by prob descending
    order = sorted(range(N), key=lambda i: labels[i].prob(), reverse=True)
    sorted_labels = [labels[i] for i in order]

    tl = np.array([lb.tl() for lb in sorted_labels], dtype=np.float64)  # (N,2)
    br = np.array([lb.br() for lb in sorted_labels], dtype=np.float64)  # (N,2)

    iou = _iou_matrix(tl, br)  # (N,N)

    selected = []
    suppressed = np.zeros(N, dtype=bool)

    for i in range(N):
        if suppressed[i]:
            continue
        selected.append(sorted_labels[i])
        # suppress all lower-prob boxes that overlap with i
        suppressed |= iou[i] > iou_threshold

    return selected

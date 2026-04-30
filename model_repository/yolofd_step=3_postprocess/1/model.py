import json
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import triton_python_backend_utils as pb_utils  # type: ignore[import-not-found]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def xywh_to_xyxy_np(xywh: np.ndarray) -> np.ndarray:
    """Convert centre-format boxes (cx,cy,w,h) → corner-format (x1,y1,x2,y2), in-place."""
    out = np.empty_like(xywh)
    out[:, 0] = xywh[:, 0] - 0.5 * xywh[:, 2]  # x1
    out[:, 1] = xywh[:, 1] - 0.5 * xywh[:, 3]  # y1
    out[:, 2] = xywh[:, 0] + 0.5 * xywh[:, 2]  # x2
    out[:, 3] = xywh[:, 1] + 0.5 * xywh[:, 3]  # y2
    return out


def nms_xyxy_np(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
    topk: int = 300,
) -> np.ndarray:
    """Pure-NumPy single-class NMS. Returns kept indices."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    order = np.argsort(scores)[::-1][:topk]
    keep: List[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]

        inter_w = np.maximum(0.0, np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]))
        inter_h = np.maximum(0.0, np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]))
        inter = inter_w * inter_h

        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)

        order = rest[iou <= iou_thresh]

    return np.array(keep, dtype=np.int64)


def nms_multiclass_fast(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    cls_id: np.ndarray,
    iou_thresh: float,
    score_thresh: float,
    max_det: int,
) -> np.ndarray:
    """
    Multi-class NMS via cv2.dnn.NMSBoxesBatched with a NumPy fallback.
    Returns indices into the input arrays, sorted by descending score.
    """
    if boxes_xyxy.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    # cv2 expects xywh (x1,y1,w,h)
    boxes_xywh = boxes_xyxy.copy()
    boxes_xywh[:, 2] -= boxes_xywh[:, 0]
    boxes_xywh[:, 3] -= boxes_xywh[:, 1]

    try:
        kept = cv2.dnn.NMSBoxesBatched(
            boxes_xywh.tolist(),
            scores.tolist(),
            cls_id.tolist(),
            float(score_thresh),
            float(iou_thresh),
        )
        if kept is None or len(kept) == 0:
            return np.empty((0,), dtype=np.int64)
        kept = np.asarray(kept, dtype=np.int64).ravel()
    except Exception:
        # Fallback: per-class NumPy NMS
        keep_idx: List[int] = []
        for c in np.unique(cls_id):
            idx = np.where(cls_id == c)[0]
            kept_c = nms_xyxy_np(boxes_xyxy[idx], scores[idx], iou_thresh=iou_thresh)
            keep_idx.extend(idx[kept_c].tolist())
        if not keep_idx:
            return np.empty((0,), dtype=np.int64)
        kept = np.asarray(keep_idx, dtype=np.int64)

    # Sort by descending score and cap at max_det
    kept = kept[np.argsort(scores[kept])[::-1]]
    if max_det > 0:
        kept = kept[:max_det]
    return kept


def letterbox_params(orig_h: int, orig_w: int, imgsz: int = 640) -> Tuple[float, int, int]:
    """
    Compute the scale factor and padding offsets that match Ultralytics LetterBox
    (center=True, scale_up=True, auto=False).
    """
    r = min(imgsz / orig_h, imgsz / orig_w)
    dw = imgsz - int(round(orig_w * r))
    dh = imgsz - int(round(orig_h * r))
    pad_x = int(round(dw / 2 - 0.1))
    pad_y = int(round(dh / 2 - 0.1))
    return float(r), pad_x, pad_y


# ---------------------------------------------------------------------------
# Shared empty-output builder
# ---------------------------------------------------------------------------

def _empty_response(out_max: int) -> "pb_utils.InferenceResponse":
    return pb_utils.InferenceResponse(
        output_tensors=[
            pb_utils.Tensor("num_detections", np.array([0], dtype=np.int32)),
            pb_utils.Tensor("scores",         np.zeros((out_max,),    dtype=np.float32)),
            pb_utils.Tensor("labels",         np.zeros((out_max,),    dtype=np.int32)),
            pb_utils.Tensor("boxes",          np.zeros((out_max, 4),  dtype=np.float32)),
        ]
    )


# ---------------------------------------------------------------------------
# Triton model
# ---------------------------------------------------------------------------

class TritonPythonModel:

    def initialize(self, args: dict) -> None:
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})

        def _get(key: str, default: str) -> str:
            return params.get(key, {"string_value": default}).get("string_value", default)

        self.conf_thresh    = float(_get("conf_thresh",    "0.45"))
        self.iou_thresh     = float(_get("iou_thresh",     "0.45"))
        self.max_det        = int(_get("max_det",          "50"))
        self.pre_nms_topk   = int(_get("pre_nms_topk",    "1000"))
        self.imgsz          = int(_get("imgsz",            "640"))

        max_workers = int(_get("max_workers", "4"))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="yolofd_post",
        )

    def _process_one(self, request) -> "pb_utils.InferenceResponse":
        out_max = self.max_det
        imgsz   = self.imgsz

        output0      = pb_utils.get_input_tensor_by_name(request, "output0").as_numpy()
        target_sizes = pb_utils.get_input_tensor_by_name(request, "orig_target_sizes").as_numpy().astype(np.int32)

        # Normalise to (B, C, A) and (B, 2)
        if output0.ndim == 2:
            output0 = output0[None]
        if target_sizes.ndim == 1:
            target_sizes = target_sizes[None]

        H, W = int(target_sizes[0, 0]), int(target_sizes[0, 1])
        r, pad_x, pad_y = letterbox_params(H, W, imgsz=imgsz)

        # ── Decode raw output ─────────────────────────────────────────
        y          = output0[0]             # (15, 8400)
        boxes_xywh = y[0:4, :].T           # (8400, 4)  centre format
        cls_scores = y[4:,  :].T           # (8400, NC)

        cls_id = np.argmax(cls_scores, axis=1).astype(np.int32)
        score  = cls_scores[np.arange(cls_scores.shape[0]), cls_id].astype(np.float32)

        # ── Confidence filter ─────────────────────────────────────────
        keep = score >= self.conf_thresh
        if not np.any(keep):
            return _empty_response(out_max)

        boxes_xywh = boxes_xywh[keep]
        score      = score[keep]
        cls_id     = cls_id[keep]

        # ── xywh → xyxy, clip, degenerate-box filter ──────────────────
        boxes_xyxy = xywh_to_xyxy_np(boxes_xywh)
        np.clip(boxes_xyxy[:, [0, 2]], 0, imgsz, out=boxes_xyxy[:, [0, 2]])
        np.clip(boxes_xyxy[:, [1, 3]], 0, imgsz, out=boxes_xyxy[:, [1, 3]])

        wh_ok = (boxes_xyxy[:, 2] > boxes_xyxy[:, 0]) & (boxes_xyxy[:, 3] > boxes_xyxy[:, 1])
        if not np.any(wh_ok):
            return _empty_response(out_max)
        boxes_xyxy = boxes_xyxy[wh_ok]
        score      = score[wh_ok]
        cls_id     = cls_id[wh_ok]

        # ── Pre-NMS top-k (keeps highest-scoring candidates) ──────────
        if 0 < self.pre_nms_topk < score.shape[0]:
            top_idx    = np.argpartition(score, -self.pre_nms_topk)[-self.pre_nms_topk:]
            boxes_xyxy = boxes_xyxy[top_idx]
            score      = score[top_idx]
            cls_id     = cls_id[top_idx]

        # ── NMS ───────────────────────────────────────────────────────
        keep_idx = nms_multiclass_fast(
            boxes_xyxy=boxes_xyxy,
            scores=score,
            cls_id=cls_id,
            iou_thresh=self.iou_thresh,
            score_thresh=self.conf_thresh,
            max_det=out_max,
        )

        if keep_idx.size == 0:
            return _empty_response(out_max)

        boxes_xyxy   = boxes_xyxy[keep_idx]
        scores_sel   = score[keep_idx]
        labels_sel   = cls_id[keep_idx]

        # ── Undo letterbox padding → original image coordinates ───────
        boxes_xyxy[:, [0, 2]] -= pad_x
        boxes_xyxy[:, [1, 3]] -= pad_y
        boxes_xyxy /= r
        np.clip(boxes_xyxy[:, [0, 2]], 0, W - 1, out=boxes_xyxy[:, [0, 2]])
        np.clip(boxes_xyxy[:, [1, 3]], 0, H - 1, out=boxes_xyxy[:, [1, 3]])

        # ── Pack into fixed-size output tensors ───────────────────────
        n            = scores_sel.shape[0]
        scores_out   = np.zeros((out_max,),    dtype=np.float32)
        labels_out   = np.zeros((out_max,),    dtype=np.int32)
        boxes_out    = np.zeros((out_max, 4),  dtype=np.float32)

        scores_out[:n]   = scores_sel
        labels_out[:n]   = labels_sel
        boxes_out[:n, :] = boxes_xyxy

        return pb_utils.InferenceResponse(
            output_tensors=[
                pb_utils.Tensor("num_detections", np.array([n], dtype=np.int32)),
                pb_utils.Tensor("scores",         scores_out),
                pb_utils.Tensor("labels",         labels_out),
                pb_utils.Tensor("boxes",          boxes_out),
            ]
        )

    def execute(self, requests) -> List["pb_utils.InferenceResponse"]:
        return list(self._executor.map(self._process_one, requests))

    def finalize(self) -> None:
        self._executor.shutdown(wait=True)
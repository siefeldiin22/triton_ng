"""
Per-step runtime profiler for all preprocess / postprocess pipelines.

Each step is benchmarked independently with pre-allocated dummy inputs so that
input generation cost is never included in the measurement.

Usage:
    python Docs/step_profiler.py [--warmup N] [--iterations N] [--json PATH]
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Tuple

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]

try:
    import torch  # type: ignore[import-not-found]
    import torchvision.transforms.v2 as v2  # type: ignore[import-not-found]
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Core timing primitive
# ---------------------------------------------------------------------------

def _bench(fn: Callable, warmup: int, n: int) -> Tuple[float, float, float, float]:
    for _ in range(warmup):
        fn()
    times: List[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return float(arr.mean()), float(arr.min()), float(arr.max()), float(arr.std())


@dataclass
class StepResult:
    model: str
    step: str
    mean_ms: float
    min_ms: float
    max_ms: float
    std_ms: float
    n: int


def _r(model: str, step: str, fn: Callable, warmup: int, n: int) -> StepResult:
    mean, mn, mx, std = _bench(fn, warmup, n)
    return StepResult(model, step, mean, mn, mx, std, n)


# ---------------------------------------------------------------------------
# dfine_step=1_preprocess
#   frame (1080×1920×3 uint8)
#   → cv2.resize INTER_LINEAR → 640×640
#   → astype float32 / 255
#   → transpose HWC→CHW, add batch dim
# ---------------------------------------------------------------------------
def bench_dfine_preprocess(warmup: int, n: int) -> List[StepResult]:
    M = "dfine_preprocess"
    frame = np.empty((1080, 1920, 3), dtype=np.uint8)
    out: List[StepResult] = []

    out.append(_r(M, "1  resize_INTER_LINEAR → 640×640",
                  lambda: cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR),
                  warmup, n))

    resized = cv2.resize(frame, (640, 640), interpolation=cv2.INTER_LINEAR)

    out.append(_r(M, "2  astype_float32 / 255.0",
                  lambda: resized.astype(np.float32) / 255.0,
                  warmup, n))

    f32 = resized.astype(np.float32) / 255.0

    out.append(_r(M, "3  transpose HWC→CHW + [np.newaxis]",
                  lambda: f32.transpose(2, 0, 1)[np.newaxis],
                  warmup, n))

    return out


# ---------------------------------------------------------------------------
# yolofd_step=1_preprocess
#   frame (1080×1920×3 uint8)
#   → ultralytics letterbox (resize to fit + constant-pad to 640×640)
#   → transpose + ascontiguousarray
#   → astype float32 / 255, add batch dim
# ---------------------------------------------------------------------------
def _letterbox_np(im: np.ndarray, new_shape=(640, 640), color=(114, 114, 114)) -> np.ndarray:
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    left   = int(round(dw / 2 - 0.1)); right  = int(round(dw / 2 + 0.1))
    top    = int(round(dh / 2 - 0.1)); bottom = int(round(dh / 2 + 0.1))
    im2 = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(im2, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def bench_yolofd_preprocess(warmup: int, n: int) -> List[StepResult]:
    M = "yolofd_preprocess"
    frame = np.empty((1080, 1920, 3), dtype=np.uint8)
    out: List[StepResult] = []

    out.append(_r(M, "1  letterbox (resize INTER_LINEAR + pad)",
                  lambda: _letterbox_np(frame),
                  warmup, n))

    lb = _letterbox_np(frame)  # (640, 640, 3) uint8

    out.append(_r(M, "2  transpose HWC→CHW + ascontiguousarray",
                  lambda: np.ascontiguousarray(lb.transpose(2, 0, 1)),
                  warmup, n))

    chw = np.ascontiguousarray(lb.transpose(2, 0, 1))

    out.append(_r(M, "3  astype_float32 / 255.0 + batch dim",
                  lambda: chw.astype(np.float32)[None] / 255.0,
                  warmup, n))

    return out


# ---------------------------------------------------------------------------
# siglip_step=1_preprocess
#   frame (1080×1920×3 uint8)
#   → cv2.resize INTER_CUBIC → 384×384
#   → astype float32 / 255
#   → (x - 0.5) / 0.5
#   → transpose CHW + contiguous batch
# ---------------------------------------------------------------------------
def bench_siglip_preprocess(warmup: int, n: int) -> List[StepResult]:
    M = "siglip_preprocess"
    frame = np.empty((1080, 1920, 3), dtype=np.uint8)
    out: List[StepResult] = []

    out.append(_r(M, "1  resize_INTER_CUBIC → 384×384",
                  lambda: cv2.resize(frame, (384, 384), interpolation=cv2.INTER_CUBIC),
                  warmup, n))

    resized = cv2.resize(frame, (384, 384), interpolation=cv2.INTER_CUBIC)

    out.append(_r(M, "2  astype_float32 / 255.0",
                  lambda: resized.astype(np.float32) / 255.0,
                  warmup, n))

    f32 = resized.astype(np.float32) / 255.0

    out.append(_r(M, "3  normalize (x - 0.5) / 0.5",
                  lambda: (f32 - 0.5) / 0.5,
                  warmup, n))

    normed = (f32 - 0.5) / 0.5

    out.append(_r(M, "4  transpose CHW + stack contiguous",
                  lambda: np.ascontiguousarray(normed.transpose(2, 0, 1)[None], dtype=np.float32),
                  warmup, n))

    return out


# ---------------------------------------------------------------------------
# videomae_step=1_preprocess  (cv2 implementation)
#   frames (1×16×1080×1920×3 uint8)
#   → per-frame cv2.resize INTER_LINEAR → 224×224
#   → fused normalize: frame * SCALE + SHIFT   (uint8→float32, scale+shift)
#   → transpose HWC→CHW  (per frame, into pre-allocated buffer)
#   → final transpose (B,T,C,H,W) → (B,C,T,H,W)
# ---------------------------------------------------------------------------
def bench_videomae_preprocess(warmup: int, n: int) -> List[StepResult]:
    M = "videomae_preprocess"
    out: List[StepResult] = []

    _SCALE = (1.0 / 255.0) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    _SHIFT = -np.array([0.485, 0.456, 0.406], dtype=np.float32) / \
              np.array([0.229, 0.224, 0.225], dtype=np.float32)

    B, T, H, W, C = 1, 16, 1080, 1920, 3
    frames = np.empty((B, T, H, W, C), dtype=np.uint8)

    # Step 1: cv2.resize — measure cost for all T frames
    single_frame = frames[0, 0]
    out.append(_r(M, "1  cv2.resize INTER_LINEAR → 224×224  (per frame × 16)",
                  lambda: [cv2.resize(frames[0, t], (224, 224),
                            interpolation=cv2.INTER_LINEAR) for t in range(T)],
                  warmup, n))

    resized_frames = [cv2.resize(frames[0, t], (224, 224),
                                  interpolation=cv2.INTER_LINEAR) for t in range(T)]

    # Step 2: fused normalize (uint8 → float32, scale + shift) — all T frames
    out.append(_r(M, "2  fused normalize (* SCALE + SHIFT)   (per frame × 16)",
                  lambda: [f * _SCALE + _SHIFT for f in resized_frames],
                  warmup, n))

    normed_frames = [f * _SCALE + _SHIFT for f in resized_frames]

    # Step 3: transpose HWC→CHW — all T frames, written into pre-allocated buffer
    buf = np.empty((T, C, 224, 224), dtype=np.float32)
    out.append(_r(M, "3  transpose HWC→CHW into pre-alloc buf (per frame × 16)",
                  lambda: [buf.__setitem__(t, normed_frames[t].transpose(2, 0, 1))
                           for t in range(T)],
                  warmup, n))

    for t in range(T):
        buf[t] = normed_frames[t].transpose(2, 0, 1)

    # Step 4: final transpose (B,T,C,H,W) → (B,C,T,H,W)
    arr_btchw = buf[np.newaxis]   # (1,T,C,H,W)
    out.append(_r(M, "4  final transpose (B,T,C,H,W)→(B,C,T,H,W)",
                  lambda: arr_btchw.transpose(0, 2, 1, 3, 4),
                  warmup, n))

    return out


# ---------------------------------------------------------------------------
# dfine_step=3_postprocess
#   logits (1×300×512 float32 torch), pred_boxes (1×300×4), orig_sizes (1×2)
#   → softmax + argmax (score decode)
#   → threshold filter
#   → topk cap (max_detections)
#   → id2label lookup + label string encode → byte tensor
#   → torch.cat output packaging
# ---------------------------------------------------------------------------
def bench_dfine_postprocess(warmup: int, n: int) -> List[StepResult]:
    if not HAS_TORCH:
        return []
    M = "dfine_postprocess"
    out: List[StepResult] = []

    batch, num_queries, num_classes = 1, 300, 512
    logits_t     = torch.randn(batch, num_queries, num_classes)
    pred_boxes_t = torch.rand(batch, num_queries, 4)
    threshold    = 0.5
    max_det      = 50
    id2label     = {i: f"cls_{i}" for i in range(num_classes)}

    # Step 1: softmax + argmax
    def _decode():
        return torch.max(torch.softmax(logits_t[0], dim=-1), dim=-1)

    out.append(_r(M, "1  softmax + argmax (score decode)", _decode, warmup, n))

    scores_all, labels_all = _decode()

    # Step 2: threshold filter
    def _thresh():
        keep = scores_all >= threshold
        return scores_all[keep], labels_all[keep], pred_boxes_t[0][keep]

    out.append(_r(M, "2  threshold filter", _thresh, warmup, n))

    sc, lb, bx = _thresh()

    # Step 3: topk cap
    def _topk():
        if sc.numel() > max_det:
            sc2, idx = torch.topk(sc, k=max_det, largest=True, sorted=True)
            return sc2, lb[idx], bx[idx]
        return sc, lb, bx

    out.append(_r(M, "3  topk cap (max_detections)", _topk, warmup, n))

    sc2, lb2, bx2 = _topk()

    # Step 4: id2label lookup + string → byte tensor
    def _encode():
        strs = [id2label[l.item()] for l in lb2]
        return torch.tensor(list(",".join(strs).encode())).byte().contiguous()

    out.append(_r(M, "4  id2label lookup + label byte encode", _encode, warmup, n))

    # Step 5: output tensor packaging (torch.cat + num_detections tensor)
    def _pack():
        torch.cat([sc2])
        torch.cat([bx2])
        torch.tensor([sc2.numel()], dtype=torch.int32)

    out.append(_r(M, "5  torch.cat output packaging", _pack, warmup, n))

    return out


# ---------------------------------------------------------------------------
# yolofd_step=3_postprocess
#   output0 (8×8400 float32), orig_target_sizes (1×2 int32)
#   → letterbox_params
#   → argmax cls_scores (decode)
#   → confidence filter
#   → xywh→xyxy + clip + degenerate filter
#   → pre_nms_topk argpartition
#   → cv2.dnn.NMSBoxesBatched
#   → unscale letterbox → original space
# ---------------------------------------------------------------------------
def bench_yolofd_postprocess(warmup: int, n: int) -> List[StepResult]:
    M = "yolofd_postprocess"
    out: List[StepResult] = []

    raw       = np.random.uniform(0.0, 1.0, size=(8, 8400)).astype(np.float32)
    conf_thr  = 0.45
    iou_thr   = 0.45
    imgsz     = 640
    H_img, W_img = 1080, 1920
    pre_nms_topk = 600

    # ── Step 1: letterbox_params ──────────────────────────────────────────
    def _lbp():
        r    = min(imgsz / H_img, imgsz / W_img)
        dw   = imgsz - int(round(W_img * r))
        dh   = imgsz - int(round(H_img * r))
        return float(r), int(round(dw / 2 - 0.1)), int(round(dh / 2 - 0.1))

    out.append(_r(M, "1  letterbox_params", _lbp, warmup, n))
    r_val, pad_x, pad_y = _lbp()

    # ── Step 2: argmax cls decode ─────────────────────────────────────────
    boxes_xywh = raw[0:4, :].T          # (8400, 4)
    cls_scores  = raw[4:,  :].T         # (8400, 4)

    def _decode():
        cid = np.argmax(cls_scores, axis=1).astype(np.int32)
        sc  = cls_scores[np.arange(cls_scores.shape[0]), cid].astype(np.float32)
        return cid, sc

    out.append(_r(M, "2  argmax cls scores (decode)", _decode, warmup, n))
    cls_id, score = _decode()

    # ── Step 3: confidence filter ─────────────────────────────────────────
    def _conf():
        k = score >= conf_thr
        return boxes_xywh[k], score[k], cls_id[k]

    out.append(_r(M, "3  confidence filter (score >= thresh)", _conf, warmup, n))
    bx_f, sc_f, cid_f = _conf()

    # ── Step 4: xywh→xyxy + clip ─────────────────────────────────────────
    def _geom():
        b = np.empty_like(bx_f)
        b[:, 0] = bx_f[:, 0] - 0.5 * bx_f[:, 2]
        b[:, 1] = bx_f[:, 1] - 0.5 * bx_f[:, 3]
        b[:, 2] = bx_f[:, 0] + 0.5 * bx_f[:, 2]
        b[:, 3] = bx_f[:, 1] + 0.5 * bx_f[:, 3]
        np.clip(b[:, [0, 2]], 0, imgsz, out=b[:, [0, 2]])
        np.clip(b[:, [1, 3]], 0, imgsz, out=b[:, [1, 3]])
        wh_ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        return b[wh_ok], sc_f[wh_ok], cid_f[wh_ok]

    out.append(_r(M, "4  xywh→xyxy + clip + degenerate filter", _geom, warmup, n))
    bx_xy, sc_xy, cid_xy = _geom()

    # ── Step 5: pre_nms_topk ─────────────────────────────────────────────
    def _topk():
        if sc_xy.shape[0] > pre_nms_topk:
            idx = np.argpartition(sc_xy, -pre_nms_topk)[-pre_nms_topk:]
            return bx_xy[idx], sc_xy[idx], cid_xy[idx]
        return bx_xy, sc_xy, cid_xy

    out.append(_r(M, "5  pre_nms_topk (argpartition)", _topk, warmup, n))
    bx_t, sc_t, cid_t = _topk()

    # ── Step 6: cv2.dnn.NMSBoxesBatched ──────────────────────────────────
    bx_xywh_t       = bx_t.copy()
    bx_xywh_t[:, 2] -= bx_xywh_t[:, 0]
    bx_xywh_t[:, 3] -= bx_xywh_t[:, 1]
    bx_list   = bx_xywh_t.tolist()
    sc_list   = sc_t.tolist()
    cid_list  = cid_t.tolist()

    def _nms():
        kept = cv2.dnn.NMSBoxesBatched(bx_list, sc_list, cid_list,
                                       float(conf_thr), float(iou_thr))
        if kept is None or len(kept) == 0:
            return np.empty((0,), dtype=np.int64)
        return np.asarray(kept, dtype=np.int64).ravel()

    out.append(_r(M, "6  cv2.dnn.NMSBoxesBatched", _nms, warmup, n))
    kept = _nms()

    # ── Step 7: unscale to original space + output pack ──────────────────
    max_det = 50
    OUT_MAX = max_det

    def _unscale():
        b = bx_xy[kept].copy() if kept.size else np.zeros((0, 4), dtype=np.float32)
        if b.shape[0]:
            b[:, [0, 2]] -= pad_x
            b[:, [1, 3]] -= pad_y
            b /= r_val
            np.clip(b[:, [0, 2]], 0, W_img - 1, out=b[:, [0, 2]])
            np.clip(b[:, [1, 3]], 0, H_img - 1, out=b[:, [1, 3]])
        sc_sel = sc_xy[kept] if kept.size else np.zeros((0,), dtype=np.float32)
        scores_out = np.zeros((OUT_MAX,), dtype=np.float32)
        boxes_out  = np.zeros((OUT_MAX, 4), dtype=np.float32)
        m = min(b.shape[0], OUT_MAX)
        scores_out[:m] = sc_sel[:m]
        boxes_out[:m]  = b[:m]

    out.append(_r(M, "7  unscale letterbox + output pack", _unscale, warmup, n))

    return out


# ---------------------------------------------------------------------------
# Table + totals
# ---------------------------------------------------------------------------
def _print_table(results: List[StepResult]) -> None:
    headers = ["model", "step", "mean_ms", "min_ms", "max_ms", "std_ms", "iters"]
    rows = [
        [r.model, r.step,
         f"{r.mean_ms:.4f}", f"{r.min_ms:.4f}", f"{r.max_ms:.4f}", f"{r.std_ms:.4f}",
         str(r.n)]
        for r in results
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, col in enumerate(row):
            widths[i] = max(widths[i], len(col))

    def frow(cols: List[str]) -> str:
        return " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols))

    sep = "-+-".join("-" * w for w in widths)
    print(frow(headers))
    print(sep)
    last = None
    for row, r in zip(rows, results):
        if last and r.model != last:
            print(sep)
        print(frow(row))
        last = r.model

    print()
    models: dict = dict.fromkeys(r.model for r in results)
    for m in models:
        steps = [r for r in results if r.model == m]
        total = sum(r.mean_ms for r in steps)
        print(f"  {m:<30}  total (sum of steps) = {total:.4f} ms")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Per-step preprocess/postprocess profiler.")
    parser.add_argument("--warmup",     type=int, default=3,  help="Warmup runs per step.")
    parser.add_argument("--iterations", type=int, default=20, help="Timed runs per step.")
    parser.add_argument("--json",       type=str, default="", help="Optional JSON output path.")
    args = parser.parse_args()
    W, N = args.warmup, args.iterations

    all_results: List[StepResult] = []
    for bench_fn in [
        bench_dfine_preprocess,
        bench_yolofd_preprocess,
        bench_siglip_preprocess,
        bench_videomae_preprocess,
        bench_dfine_postprocess,
        bench_yolofd_postprocess,
    ]:
        all_results.extend(bench_fn(W, N))

    _print_table(all_results)

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps([asdict(r) for r in all_results], indent=2), encoding="utf-8")
        print(f"\nWrote JSON: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

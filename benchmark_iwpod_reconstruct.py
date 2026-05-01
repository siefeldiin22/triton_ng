#!/usr/bin/env python3
"""
Benchmark: original (per-cell Python loop) vs vectorized _reconstruct_new.

Simulates realistic IWPOD output tensors (Y shape: [ry, rx, 7]) and
measures decode time for both implementations across a range of
above-threshold cell counts.
"""
import sys
import time
import statistics
import numpy as np
import cv2

# Import only the pure-math helpers — no triton_python_backend_utils needed
_BASE = "model_repository/anpr_pipeline/1"
sys.path.insert(0, _BASE)

from anpr_lib.iwpod.utils import getWH, nms
from anpr_lib.iwpod.projection_utils import getRectPts, find_T_matrix

# Inline DLabel (same as in iwpod_stage_batch.py) to avoid importing the full stage
from anpr_lib.iwpod.label import Label

class DLabel(Label):
    def __init__(self, cl, pts, prob):
        self.pts = pts
        tl = np.amin(pts, 1)
        br = np.amax(pts, 1)
        super().__init__(cl, tl, br, prob)

# ─── helpers ──────────────────────────────────────────────────────────────────

def make_Y(ry: int, rx: int, n_active: int, rng: np.random.Generator):
    """
    Synthetic IWPOD output tensor Y of shape (ry, rx, 7).
    n_active cells will have prob > threshold (0.3).
    """
    Y = np.zeros((ry, rx, 7), dtype=np.float32)
    # random affine values in all cells
    Y[..., 1:] = rng.uniform(-0.5, 0.5, (ry, rx, 6)).astype(np.float32)
    # activate n_active random cells
    flat = rng.choice(ry * rx, size=min(n_active, ry * rx), replace=False)
    rows, cols = np.unravel_index(flat, (ry, rx))
    Y[rows, cols, 0] = rng.uniform(0.35, 0.95, size=len(flat)).astype(np.float32)
    return Y


def make_img(h: int = 480, w: int = 640):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


# ─── original (verbatim copy, no dependency on class) ─────────────────────────

_BASE_MAT = np.array(
    [[-0.5,  0.5,  0.5, -0.5],
     [-0.5, -0.5,  0.5,  0.5],
     [ 1.0,  1.0,  1.0,  1.0]],
    dtype=np.float64,
)


def reconstruct_original(Iorig, Iresized, Y, out_size, threshold=0.3):
    net_stride = 2**4
    side = ((208.0 + 40.0) / 2.0) / net_stride

    Probs   = Y[..., 0]
    Affines = Y[..., -6:]

    xx, yy = np.where(Probs > threshold)
    WH = getWH(Iresized.shape)
    MN = WH / net_stride

    vxx = vyy = 0.5
    base = lambda vx, vy: np.matrix(
        [[-vx, -vy, 1.0], [vx, -vy, 1.0], [vx, vy, 1.0], [-vx, vy, 1.0]]
    ).T

    labels = []
    for i in range(len(xx)):
        y, x = xx[i], yy[i]
        affine = Affines[y, x]
        prob   = float(Probs[y, x])

        mn = np.array([float(x) + 0.5, float(y) + 0.5])
        A  = np.reshape(affine, (2, 3))
        A[0, 0] = max(A[0, 0], 0.0)
        A[1, 1] = max(A[1, 1], 0.0)

        pts               = np.array(A * base(vxx, vyy))
        pts_MN_center_mn  = pts * side
        pts_MN            = pts_MN_center_mn + mn.reshape((2, 1))
        pts_prop          = pts_MN / MN.reshape((2, 1))

        labels.append(DLabel(0, pts_prop, prob))

    final_labels = nms(labels, 0.1)
    crops, Hs = [], []
    if final_labels:
        final_labels.sort(key=lambda x: x.prob(), reverse=True)
        for label in final_labels:
            ptsh   = np.concatenate((label.pts * getWH(Iorig.shape).reshape((2, 1)), np.ones((1, 4))))
            t_ptsh = getRectPts(0, 0, out_size[0], out_size[1])
            H      = find_T_matrix(ptsh, t_ptsh)
            Ilp    = cv2.warpPerspective(Iorig, H, out_size, flags=cv2.INTER_CUBIC, borderValue=0.0)
            crops.append(Ilp)
            Hs.append(np.asarray(H, dtype=np.float32))
    return final_labels, crops, Hs


def reconstruct_vectorized(Iorig, Iresized, Y, out_size, threshold=0.3):
    net_stride = 2**4
    side = ((208.0 + 40.0) / 2.0) / net_stride

    Probs   = Y[..., 0]
    Affines = Y[..., -6:]

    xx, yy = np.where(Probs > threshold)
    WH = getWH(Iresized.shape)
    MN = WH / net_stride

    labels = []
    if len(xx):
        affs  = Affines[xx, yy]          # (N, 6)
        probs = Probs[xx, yy]            # (N,)

        A_batch = affs.reshape(-1, 2, 3).copy()
        A_batch[:, 0, 0] = np.maximum(A_batch[:, 0, 0], 0.0)
        A_batch[:, 1, 1] = np.maximum(A_batch[:, 1, 1], 0.0)

        pts_batch  = A_batch @ _BASE_MAT          # (N, 2, 4)
        pts_batch *= side
        mn_batch   = np.stack([yy + 0.5, xx + 0.5], axis=1)
        pts_batch += mn_batch[:, :, np.newaxis]
        pts_prop_batch = pts_batch / MN[np.newaxis, :, np.newaxis]

        for k in range(len(xx)):
            labels.append(DLabel(0, pts_prop_batch[k], float(probs[k])))

    final_labels = nms(labels, 0.1)
    crops, Hs = [], []
    if final_labels:
        final_labels.sort(key=lambda x: x.prob(), reverse=True)
        WH_orig = getWH(Iorig.shape).reshape((2, 1))
        t_ptsh  = getRectPts(0, 0, out_size[0], out_size[1])
        for label in final_labels:
            ptsh = np.concatenate((label.pts * WH_orig, np.ones((1, 4))))
            H    = find_T_matrix(ptsh, t_ptsh)
            Ilp  = cv2.warpPerspective(Iorig, H, out_size, flags=cv2.INTER_CUBIC, borderValue=0.0)
            crops.append(Ilp)
            Hs.append(np.asarray(H, dtype=np.float32))
    return final_labels, crops, Hs


# ─── benchmark ────────────────────────────────────────────────────────────────

def bench(fn, Iorig, Iresized, Y, out_size, n_runs=200):
    # warmup
    for _ in range(5):
        fn(Iorig, Iresized, Y, out_size)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn(Iorig, Iresized, Y, out_size)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def verify_equiv(Iorig, Iresized, Y, out_size):
    fl_orig, _, _ = reconstruct_original(Iorig, Iresized, Y, out_size)
    fl_vec,  _, _ = reconstruct_vectorized(Iorig, Iresized, Y, out_size)
    assert len(fl_orig) == len(fl_vec), f"Label count mismatch: {len(fl_orig)} vs {len(fl_vec)}"
    for lo, lv in zip(fl_orig, fl_vec):
        np.testing.assert_allclose(lo.pts, lv.pts, atol=1e-5,
            err_msg="pts mismatch between original and vectorized")
    return True


def print_stats(name, times):
    s = sorted(times)
    print(f"  {name:<14}  mean={statistics.mean(times):6.3f}ms  "
          f"median={statistics.median(times):6.3f}ms  "
          f"p95={s[int(len(s)*0.95)]:6.3f}ms  "
          f"min={min(times):6.3f}ms")


def main():
    rng = np.random.default_rng(42)

    # Typical IWPOD feature map for 480×640 input with stride=16 → ry=30, rx=40
    ry, rx   = 30, 40
    out_size = (140, 70)   # (W, H) of warped plate output
    Iorig    = make_img(480, 640)
    Iresized = (Iorig.astype(np.float32) / 255.0)

    scenarios = [
        ("sparse  (  5 active)", 5),
        ("typical ( 20 active)", 20),
        ("dense   ( 80 active)", 80),
        ("max     (200 active)", 200),
    ]

    print("=" * 70)
    print("IWPOD _reconstruct_new benchmark: original vs vectorized")
    print(f"Feature map: {ry}×{rx} = {ry*rx} cells  |  200 runs each")
    print("=" * 70)

    for label, n_active in scenarios:
        Y = make_Y(ry, rx, n_active, rng)
        actual = int((Y[..., 0] > 0.3).sum())

        # verify correctness first
        try:
            verify_equiv(Iorig, Iresized, Y, out_size)
            ok = "✓"
        except AssertionError as e:
            ok = f"✗ {e}"

        print(f"\n{label}  (actual above-threshold: {actual})  equivalence: {ok}")
        t_orig = bench(reconstruct_original,   Iorig, Iresized, Y, out_size)
        t_vec  = bench(reconstruct_vectorized, Iorig, Iresized, Y, out_size)
        print_stats("original",   t_orig)
        print_stats("vectorized", t_vec)
        speedup = statistics.mean(t_orig) / statistics.mean(t_vec)
        print(f"  → speedup: {speedup:.2f}×")

    print("\n" + "=" * 70)
    print("Batch scenario: 11 car crops per request (typical ANPR load)")
    print("=" * 70)
    n_cars = 11
    Ys     = [make_Y(ry, rx, 20, rng) for _ in range(n_cars)]
    imgs   = [make_img(480, 640) for _ in range(n_cars)]
    resizeds = [(img.astype(np.float32)/255.0) for img in imgs]

    def batch_orig():
        for i in range(n_cars):
            reconstruct_original(imgs[i], resizeds[i], Ys[i], out_size)

    def batch_vec():
        for i in range(n_cars):
            reconstruct_vectorized(imgs[i], resizeds[i], Ys[i], out_size)

    # warmup
    for _ in range(3):
        batch_orig(); batch_vec()

    t_orig_b, t_vec_b = [], []
    for _ in range(100):
        t0 = time.perf_counter(); batch_orig();  t_orig_b.append((time.perf_counter()-t0)*1000)
        t0 = time.perf_counter(); batch_vec();   t_vec_b.append((time.perf_counter()-t0)*1000)

    print(f"\n  Batch of {n_cars} crops:")
    print_stats("original",   t_orig_b)
    print_stats("vectorized", t_vec_b)
    print(f"  → speedup: {statistics.mean(t_orig_b)/statistics.mean(t_vec_b):.2f}×")
    saved = statistics.mean(t_orig_b) - statistics.mean(t_vec_b)
    print(f"  → time saved per request: {saved:.2f}ms")
    print()


if __name__ == "__main__":
    main()

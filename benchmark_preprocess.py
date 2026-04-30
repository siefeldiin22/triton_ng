"""
Benchmark: ThreadPoolExecutor (old) vs batched NumPy (new)
for videomae, siglip, dfine, and yolofd preprocessing models.

Run with:
    python benchmark_preprocess.py
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import cv2  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]


class _Tensor:
    def __init__(self, name, data):
        self.name = name
        self._data = data

    def as_numpy(self):
        return self._data


class _Request:
    def __init__(self, tensors):
        self._tensors = {k: _Tensor(k, v) for k, v in tensors.items()}


class _InferenceResponse:
    def __init__(self, output_tensors):
        self.output_tensors = output_tensors


def get_input_tensor_by_name(request, name):
    return request._tensors[name]


N_REQUESTS = 50
REPEAT = 5
INPUT_HW = (1080, 1920)


def _mean_ms(fn, repeat=REPEAT):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times)


def _report(model, old_ms, new_ms):
    speedup = old_ms / new_ms
    bar_old = "#" * int(old_ms / 5)
    bar_new = "#" * int(new_ms / 5)
    winner = "NEW faster" if speedup > 1 else "OLD faster"
    print("\n" + "-" * 65)
    print(f"  {model}")
    print("-" * 65)
    print(f"  OLD (threaded)  {old_ms:7.1f} ms  {bar_old}")
    print(f"  NEW (batched)   {new_ms:7.1f} ms  {bar_new}")
    print(f"  -> {winner}  ({max(speedup, 1 / speedup):.2f}x)")


# --- SigLIP ---
_SIG_SIZE = (384, 384)
_SIG_SCALE = np.float32(2.0 / 255.0)
_SIG_SHIFT = np.float32(-1.0)


def benchmark_siglip():
    requests = [
        _Request({"frame": np.random.randint(0, 256, (*INPUT_HW, 3), dtype=np.uint8)})
        for _ in range(N_REQUESTS)
    ]
    executor = ThreadPoolExecutor(max_workers=4)

    def _old_process(req):
        f = get_input_tensor_by_name(req, "frame").as_numpy()
        if f.ndim == 4:
            f = f[0]
        r = cv2.resize(f, _SIG_SIZE, interpolation=cv2.INTER_CUBIC)
        x = r.astype(np.float32) * _SIG_SCALE + _SIG_SHIFT
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[np.newaxis])
        return _InferenceResponse([_Tensor("pixel_values", x)])

    def old():
        list(executor.map(_old_process, requests))

    def new():
        resized = [
            cv2.resize(
                f[0] if (f := get_input_tensor_by_name(req, "frame").as_numpy()).ndim == 4 else f,
                _SIG_SIZE,
                interpolation=cv2.INTER_CUBIC,
            )
            for req in requests
        ]
        batch = np.ascontiguousarray(
            (np.stack(resized).astype(np.float32) * _SIG_SCALE + _SIG_SHIFT).transpose(0, 3, 1, 2)
        )
        return [_InferenceResponse([_Tensor("pixel_values", pv[np.newaxis])]) for pv in batch]

    _report("SigLIP  (384x384, scale+shift)", _mean_ms(old), _mean_ms(new))
    executor.shutdown(wait=False)


# --- D-FINE ---
def benchmark_dfine():
    requests = [
        _Request({"frame": np.random.randint(0, 256, (*INPUT_HW, 3), dtype=np.uint8)})
        for _ in range(N_REQUESTS)
    ]
    executor = ThreadPoolExecutor(max_workers=4)

    def _old_process(req):
        f = get_input_tensor_by_name(req, "frame").as_numpy()
        if f.ndim == 4:
            f = f[0]
        r = cv2.resize(f, (640, 640), interpolation=cv2.INTER_LINEAR)
        pv = (r.astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis]
        ots = np.array([[f.shape[0], f.shape[1]]], dtype=np.int32)
        return _InferenceResponse([_Tensor("pixel_values", pv), _Tensor("orig_target_sizes", ots)])

    def old():
        list(executor.map(_old_process, requests))

    def new():
        orig_sizes, resized = [], []
        for req in requests:
            f = get_input_tensor_by_name(req, "frame").as_numpy()
            if f.ndim == 4:
                f = f[0]
            orig_sizes.append((f.shape[0], f.shape[1]))
            resized.append(cv2.resize(f, (640, 640), interpolation=cv2.INTER_LINEAR))
        batch = np.ascontiguousarray((np.stack(resized).astype(np.float32) / 255.0).transpose(0, 3, 1, 2))
        return [
            _InferenceResponse([
                _Tensor("pixel_values", pv[np.newaxis]),
                _Tensor("orig_target_sizes", np.array([orig_sizes[i]], dtype=np.int32)),
            ])
            for i, pv in enumerate(batch)
        ]

    _report("D-FINE  (640x640, /255)", _mean_ms(old), _mean_ms(new))
    executor.shutdown(wait=False)


# --- YOLO-FD ---
def _letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape[1] - nw) / 2, (new_shape[0] - nh) / 2
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)


def benchmark_yolofd():
    requests = [
        _Request({"frame": np.random.randint(0, 256, (*INPUT_HW, 3), dtype=np.uint8)})
        for _ in range(N_REQUESTS)
    ]
    executor = ThreadPoolExecutor(max_workers=4)

    def _old_process(req):
        f = get_input_tensor_by_name(req, "frame").as_numpy()
        if f.ndim == 4:
            f = f[0]
        lb = _letterbox(f)
        x = np.ascontiguousarray(lb.transpose(2, 0, 1)).astype(np.float32) / 255.0
        ots = np.array([f.shape[:2]], dtype=np.int32)
        return _InferenceResponse([_Tensor("images", x[np.newaxis]), _Tensor("orig_target_sizes", ots)])

    def old():
        list(executor.map(_old_process, requests))

    def new():
        orig_sizes, letterboxed = [], []
        for req in requests:
            f = get_input_tensor_by_name(req, "frame").as_numpy()
            if f.ndim == 4:
                f = f[0]
            orig_sizes.append(f.shape[:2])
            letterboxed.append(_letterbox(f))
        batch = np.ascontiguousarray((np.stack(letterboxed).astype(np.float32) / 255.0).transpose(0, 3, 1, 2))
        return [
            _InferenceResponse([
                _Tensor("images", x[np.newaxis]),
                _Tensor("orig_target_sizes", np.array([orig_sizes[i]], dtype=np.int32)),
            ])
            for i, x in enumerate(batch)
        ]

    _report("YOLO-FD (640x640 letterbox, /255)", _mean_ms(old), _mean_ms(new))
    executor.shutdown(wait=False)


# --- VideoMAE ---
_VM_SCALE = (1.0 / 255.0) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
_VM_SHIFT = -np.array([0.485, 0.456, 0.406], dtype=np.float32) / np.array([0.229, 0.224, 0.225], dtype=np.float32)


def benchmark_videomae():
    requests = [
        _Request({"frames": np.random.randint(0, 256, (1, 16, *INPUT_HW, 3), dtype=np.uint8)})
        for _ in range(N_REQUESTS)
    ]
    executor = ThreadPoolExecutor(max_workers=4)

    def _old_rn(frames):
        bsz, tsz, _, _, csz = frames.shape
        out = np.empty((bsz, tsz, csz, 224, 224), dtype=np.float32)
        for b in range(bsz):
            for t in range(tsz):
                frame = cv2.resize(frames[b, t], (224, 224), interpolation=cv2.INTER_LINEAR)
                out[b, t] = (frame * _VM_SCALE + _VM_SHIFT).transpose(2, 0, 1)
        return out.transpose(0, 2, 1, 3, 4)

    def _old_process(req):
        f = get_input_tensor_by_name(req, "frames").as_numpy()
        return _InferenceResponse([_Tensor("pixel_values", _old_rn(f))])

    def old():
        list(executor.map(_old_process, requests))

    def _new_rn(frames):
        bsz, tsz, _, _, csz = frames.shape
        resized = [
            cv2.resize(frames[b, t], (224, 224), interpolation=cv2.INTER_LINEAR)
            for b in range(bsz)
            for t in range(tsz)
        ]
        return np.ascontiguousarray(
            (np.stack(resized).astype(np.float32) * _VM_SCALE + _VM_SHIFT)
            .transpose(0, 3, 1, 2)
            .reshape(bsz, tsz, csz, 224, 224)
            .transpose(0, 2, 1, 3, 4)
        )

    def new():
        return [
            _InferenceResponse([
                _Tensor("pixel_values", _new_rn(get_input_tensor_by_name(req, "frames").as_numpy()))
            ])
            for req in requests
        ]

    _report("VideoMAE (16 frames/clip, 224x224, ImageNet norm)", _mean_ms(old), _mean_ms(new))
    executor.shutdown(wait=False)


if __name__ == "__main__":
    print(f"\nBenchmark: {N_REQUESTS} requests x {REPEAT} runs -- source {INPUT_HW[0]}x{INPUT_HW[1]}")
    print("Old executor is persistent (matches Triton initialize() lifecycle)")
    print("Each bar tick ~= 5 ms")
    benchmark_siglip()
    benchmark_dfine()
    benchmark_yolofd()
    benchmark_videomae()
    print()

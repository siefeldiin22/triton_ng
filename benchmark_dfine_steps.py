#!/usr/bin/env python3
"""
Dfine step-by-step benchmark: measures preprocess, detection (TRT), and postprocess separately.

Usage:
    python3 benchmark_dfine_steps.py                         # default: 25 concurrency, 200 requests
    python3 benchmark_dfine_steps.py --concurrency 10 --requests 100
    python3 benchmark_dfine_steps.py --steps preprocess detection  # skip postprocess
"""

import argparse
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import tritonclient.grpc as grpcclient


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="localhost:8301")
    p.add_argument("--concurrency", type=int, default=25)
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=640)
    p.add_argument(
        "--steps",
        nargs="+",
        default=["preprocess", "detection", "postprocess"],
        choices=["preprocess", "detection", "postprocess"],
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Input builders
# ---------------------------------------------------------------------------

def make_raw_frame(height, width):
    """Random uint8 frame [1, H, W, 3]."""
    return np.random.randint(0, 256, (1, height, width, 3), dtype=np.uint8)


def make_pixel_values():
    """Random fp32 pixel_values [1, 3, 640, 640] — preprocess output."""
    return np.random.rand(1, 3, 640, 640).astype(np.float32)


def make_orig_target_sizes(height, width):
    """[1, 2] int32 — [height, width]."""
    return np.array([[height, width]], dtype=np.int32)


def make_detection_outputs():
    """Random logits [1, 300, 366] and pred_boxes [1, 300, 4]."""
    logits = np.random.rand(1, 300, 366).astype(np.float32)
    pred_boxes = np.random.rand(1, 300, 4).astype(np.float32)
    return logits, pred_boxes


# ---------------------------------------------------------------------------
# Individual step callers
# ---------------------------------------------------------------------------

def infer_preprocess(client, height, width):
    frame_np = make_raw_frame(height, width)

    inputs = [grpcclient.InferInput("frame", frame_np.shape, "UINT8")]
    inputs[0].set_data_from_numpy(frame_np)

    outputs = [
        grpcclient.InferRequestedOutput("pixel_values"),
        grpcclient.InferRequestedOutput("orig_target_sizes"),
    ]

    t0 = time.perf_counter()
    result = client.infer("dfine_step=1_preprocess", inputs, outputs=outputs)
    elapsed = time.perf_counter() - t0

    pixel_values = result.as_numpy("pixel_values")
    orig_target_sizes = result.as_numpy("orig_target_sizes")
    return elapsed, pixel_values, orig_target_sizes


def infer_detection(client, pixel_values):
    inputs = [grpcclient.InferInput("pixel_values", pixel_values.shape, "FP32")]
    inputs[0].set_data_from_numpy(pixel_values)

    outputs = [
        grpcclient.InferRequestedOutput("logits"),
        grpcclient.InferRequestedOutput("pred_boxes"),
    ]

    t0 = time.perf_counter()
    result = client.infer("dfine_step=2_detection", inputs, outputs=outputs)
    elapsed = time.perf_counter() - t0

    logits = result.as_numpy("logits")
    pred_boxes = result.as_numpy("pred_boxes")
    return elapsed, logits, pred_boxes


def infer_postprocess(client, logits, pred_boxes, orig_target_sizes):
    inputs = [
        grpcclient.InferInput("logits", logits.shape, "FP32"),
        grpcclient.InferInput("pred_boxes", pred_boxes.shape, "FP32"),
        grpcclient.InferInput("orig_target_sizes", orig_target_sizes.shape, "INT32"),
    ]
    inputs[0].set_data_from_numpy(logits)
    inputs[1].set_data_from_numpy(pred_boxes)
    inputs[2].set_data_from_numpy(orig_target_sizes)

    outputs = [grpcclient.InferRequestedOutput("scores")]

    t0 = time.perf_counter()
    client.infer("dfine_step=3_postprocess", inputs, outputs=outputs)
    elapsed = time.perf_counter() - t0

    return elapsed


# ---------------------------------------------------------------------------
# Full chained pipeline (for e2e comparison)
# ---------------------------------------------------------------------------

def infer_full_chain(client, height, width):
    """Calls preprocess → detection → postprocess sequentially, returns per-step times."""
    t_pre, pixel_values, orig_target_sizes = infer_preprocess(client, height, width)
    # detection expects batch dim: [B, 3, 640, 640]
    t_det, logits, pred_boxes = infer_detection(client, pixel_values)
    # postprocess expects batch-first tensors
    t_post = infer_postprocess(client, logits, pred_boxes, orig_target_sizes)
    return t_pre, t_det, t_post


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def stats(arr):
    a = np.array(arr) * 1000  # to ms
    return {
        "mean": a.mean(),
        "p50": np.percentile(a, 50),
        "p95": np.percentile(a, 95),
        "p99": np.percentile(a, 99),
        "max": a.max(),
    }


def print_row(label, s):
    print(
        f"  {label:<35} mean={s['mean']:7.1f}ms  "
        f"p50={s['p50']:7.1f}ms  p95={s['p95']:7.1f}ms  "
        f"p99={s['p99']:7.1f}ms  max={s['max']:7.1f}ms"
    )


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_step_benchmark(args):
    """Benchmark each step independently with synthetic inputs (no chaining overhead)."""
    clients = [grpcclient.InferenceServerClient(url=args.url) for _ in range(args.concurrency)]

    run_steps = set(args.steps)
    times = {s: [] for s in run_steps}

    def worker_preprocess(i):
        return infer_preprocess(clients[i % args.concurrency], args.height, args.width)[0]

    def worker_detection(i):
        pv = make_pixel_values()
        return infer_detection(clients[i % args.concurrency], pv)[0]

    def worker_postprocess(i):
        logits, pred_boxes = make_detection_outputs()
        ots = make_orig_target_sizes(args.height, args.width)
        return infer_postprocess(clients[i % args.concurrency], logits, pred_boxes, ots)

    worker_map = {
        "preprocess": worker_preprocess,
        "detection": worker_detection,
        "postprocess": worker_postprocess,
    }

    for step in ["preprocess", "detection", "postprocess"]:
        if step not in run_steps:
            continue

        print(f"\n--- Benchmarking dfine_step={['1','2','3'][['preprocess','detection','postprocess'].index(step)]}"
              f"_{step} (isolated) ---")
        worker = worker_map[step]

        # warmup
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            list(ex.map(worker, range(args.warmup)))

        completed = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = {ex.submit(worker, i): i for i in range(args.concurrency)}
            next_id = args.concurrency

            while completed < args.requests:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for fut in done:
                    try:
                        elapsed = fut.result()
                        times[step].append(elapsed)
                    except Exception as e:
                        print(f"  [error] {e}")
                    del futures[fut]
                    completed += 1
                    if next_id < args.requests + args.concurrency:
                        new_fut = ex.submit(worker, next_id)
                        futures[new_fut] = next_id
                        next_id += 1

        s = stats(times[step])
        print_row(f"dfine_{step}", s)


def run_chain_benchmark(args):
    """Benchmark the three steps chained (as dfine ensemble does): shows real latency split."""
    clients = [grpcclient.InferenceServerClient(url=args.url) for _ in range(args.concurrency)]

    pre_times, det_times, post_times, wall_times = [], [], [], []

    def worker(i):
        t0 = time.perf_counter()
        tp, td, tpo = infer_full_chain(clients[i % args.concurrency], args.height, args.width)
        wall = time.perf_counter() - t0
        return tp, td, tpo, wall

    print(f"\n--- Benchmarking full dfine chain (preprocess → detection → postprocess) ---")

    # warmup
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker, range(args.warmup)))

    completed = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {ex.submit(worker, i): i for i in range(args.concurrency)}
        next_id = args.concurrency

        while completed < args.requests:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    tp, td, tpo, wall = fut.result()
                    pre_times.append(tp)
                    det_times.append(td)
                    post_times.append(tpo)
                    wall_times.append(wall)
                except Exception as e:
                    print(f"  [error] {e}")
                del futures[fut]
                completed += 1
                if next_id < args.requests + args.concurrency:
                    new_fut = ex.submit(worker, next_id)
                    futures[new_fut] = next_id
                    next_id += 1

    print("\nLatency breakdown (wall-clock per request):")
    print_row("wall (sum of 3 steps)", stats(wall_times))
    print_row("  preprocess (step 1)", stats(pre_times))
    print_row("  detection  (step 2, TRT)", stats(det_times))
    print_row("  postprocess (step 3)", stats(post_times))

    # Show percentage contribution
    det_mean = np.mean(det_times) * 1000
    wall_mean = np.mean(wall_times) * 1000
    print(f"\n  TRT detection share of wall time: {det_mean/wall_mean*100:.1f}%")


if __name__ == "__main__":
    args = parse_args()
    print(f"Dfine step benchmark | url={args.url} concurrency={args.concurrency} requests={args.requests}")
    print(f"Frame size: {args.height}x{args.width}")
    print(f"Steps: {args.steps}")

    # Run both: isolated per-step AND full chain
    run_step_benchmark(args)
    run_chain_benchmark(args)

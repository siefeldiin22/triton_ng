#!/usr/bin/env python3
"""
VideoMAE step-by-step benchmark: preprocess and classification (TRT).

Usage:
    python3 benchmark_videomae_steps.py
    python3 benchmark_videomae_steps.py --concurrency 25 --requests 200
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
    p.add_argument("--frames", type=int, default=16)
    return p.parse_args()


def stats(arr):
    a = np.array(arr) * 1000.0
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def print_row(label, s):
    print(
        f"  {label:<35} mean={s['mean']:7.1f}ms  "
        f"p50={s['p50']:7.1f}ms  p95={s['p95']:7.1f}ms  "
        f"p99={s['p99']:7.1f}ms  max={s['max']:7.1f}ms"
    )


def make_clip(num_frames, height, width):
    return np.random.randint(0, 256, (1, num_frames, height, width, 3), dtype=np.uint8)


def make_pixel_values(num_frames):
    return np.random.rand(1, 3, num_frames, 224, 224).astype(np.float32)


def infer_preprocess(client, clip):
    inp = grpcclient.InferInput("frames", list(clip.shape), "UINT8")
    inp.set_data_from_numpy(clip)

    outputs = [grpcclient.InferRequestedOutput("pixel_values")]

    t0 = time.perf_counter()
    res = client.infer("videomae_step=1_preprocess", inputs=[inp], outputs=outputs)
    elapsed = time.perf_counter() - t0

    pixel_values = res.as_numpy("pixel_values")
    return elapsed, pixel_values


def infer_classification(client, pixel_values):
    inp = grpcclient.InferInput("pixel_values", list(pixel_values.shape), "FP32")
    inp.set_data_from_numpy(pixel_values)

    outputs = [grpcclient.InferRequestedOutput("scores")]

    t0 = time.perf_counter()
    client.infer("videomae_step=2_classification", inputs=[inp], outputs=outputs)
    elapsed = time.perf_counter() - t0
    return elapsed


def infer_chain(client, num_frames, height, width):
    clip = make_clip(num_frames, height, width)
    t_pre, pixel_values = infer_preprocess(client, clip)
    t_cls = infer_classification(client, pixel_values)
    return t_pre, t_cls


def run_constant_concurrency(worker, concurrency, requests):
    completed = 0
    next_id = concurrency
    outputs = []

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(worker, i): i for i in range(concurrency)}

        while completed < requests:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    outputs.append(fut.result())
                except Exception as exc:
                    print(f"  [error] {exc}")
                del futures[fut]
                completed += 1
                if next_id < requests + concurrency:
                    nf = ex.submit(worker, next_id)
                    futures[nf] = next_id
                    next_id += 1
    return outputs


def run_isolated(args):
    clients = [grpcclient.InferenceServerClient(url=args.url) for _ in range(args.concurrency)]

    print("\n--- Benchmarking videomae_step=1_preprocess (isolated) ---")

    def worker_pre(i):
        clip = make_clip(args.frames, args.height, args.width)
        return infer_preprocess(clients[i % args.concurrency], clip)[0]

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker_pre, range(args.warmup)))

    pre_times = run_constant_concurrency(worker_pre, args.concurrency, args.requests)
    print_row("videomae_preprocess", stats(pre_times))

    print("\n--- Benchmarking videomae_step=2_classification (isolated) ---")

    def worker_cls(i):
        pixel_values = make_pixel_values(args.frames)
        return infer_classification(clients[i % args.concurrency], pixel_values)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker_cls, range(args.warmup)))

    cls_times = run_constant_concurrency(worker_cls, args.concurrency, args.requests)
    print_row("videomae_classification", stats(cls_times))


def run_chain(args):
    clients = [grpcclient.InferenceServerClient(url=args.url) for _ in range(args.concurrency)]

    def worker(i):
        t0 = time.perf_counter()
        t_pre, t_cls = infer_chain(clients[i % args.concurrency], args.frames, args.height, args.width)
        wall = time.perf_counter() - t0
        return t_pre, t_cls, wall

    print("\n--- Benchmarking full videomae chain (preprocess -> classification) ---")

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker, range(args.warmup)))

    pre_times, cls_times, wall_times = [], [], []

    results = run_constant_concurrency(worker, args.concurrency, args.requests)
    for t_pre, t_cls, wall in results:
        pre_times.append(t_pre)
        cls_times.append(t_cls)
        wall_times.append(wall)

    print("\nLatency breakdown (wall-clock per request):")
    print_row("wall (sum of 2 steps)", stats(wall_times))
    print_row("  preprocess (step 1)", stats(pre_times))
    print_row("  classification (step 2, TRT)", stats(cls_times))


def main():
    args = parse_args()
    print(f"VideoMAE step benchmark | url={args.url} concurrency={args.concurrency} requests={args.requests}")
    print(f"Clip shape: [1, {args.frames}, {args.height}, {args.width}, 3]")

    run_isolated(args)
    run_chain(args)


if __name__ == "__main__":
    main()

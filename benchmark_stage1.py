#!/usr/bin/env python3
"""
Stage 1 benchmark: dfine, yolofd, videomae in parallel — exactly as the pipeline does it.

Each "request" fires all three models simultaneously for a single frame/clip and
waits for all three to complete, matching the _process_single_sample pattern.

Usage:
    python3 benchmark_stage1.py                          # default: 25 concurrency, 200 requests
    python3 benchmark_stage1.py --concurrency 25 --requests 500
    python3 benchmark_stage1.py --models dfine yolofd    # skip videomae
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
    p.add_argument("--models", nargs="+",
                   default=["dfine", "yolofd", "videomae"],
                   choices=["dfine", "yolofd", "videomae"],
                   help="Which stage-1 models to benchmark")
    return p.parse_args()


def make_inputs(height, width):
    frame_np   = np.random.randint(0, 256, (1, height, width, 3), dtype=np.uint8)   # [1,H,W,3]
    clip_np    = np.random.randint(0, 256, (1, 16, height, width, 3), dtype=np.uint8)  # [1,T,H,W,3]
    return frame_np, clip_np


def infer_stage1(clients, model_flags, frame_np, clip_np):
    """
    Fire all enabled stage-1 models simultaneously and wait for all results.
    Returns elapsed seconds for the slowest (critical path).
    """
    results = {}

    def _infer_dfine():
        inp = grpcclient.InferInput("frame", list(frame_np.shape), "UINT8")
        inp.set_data_from_numpy(frame_np)
        t0 = time.perf_counter()
        clients["dfine"].infer("dfine", inputs=[inp])
        return time.perf_counter() - t0

    def _infer_yolofd():
        inp = grpcclient.InferInput("frame", list(frame_np.shape), "UINT8")
        inp.set_data_from_numpy(frame_np)
        t0 = time.perf_counter()
        clients["yolofd"].infer("yolofd", inputs=[inp])
        return time.perf_counter() - t0

    def _infer_videomae():
        inp = grpcclient.InferInput("frames", list(clip_np.shape), "UINT8")
        inp.set_data_from_numpy(clip_np)
        t0 = time.perf_counter()
        clients["videomae"].infer("videomae", inputs=[inp])
        return time.perf_counter() - t0

    tasks = {}
    wall_t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as ex:
        if model_flags["dfine"]:    tasks["dfine"]    = ex.submit(_infer_dfine)
        if model_flags["yolofd"]:   tasks["yolofd"]   = ex.submit(_infer_yolofd)
        if model_flags["videomae"]: tasks["videomae"] = ex.submit(_infer_videomae)

    wall_elapsed = time.perf_counter() - wall_t0
    per_model = {name: f.result() for name, f in tasks.items()}
    return wall_elapsed, per_model


def run(args):
    model_flags = {m: (m in args.models) for m in ["dfine", "yolofd", "videomae"]}

    # Each model gets its own gRPC channel to avoid serialization
    clients = {
        m: grpcclient.InferenceServerClient(url=args.url, verbose=False)
        for m in args.models
    }

    if not next(iter(clients.values())).is_server_live():
        raise RuntimeError(f"Triton at {args.url} is not live")

    frame_np, clip_np = make_inputs(args.height, args.width)

    print(f"Models under test : {args.models}")
    print(f"Frame shape       : {frame_np.shape}")
    print(f"Clip shape        : {clip_np.shape}")
    print(f"Concurrency       : {args.concurrency}")
    print(f"Requests          : {args.requests}  (warmup: {args.warmup})")
    print()

    print("Warming up...")
    for _ in range(args.warmup):
        infer_stage1(clients, model_flags, frame_np, clip_np)

    # --- sustained constant-concurrency loop ---
    wall_latencies = []
    per_model_latencies = {m: [] for m in args.models}
    errors = 0
    started = 0

    def _task():
        return infer_stage1(clients, model_flags, frame_np, clip_np)

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        in_flight = set()
        while started < min(args.concurrency, args.requests):
            in_flight.add(pool.submit(_task))
            started += 1

        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    wall_lat, per_model = fut.result()
                    wall_latencies.append(wall_lat)
                    for m, v in per_model.items():
                        per_model_latencies[m].append(v)
                except Exception as exc:
                    errors += 1
                    print(f"  ERROR: {exc}")
                if started < args.requests:
                    in_flight.add(pool.submit(_task))
                    started += 1

    elapsed = time.perf_counter() - t_start
    success = len(wall_latencies)

    print("=== Stage 1 Results ===")
    print(f"success: {success}/{args.requests}  errors: {errors}")
    print(f"elapsed: {elapsed:.2f}s   throughput: {success/elapsed:.2f} req/s\n")

    def _stats(label, arr_s):
        a = np.array(arr_s) * 1000
        print(f"  {label:<30}  mean={np.mean(a):7.1f}ms  "
              f"p50={np.percentile(a,50):7.1f}ms  "
              f"p95={np.percentile(a,95):7.1f}ms  "
              f"p99={np.percentile(a,99):7.1f}ms  "
              f"max={np.max(a):7.1f}ms")

    print("Latency breakdown (per request, wall-clock):")
    _stats("wall (critical path)", wall_latencies)
    for m in args.models:
        if per_model_latencies[m]:
            _stats(m, per_model_latencies[m])


if __name__ == "__main__":
    run(parse_args())

#!/usr/bin/env python3
"""
YOLOFD step-by-step benchmark: preprocess, detection (TRT), and postprocess.

Usage:
    python3 benchmark_yolofd_steps.py
    python3 benchmark_yolofd_steps.py --concurrency 25 --requests 200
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


def make_frame(height, width):
    return np.random.randint(0, 256, (1, height, width, 3), dtype=np.uint8)


def make_images():
    return np.random.rand(1, 3, 640, 640).astype(np.float32)


def make_output0():
    return np.random.rand(1, 8, 8400).astype(np.float32)


def make_orig_target_sizes(height, width):
    return np.array([[height, width]], dtype=np.int32)


def infer_preprocess(client, frame):
    inp = grpcclient.InferInput("frame", list(frame.shape), "UINT8")
    inp.set_data_from_numpy(frame)

    outputs = [
        grpcclient.InferRequestedOutput("images"),
        grpcclient.InferRequestedOutput("orig_target_sizes"),
    ]

    t0 = time.perf_counter()
    res = client.infer("yolofd_step=1_preprocess", inputs=[inp], outputs=outputs)
    elapsed = time.perf_counter() - t0

    images = res.as_numpy("images")
    orig_target_sizes = res.as_numpy("orig_target_sizes")
    return elapsed, images, orig_target_sizes


def infer_detection(client, images):
    inp = grpcclient.InferInput("images", list(images.shape), "FP32")
    inp.set_data_from_numpy(images)

    outputs = [grpcclient.InferRequestedOutput("output0")]

    t0 = time.perf_counter()
    res = client.infer("yolofd_step=2_detection", inputs=[inp], outputs=outputs)
    elapsed = time.perf_counter() - t0

    output0 = res.as_numpy("output0")
    return elapsed, output0


def infer_postprocess(client, output0, orig_target_sizes):
    in0 = grpcclient.InferInput("output0", list(output0.shape), "FP32")
    in1 = grpcclient.InferInput("orig_target_sizes", list(orig_target_sizes.shape), "INT32")
    in0.set_data_from_numpy(output0)
    in1.set_data_from_numpy(orig_target_sizes)

    outputs = [grpcclient.InferRequestedOutput("num_detections")]

    t0 = time.perf_counter()
    client.infer("yolofd_step=3_postprocess", inputs=[in0, in1], outputs=outputs)
    elapsed = time.perf_counter() - t0
    return elapsed


def infer_chain(client, height, width):
    frame = make_frame(height, width)
    t_pre, images, ots = infer_preprocess(client, frame)
    t_det, output0 = infer_detection(client, images)
    t_post = infer_postprocess(client, output0, ots)
    return t_pre, t_det, t_post


def run_isolated(args):
    clients = [grpcclient.InferenceServerClient(url=args.url) for _ in range(args.concurrency)]

    print("\n--- Benchmarking yolofd_step=1_preprocess (isolated) ---")

    def worker_pre(i):
        frame = make_frame(args.height, args.width)
        return infer_preprocess(clients[i % args.concurrency], frame)[0]

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker_pre, range(args.warmup)))

    pre_times = run_constant_concurrency(worker_pre, args.concurrency, args.requests)
    print_row("yolofd_preprocess", stats(pre_times))

    print("\n--- Benchmarking yolofd_step=2_detection (isolated) ---")

    def worker_det(i):
        images = make_images()
        return infer_detection(clients[i % args.concurrency], images)[0]

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker_det, range(args.warmup)))

    det_times = run_constant_concurrency(worker_det, args.concurrency, args.requests)
    print_row("yolofd_detection", stats(det_times))

    print("\n--- Benchmarking yolofd_step=3_postprocess (isolated) ---")

    def worker_post(i):
        output0 = make_output0()
        ots = make_orig_target_sizes(args.height, args.width)
        return infer_postprocess(clients[i % args.concurrency], output0, ots)

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker_post, range(args.warmup)))

    post_times = run_constant_concurrency(worker_post, args.concurrency, args.requests)
    print_row("yolofd_postprocess", stats(post_times))


def run_chain(args):
    clients = [grpcclient.InferenceServerClient(url=args.url) for _ in range(args.concurrency)]

    def worker(i):
        t0 = time.perf_counter()
        t_pre, t_det, t_post = infer_chain(clients[i % args.concurrency], args.height, args.width)
        wall = time.perf_counter() - t0
        return t_pre, t_det, t_post, wall

    print("\n--- Benchmarking full yolofd chain (preprocess -> detection -> postprocess) ---")

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(worker, range(args.warmup)))

    pre_times, det_times, post_times, wall_times = [], [], [], []

    results = run_constant_concurrency(worker, args.concurrency, args.requests)
    for t_pre, t_det, t_post, wall in results:
        pre_times.append(t_pre)
        det_times.append(t_det)
        post_times.append(t_post)
        wall_times.append(wall)

    print("\nLatency breakdown (wall-clock per request):")
    print_row("wall (sum of 3 steps)", stats(wall_times))
    print_row("  preprocess (step 1)", stats(pre_times))
    print_row("  detection  (step 2, TRT)", stats(det_times))
    print_row("  postprocess (step 3)", stats(post_times))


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


if __name__ == "__main__":
    args = parse_args()
    print(f"YOLOFD step benchmark | url={args.url} concurrency={args.concurrency} requests={args.requests}")
    print(f"Frame size: {args.height}x{args.width}")

    run_isolated(args)
    run_chain(args)

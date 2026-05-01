#!/usr/bin/env python3
"""
Stage 2 benchmark: face_analysis_inspireface and anpr_pipeline.

Stage 2 receives a cropped person frame (face_analysis) and a full frame + car
bboxes (anpr).  This script generates synthetic inputs of configurable sizes
so you can test each model independently at the specified concurrency.

Usage:
    python3 benchmark_stage2.py                           # default: 25 concurrency, 200 requests
    python3 benchmark_stage2.py --models face             # face analysis only
    python3 benchmark_stage2.py --models anpr             # anpr only
    python3 benchmark_stage2.py --models face anpr        # both in parallel (like the pipeline)
    python3 benchmark_stage2.py --crop-height 256 --crop-width 256   # larger crop
"""

import argparse
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Tuple

import numpy as np
import tritonclient.grpc as grpcclient


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="localhost:8301")
    p.add_argument("--concurrency", type=int, default=25)
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--models", nargs="+", default=["face", "anpr"],
                   choices=["face", "anpr"],
                   help="Which stage-2 models to benchmark")
    # face_analysis_inspireface: receives a cropped frame (person crop)
    p.add_argument("--crop-height", type=int, default=192,
                   help="Height of person crop sent to face_analysis_inspireface")
    p.add_argument("--crop-width", type=int, default=192,
                   help="Width of person crop sent to face_analysis_inspireface")
    # anpr_pipeline: receives full frame + car bboxes
    p.add_argument("--frame-height", type=int, default=480)
    p.add_argument("--frame-width", type=int, default=640)
    p.add_argument("--num-cars", type=int, default=2,
                   help="Number of synthetic car bboxes to pass to ANPR")
    p.add_argument(
        "--input-source",
        choices=["synthetic", "yolo"],
        default="yolo",
        help="Use synthetic inputs or bootstrap face/ANPR inputs from YOLO detections",
    )
    p.add_argument(
        "--yolo-model",
        type=str,
        default="yolofd",
        help="YOLO model used to bootstrap realistic Stage 2 inputs",
    )
    p.add_argument(
        "--frames-path",
        type=str,
        default="model_analyzer_inputs/pipeline/frames",
        help="Path to raw frames payload ([16,H,W,3] uint8) used as source image for YOLO bootstrap",
    )
    return p.parse_args()


def make_synthetic_inputs(args):
    # face_analysis: single cropped frame [H, W, 3] (max_batch_size=16 → send as batch-1)
    crop_np = np.random.randint(0, 256, (1, args.crop_height, args.crop_width, 3), dtype=np.uint8)

    # anpr: full frame [H, W, 3] (max_batch_size=0 → no batch dim)
    full_frame_np = np.random.randint(0, 256, (args.frame_height, args.frame_width, 3), dtype=np.uint8)
    # car bboxes [N, 4] as int32 — x1 y1 x2 y2
    cars_np = np.array(
        [[50 + i * 80, 60 + i * 30, 200 + i * 80, 250 + i * 30] for i in range(args.num_cars)],
        dtype=np.int32
    )

    return crop_np, full_frame_np, cars_np


def _clip_box(box: np.ndarray, width: int, height: int) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(np.int32)
    x1 = max(0, min(x1, width - 2))
    y1 = max(0, min(y1, height - 2))
    x2 = max(x1 + 1, min(x2, width - 1))
    y2 = max(y1 + 1, min(y2, height - 1))
    return np.array([x1, y1, x2, y2], dtype=np.int32)


def _center_crop(frame: np.ndarray, crop_h: int, crop_w: int) -> np.ndarray:
    h, w = frame.shape[:2]
    ch = min(crop_h, h)
    cw = min(crop_w, w)
    y1 = max(0, (h - ch) // 2)
    x1 = max(0, (w - cw) // 2)
    return frame[y1:y1 + ch, x1:x1 + cw]


def _load_reference_frame(args) -> np.ndarray:
    """Load one realistic frame from model_analyzer payload; fallback to random if unavailable."""
    expected = 16 * args.frame_height * args.frame_width * 3
    if os.path.exists(args.frames_path):
        raw = np.fromfile(args.frames_path, dtype=np.uint8)
        if raw.size >= expected:
            frames = raw[:expected].reshape(16, args.frame_height, args.frame_width, 3)
            # Use last frame to mirror stage-1 behaviour in pipeline.
            return frames[-1].copy()
    return np.random.randint(0, 256, (args.frame_height, args.frame_width, 3), dtype=np.uint8)


def build_inputs_from_yolo(client, args) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]:
    """
    Run YOLO once on a frame and derive realistic Stage 2 inputs:
      - face crop: top-scoring detected box crop
      - anpr car boxes: top-N detected boxes
    If YOLO returns no boxes, fall back to synthetic-like defaults.
    """
    # Use a realistic frame payload when available.
    full_frame_np = _load_reference_frame(args)
    frame_batched = full_frame_np[None, ...]

    inp = grpcclient.InferInput("frame", list(frame_batched.shape), "UINT8")
    inp.set_data_from_numpy(frame_batched)
    res = client.infer(
        args.yolo_model,
        inputs=[inp],
        outputs=[
            grpcclient.InferRequestedOutput("num_detections"),
            grpcclient.InferRequestedOutput("scores"),
            grpcclient.InferRequestedOutput("boxes"),
        ],
    )

    num_dets_np = res.as_numpy("num_detections")
    scores_np = res.as_numpy("scores")
    boxes_np = res.as_numpy("boxes")

    n = int(np.asarray(num_dets_np).reshape(-1)[0]) if num_dets_np is not None else 0

    if boxes_np is None or n <= 0:
        crop = _center_crop(full_frame_np, args.crop_height, args.crop_width)
        crop_np = crop[None, ...]
        cars_np = np.array(
            [[50 + i * 80, 60 + i * 30, 200 + i * 80, 250 + i * 30] for i in range(args.num_cars)],
            dtype=np.int32,
        )
        return crop_np, full_frame_np, cars_np, 0, True

    boxes = np.asarray(boxes_np)[:n].astype(np.float32)
    scores = np.asarray(scores_np)[:n].astype(np.float32)

    if boxes.shape[0] == 0:
        crop = _center_crop(full_frame_np, args.crop_height, args.crop_width)
        crop_np = crop[None, ...]
        cars_np = np.array(
            [[50 + i * 80, 60 + i * 30, 200 + i * 80, 250 + i * 30] for i in range(args.num_cars)],
            dtype=np.int32,
        )
        return crop_np, full_frame_np, cars_np, 0, True

    # Sort by score descending and clip to frame bounds.
    order = np.argsort(scores)[::-1]
    boxes = boxes[order]

    h, w = full_frame_np.shape[:2]
    boxes_i32 = np.array([_clip_box(b, w, h) for b in boxes], dtype=np.int32)

    # Face crop from top-scoring YOLO box.
    x1, y1, x2, y2 = boxes_i32[0]
    crop = full_frame_np[y1:y2, x1:x2]
    if crop.size == 0:
        crop = _center_crop(full_frame_np, args.crop_height, args.crop_width)
    crop_np = crop[None, ...]

    # ANPR car boxes from top-N YOLO boxes.
    k = max(1, min(args.num_cars, boxes_i32.shape[0]))
    cars_np = boxes_i32[:k].astype(np.int32)

    return crop_np, full_frame_np, cars_np, int(boxes_i32.shape[0]), False


def infer_face(client, crop_np):
    inp = grpcclient.InferInput("frame", list(crop_np.shape), "UINT8")
    inp.set_data_from_numpy(crop_np)
    t0 = time.perf_counter()
    client.infer("face_analysis_inspireface", inputs=[inp])
    return time.perf_counter() - t0


def infer_anpr(client, full_frame_np, cars_np):
    img_inp  = grpcclient.InferInput("IMAGE",     list(full_frame_np.shape), "UINT8")
    bbox_inp = grpcclient.InferInput("CAR_BBOXES", list(cars_np.shape),      "INT32")
    img_inp.set_data_from_numpy(full_frame_np)
    bbox_inp.set_data_from_numpy(cars_np)
    t0 = time.perf_counter()
    client.infer("anpr_pipeline", inputs=[img_inp, bbox_inp])
    return time.perf_counter() - t0


def infer_stage2(clients, model_flags, crop_np, full_frame_np, cars_np):
    """
    Fire all enabled stage-2 models simultaneously (matching pipeline behaviour)
    and return (wall_elapsed, {model: latency}).
    """
    tasks = {}
    wall_t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        if model_flags["face"]:
            tasks["face"] = ex.submit(infer_face, clients["face"], crop_np)
        if model_flags["anpr"]:
            tasks["anpr"] = ex.submit(infer_anpr, clients["anpr"], full_frame_np, cars_np)

    wall_elapsed = time.perf_counter() - wall_t0
    per_model = {name: f.result() for name, f in tasks.items()}
    return wall_elapsed, per_model


def run(args):
    model_flags = {m: (m in args.models) for m in ["face", "anpr"]}

    clients = {
        m: grpcclient.InferenceServerClient(url=args.url, verbose=False)
        for m in args.models
    }

    if not next(iter(clients.values())).is_server_live():
        raise RuntimeError(f"Triton at {args.url} is not live")

    if args.input_source == "yolo":
        yolo_client = grpcclient.InferenceServerClient(url=args.url, verbose=False)
        crop_np, full_frame_np, cars_np, yolo_detected, yolo_fallback = build_inputs_from_yolo(yolo_client, args)
    else:
        crop_np, full_frame_np, cars_np = make_synthetic_inputs(args)
        yolo_detected = -1
        yolo_fallback = False

    model_full = {"face": "face_analysis_inspireface", "anpr": "anpr_pipeline"}
    print(f"Models under test : {[model_full[m] for m in args.models]}")
    print(f"Input source      : {args.input_source}")
    if yolo_detected >= 0:
        print(f"YOLO detections   : {yolo_detected}")
        print(f"YOLO fallback used: {yolo_fallback}")
    print(f"Crop shape (face) : {crop_np.shape}")
    print(f"Frame shape (anpr): {full_frame_np.shape}  cars: {len(cars_np)}")
    if "anpr" in args.models and len(cars_np) > 0:
        areas = (cars_np[:, 2] - cars_np[:, 0]) * (cars_np[:, 3] - cars_np[:, 1])
        print(f"ANPR boxes area   : min={areas.min()} px  max={areas.max()} px")
    print(f"Concurrency       : {args.concurrency}")
    print(f"Requests          : {args.requests}  (warmup: {args.warmup})")
    print()

    print("Warming up...")
    for _ in range(args.warmup):
        infer_stage2(clients, model_flags, crop_np, full_frame_np, cars_np)

    # --- sustained constant-concurrency loop ---
    wall_latencies = []
    per_model_latencies = {m: [] for m in args.models}
    errors = 0
    started = 0

    def _task():
        return infer_stage2(clients, model_flags, crop_np, full_frame_np, cars_np)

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

    print("=== Stage 2 Results ===")
    print(f"success: {success}/{args.requests}  errors: {errors}")
    print(f"elapsed: {elapsed:.2f}s   throughput: {success/elapsed:.2f} req/s\n")

    def _stats(label, arr_s):
        a = np.array(arr_s) * 1000
        print(f"  {label:<34}  mean={np.mean(a):7.1f}ms  "
              f"p50={np.percentile(a,50):7.1f}ms  "
              f"p95={np.percentile(a,95):7.1f}ms  "
              f"p99={np.percentile(a,99):7.1f}ms  "
              f"max={np.max(a):7.1f}ms")

    print("Latency breakdown (per request, wall-clock):")
    _stats("wall (critical path)", wall_latencies)
    label_map = {"face": "face_analysis_inspireface", "anpr": "anpr_pipeline"}
    for m in args.models:
        if per_model_latencies[m]:
            _stats(label_map[m], per_model_latencies[m])


if __name__ == "__main__":
    run(parse_args())

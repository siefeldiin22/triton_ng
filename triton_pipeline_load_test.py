#!/usr/bin/env python3
"""
Sustained pipeline load test with constant in-flight concurrency.

This can be used instead of model_analyzer when you want a direct Python test
that keeps exactly N requests in flight (default: 25) and reports latency /
throughput statistics.
"""

import argparse
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import tritonclient.grpc as grpcclient
from PIL import Image, ImageDraw, ImageFont


def parse_args():
    parser = argparse.ArgumentParser(description="Sustained Triton pipeline load test")
    parser.add_argument("--url", default="localhost:8301", help="Triton gRPC endpoint host:port")
    parser.add_argument("--model", default="pipeline", help="Model name")
    parser.add_argument("--input-dir", default="model_analyzer_inputs/pipeline", help="Input data directory")
    parser.add_argument("--concurrency", type=int, default=25, help="Target in-flight requests")
    parser.add_argument("--requests", type=int, default=500, help="Total request count")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup requests before timing")
    parser.add_argument("--height", type=int, default=480, help="Frame height for reshaping")
    parser.add_argument("--width", type=int, default=640, help="Frame width for reshaping")
    parser.add_argument(
        "--annotated-out",
        default="last_request_overlay.png",
        help="Path to save annotated image for the last captured request",
    )
    return parser.parse_args()


def load_payload(input_dir, height, width):
    """Load model_analyzer input files and prepare one reusable payload."""
    frames_path = os.path.join(input_dir, "frames")
    required_models_path = os.path.join(input_dir, "required_models")
    owl_labels_path = os.path.join(input_dir, "owl_labels")

    if not os.path.exists(frames_path):
        raise FileNotFoundError(f"Missing frames file: {frames_path}")
    if not os.path.exists(required_models_path):
        raise FileNotFoundError(f"Missing required_models file: {required_models_path}")

    # frames file is raw UINT8 bytes for shape [16, H, W, 3]
    frames_raw = np.fromfile(frames_path, dtype=np.uint8)
    expected = 16 * height * width * 3
    if frames_raw.size < expected:
        raise ValueError(
            f"frames file too small: got {frames_raw.size} bytes, need at least {expected} "
            f"for shape [16,{height},{width},3]"
        )
    frames_np = frames_raw[:expected].reshape(16, height, width, 3)

    # required_models / owl_labels are UTF-8 bytes in UINT8 tensor form.
    required_models_np = np.fromfile(required_models_path, dtype=np.uint8)
    owl_labels_np = None
    if os.path.exists(owl_labels_path):
        owl_flat = np.fromfile(owl_labels_path, dtype=np.uint8)
        owl_labels_np = owl_flat.reshape(1, -1)

    return frames_np, required_models_np, owl_labels_np


# All pipeline output tensor names.
_PIPELINE_OUTPUTS = [
    "videomae_scores",
    "dfine_scores", "dfine_labels", "dfine_boxes", "dfine_num_detections",
    "yolo_scores", "yolo_labels", "yolo_boxes", "yolo_num_detections",
    "owl_scores", "owl_labels", "owl_boxes",
    "PLATE_NUMBER", "PLATE_CODE", "PLATE_BBOX", "NUMBER_SCORE", "CODE_SCORE",
    "megatron_bboxes", "megatron_det_scores", "megatron_embeddings",
    "megatron_yaw", "megatron_pitch", "megatron_roll",
    "megatron_quality", "megatron_age_bracket", "megatron_gender", "megatron_race",
    "siglip_output",
    "person_boxes", "cropped_frame", "combined_bbox",
]


def _fmt_output(name: str, arr) -> str:
    """One-line human-readable summary of a pipeline output tensor."""
    if arr is None:
        return f"  {name}: <none>"
    a = np.asarray(arr)
    # String-type outputs (PLATE_NUMBER, PLATE_CODE)
    if a.dtype.kind in ("S", "U", "O"):
        flat = a.ravel()
        vals = ", ".join(str(v.decode() if isinstance(v, bytes) else v) for v in flat[:8])
        return f"  {name}: [{vals}]  shape={a.shape}"
    # Scalar / tiny arrays — show full values
    if a.size <= 12:
        return f"  {name}: {a.ravel().tolist()}  shape={a.shape}  dtype={a.dtype}"
    # Larger tensors — show shape + stats
    nonzero = int(np.count_nonzero(a))
    return (
        f"  {name}: shape={a.shape}  dtype={a.dtype}  "
        f"min={float(a.min()):.4g}  max={float(a.max()):.4g}  "
        f"nonzero={nonzero}"
    )


def _parse_dfine_labels(labels_raw, num_dets: int):
    if labels_raw is None or num_dets <= 0:
        return []
    try:
        s = np.asarray(labels_raw, dtype=np.uint8).tobytes().decode("utf-8")
        labels = s.split(",") if s else []
        return labels[:num_dets]
    except Exception:
        return []


def _videomae_summary(scores):
    """Map VideoMAE scores to Non-violence / Violence summary."""
    if scores is None:
        return "VideoMAE: <none>", None, None
    s = np.asarray(scores).reshape(-1)
    if s.size == 0:
        return "VideoMAE: empty", None, None
    if s.size >= 2:
        nv = float(s[0])
        vv = float(s[1])
        label = "Violence" if vv >= nv else "Non-violence"
        conf = max(nv, vv)
        return f"VideoMAE: {label} ({conf:.4f})", nv, vv
    val = float(s[0])
    label = "Violence" if val >= 0.5 else "Non-violence"
    nv = 1.0 - val
    vv = val
    return f"VideoMAE: {label} ({val:.4f})", nv, vv


def _decode_text_value(v):
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", errors="replace")
    return str(v)


def save_annotated_image(frames_np, outputs, out_path):
    """Save one annotated frame with key pipeline outputs from the last request."""
    frame = np.asarray(frames_np[-1]).astype(np.uint8, copy=False)
    image = Image.fromarray(frame, mode="RGB").convert("RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    draw.font = font

    c_vehicle = (44, 182, 125, 255)
    c_person = (255, 196, 61, 255)
    c_anpr = (66, 135, 245, 255)
    c_megatron = (197, 99, 255, 255)
    c_caption_bg = (0, 0, 0, 180)

    vehicle_labels = {
        "car", "bus", "truck", "van", "pickup", "pickup truck", "suv", "jeep", "taxi"
    }
    person_labels = {"person"}

    # Draw only DFINE vehicle/person boxes.
    df_n = int(np.asarray(outputs.get("dfine_num_detections", [0])).reshape(-1)[0]) if outputs.get("dfine_num_detections") is not None else 0
    df_boxes = np.asarray(outputs.get("dfine_boxes")) if outputs.get("dfine_boxes") is not None else np.empty((0, 4), dtype=np.float32)
    df_scores = np.asarray(outputs.get("dfine_scores")) if outputs.get("dfine_scores") is not None else np.empty((0,), dtype=np.float32)
    df_labels = _parse_dfine_labels(outputs.get("dfine_labels"), df_n)

    shown_people = 0
    shown_vehicles = 0
    for i in range(min(df_n, len(df_boxes), len(df_scores), len(df_labels))):
        x1, y1, x2, y2 = [int(v) for v in df_boxes[i]]
        label = df_labels[i].strip().lower()
        if label in vehicle_labels:
            color = c_vehicle
            shown_vehicles += 1
        elif label in person_labels:
            color = c_person
            shown_people += 1
        else:
            continue

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        txt = f"{label} {float(df_scores[i]):.2f}"
        tw = int(draw.textlength(txt)) + 8
        ty = max(0, y1 - 16)
        draw.rectangle([x1, ty, x1 + tw, ty + 14], fill=c_caption_bg)
        draw.text((x1 + 4, ty + 2), txt, fill=color)

    # Top status ribbon.
    vtxt, nv_score, v_score = _videomae_summary(outputs.get("videomae_scores"))
    yolo_n = int(np.asarray(outputs.get("yolo_num_detections", [0])).reshape(-1)[0]) if outputs.get("yolo_num_detections") is not None else 0
    top_text = f"{vtxt} | DFINE vehicles={shown_vehicles} persons={shown_people} | YOLO detections={yolo_n}"
    draw.rectangle([0, 0, image.width, 22], fill=(0, 0, 0, 185))
    draw.text((8, 6), top_text, fill=(255, 255, 255, 255))

    # Draw ANPR predictions on-frame.
    plate_bbox = np.asarray(outputs.get("PLATE_BBOX")) if outputs.get("PLATE_BBOX") is not None else np.empty((0, 4), dtype=np.int32)
    pn = np.asarray(outputs.get("PLATE_NUMBER")).reshape(-1) if outputs.get("PLATE_NUMBER") is not None else np.array([])
    pc = np.asarray(outputs.get("PLATE_CODE")).reshape(-1) if outputs.get("PLATE_CODE") is not None else np.array([])
    ns = np.asarray(outputs.get("NUMBER_SCORE")).reshape(-1) if outputs.get("NUMBER_SCORE") is not None else np.array([])
    cs = np.asarray(outputs.get("CODE_SCORE")).reshape(-1) if outputs.get("CODE_SCORE") is not None else np.array([])
    for i in range(min(len(plate_bbox), 12)):
        x1, y1, x2, y2 = [int(v) for v in plate_bbox[i]]
        draw.rectangle([x1, y1, x2, y2], outline=c_anpr, width=3)
        pnum = _decode_text_value(pn[i]) if i < len(pn) else ""
        pcode = _decode_text_value(pc[i]) if i < len(pc) else ""
        nsv = float(ns[i]) if i < len(ns) else 0.0
        csv = float(cs[i]) if i < len(cs) else 0.0
        txt = f"ANPR {pnum} {pcode} n={nsv:.2f} c={csv:.2f}"
        tw = int(draw.textlength(txt)) + 8
        ty = min(max(24, y2 + 2), image.height - 16)
        draw.rectangle([x1, ty, min(image.width - 1, x1 + tw), ty + 14], fill=c_caption_bg)
        draw.text((x1 + 4, ty + 2), txt, fill=c_anpr)

    # Draw Megatron face predictions on-frame (offset from combined crop bbox).
    mg_boxes = np.asarray(outputs.get("megatron_bboxes")) if outputs.get("megatron_bboxes") is not None else np.empty((0, 4), dtype=np.int32)
    mg_det = np.asarray(outputs.get("megatron_det_scores")).reshape(-1) if outputs.get("megatron_det_scores") is not None else np.array([])
    mg_q = np.asarray(outputs.get("megatron_quality")).reshape(-1) if outputs.get("megatron_quality") is not None else np.array([])
    cb = np.asarray(outputs.get("combined_bbox")).reshape(-1, 4) if outputs.get("combined_bbox") is not None else np.empty((0, 4), dtype=np.int32)
    ox, oy = (int(cb[0, 0]), int(cb[0, 1])) if cb.shape[0] > 0 else (0, 0)
    for i in range(min(len(mg_boxes), 16)):
        x1, y1, x2, y2 = [int(v) for v in mg_boxes[i]]
        gx1, gy1, gx2, gy2 = x1 + ox, y1 + oy, x2 + ox, y2 + oy
        draw.rectangle([gx1, gy1, gx2, gy2], outline=c_megatron, width=2)
        d = float(mg_det[i]) if i < len(mg_det) else 0.0
        q = float(mg_q[i]) if i < len(mg_q) else 0.0
        txt = f"MEG face d={d:.2f} q={q:.2f}"
        tw = int(draw.textlength(txt)) + 8
        ty = max(24, gy1 - 16)
        draw.rectangle([gx1, ty, min(image.width - 1, gx1 + tw), ty + 14], fill=c_caption_bg)
        draw.text((gx1 + 4, ty + 2), txt, fill=c_megatron)

    # Keep a compact bottom-left legend for model outputs without boxes.
    legend = []
    if nv_score is not None and v_score is not None:
        legend.append(f"VideoMAE non-violence={nv_score:.4f} violence={v_score:.4f}")
    legend.append("Boxes shown: DFINE(vehicle/person), ANPR, Megatron")
    lh = 16 * len(legend) + 8
    y0 = image.height - lh - 4
    draw.rectangle([4, y0, min(image.width - 4, 620), image.height - 4], fill=(0, 0, 0, 165))
    for idx, line in enumerate(legend):
        draw.text((10, y0 + 4 + idx * 16), line, fill=(255, 255, 255, 255))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    image.convert("RGB").save(out_path)


def infer_once(client, model_name, frames_np, required_models_np, owl_labels_np,
               capture_outputs: bool = False):
    """Send one inference request and return (latency_seconds, outputs_dict_or_None)."""
    inputs = [
        grpcclient.InferInput("frames", list(frames_np.shape), "UINT8"),
        grpcclient.InferInput("required_models", list(required_models_np.shape), "UINT8"),
    ]
    inputs[0].set_data_from_numpy(frames_np)
    inputs[1].set_data_from_numpy(required_models_np)

    if owl_labels_np is not None:
        owl_input = grpcclient.InferInput("owl_labels", list(owl_labels_np.shape), "UINT8")
        owl_input.set_data_from_numpy(owl_labels_np)
        inputs.append(owl_input)

    requested = [grpcclient.InferRequestedOutput(n) for n in _PIPELINE_OUTPUTS] if capture_outputs else []

    t0 = time.perf_counter()
    result = client.infer(model_name=model_name, inputs=inputs, outputs=requested if requested else None)
    elapsed = time.perf_counter() - t0

    if capture_outputs:
        outputs = {}
        for name in _PIPELINE_OUTPUTS:
            try:
                outputs[name] = result.as_numpy(name)
            except Exception:
                outputs[name] = None
        return elapsed, outputs
    return elapsed, None


def run_test(args):
    frames_np, required_models_np, owl_labels_np = load_payload(args.input_dir, args.height, args.width)
    client = grpcclient.InferenceServerClient(url=args.url, verbose=False)
    if not client.is_server_live():
        raise RuntimeError(f"Triton server at {args.url} is not live")

    print(f"Loaded inputs from: {args.input_dir}")
    print(f"frames shape: {frames_np.shape}, required_models len: {required_models_np.shape[0]}")
    if owl_labels_np is not None:
        print(f"owl_labels shape: {owl_labels_np.shape}")
    print(f"Target concurrency: {args.concurrency}")
    print(f"Measured requests: {args.requests}, warmup: {args.warmup}")

    # Warmup
    for _ in range(args.warmup):
        infer_once(client, args.model, frames_np, required_models_np, owl_labels_np)

    latencies = []
    last_outputs = None
    started = 0
    completed = 0
    errors = 0

    def _submit(capture=False):
        return pool.submit(infer_once, client, args.model, frames_np, required_models_np,
                           owl_labels_np, capture)

    start_time = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        in_flight = set()

        while started < min(args.concurrency, args.requests):
            in_flight.add(_submit())
            started += 1

        while in_flight:
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    elapsed, outputs = fut.result()
                    latencies.append(elapsed)
                    if outputs is not None:
                        last_outputs = outputs
                except Exception as exc:
                    errors += 1
                    print(f"Request failed: {exc}")
                completed += 1

                if started < args.requests:
                    # Capture outputs on the very last request
                    is_last = (started == args.requests - 1)
                    in_flight.add(_submit(capture=is_last))
                    started += 1

    elapsed = time.perf_counter() - start_time
    success = len(latencies)

    if success == 0:
        print("No successful requests.")
        return

    lat_ms = np.array(latencies) * 1000.0
    print("\n=== Results ===")
    print(f"success: {success}/{args.requests}, errors: {errors}")
    print(f"elapsed: {elapsed:.2f}s")
    print(f"throughput: {success / elapsed:.2f} req/s")
    print(f"latency p50: {np.percentile(lat_ms, 50):.2f} ms")
    print(f"latency p95: {np.percentile(lat_ms, 95):.2f} ms")
    print(f"latency p99: {np.percentile(lat_ms, 99):.2f} ms")
    print(f"latency mean: {np.mean(lat_ms):.2f} ms")
    print(f"latency min/max: {np.min(lat_ms):.2f} / {np.max(lat_ms):.2f} ms")

    if last_outputs:
        print("\n=== Last Request Outputs ===")
        for name in _PIPELINE_OUTPUTS:
            print(_fmt_output(name, last_outputs.get(name)))
        save_annotated_image(frames_np, last_outputs, args.annotated_out)
        print(f"\nSaved annotated output image: {args.annotated_out}")


def main():
    args = parse_args()
    run_test(args)


if __name__ == "__main__":
    main()

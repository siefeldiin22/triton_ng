#!/usr/bin/env python3
"""
ANPR gRPC scaling test — compare against HTTP baseline.
gRPC uses binary encoding, cutting per-request payload from ~3MB JSON to ~900KB binary.
"""
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw
import statistics

try:
    import tritonclient.grpc as grpcclient
except ImportError:
    raise SystemExit("Install tritonclient: pip install tritonclient[grpc]")

TRITON_GRPC = "localhost:8301"
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
CONCURRENCY_LEVELS = [2, 4, 8, 16, 25, 32]
NUM_REQUESTS = 32


def make_synthetic_plate_image(h=IMAGE_HEIGHT, w=IMAGE_WIDTH):
    img = Image.new("RGB", (w, h), color=(70, 80, 90))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 80, w - 30, h - 60], fill=(100, 110, 120))
    px, py, pw, ph = 180, 250, 240, 58
    draw.rectangle([px, py, px + pw, py + ph], fill=(245, 245, 245))
    draw.rectangle([px, py, px + pw, py + ph], outline=(0, 0, 0), width=3)
    for j in range(7):
        cx = px + 10 + j * 31
        draw.rectangle([cx, py + 8, cx + 20, py + 48], fill=(15, 15, 15))
    return np.array(img)


def make_anpr_grpc_request(client, image, bboxes):
    inputs = [
        grpcclient.InferInput("IMAGE", list(image.shape), "UINT8"),
        grpcclient.InferInput("CAR_BBOXES", list(bboxes.shape), "INT32"),
    ]
    inputs[0].set_data_from_numpy(image)
    inputs[1].set_data_from_numpy(bboxes)
    outputs = [
        grpcclient.InferRequestedOutput("PLATE_NUMBER"),
        grpcclient.InferRequestedOutput("PLATE_BBOX"),
    ]
    start = time.time()
    try:
        client.infer("anpr_pipeline", inputs, outputs=outputs)
        return time.time() - start, True
    except Exception as e:
        return time.time() - start, False


def test_concurrency(concurrency):
    results = []
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for _ in range(NUM_REQUESTS):
            image = make_synthetic_plate_image()
            bboxes = np.array([[30, 80, IMAGE_WIDTH - 30, IMAGE_HEIGHT - 60]], dtype=np.int32)
            client = grpcclient.InferenceServerClient(url=TRITON_GRPC, verbose=False)
            futures.append(executor.submit(make_anpr_grpc_request, client, image, bboxes))

        for f in as_completed(futures):
            latency, ok = f.result()
            if ok:
                results.append(latency)

    total_time = time.time() - start_time
    if results:
        return {
            "concurrency": concurrency,
            "successful": len(results),
            "latency_mean": statistics.mean(results),
            "latency_p95": sorted(results)[int(len(results) * 0.95)],
            "latency_max": max(results),
            "throughput": len(results) / total_time,
        }
    return None


def main():
    print("ANPR gRPC Scaling Test (binary transport vs HTTP JSON)")
    print(f"Requests per level: {NUM_REQUESTS}")
    print()

    results = []
    for concurrency in CONCURRENCY_LEVELS:
        result = test_concurrency(concurrency)
        if result:
            results.append(result)
            print(f"✓ Concurrency {concurrency:2d}: {result['throughput']:6.2f} req/s | "
                  f"Latency: {result['latency_mean']:.4f}s (P95: {result['latency_p95']:.4f}s)")

    print()
    print("=" * 80)
    print(f"{'Concurrency':<12} {'Throughput':<15} {'Latency (ms)':<20} {'P95 (ms)':<15}")
    print("-" * 80)
    for r in results:
        print(f"{r['concurrency']:<12} {r['throughput']:<15.2f} "
              f"{r['latency_mean']*1000:<20.2f} {r['latency_p95']*1000:<15.2f}")

    if results:
        best = max(results, key=lambda x: x["throughput"])
        print(f"\nPeak: {best['throughput']:.2f} req/s @ concurrency {best['concurrency']}")


if __name__ == "__main__":
    main()

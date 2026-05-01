#!/usr/bin/env python3
"""
Extended ANPR performance test with multiple concurrency levels.
Uses synthetic plate images to ensure IWPOD+TrOCR slow path is exercised.
"""
import time
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image, ImageDraw
import statistics

TRITON_URL = "http://localhost:8300/v2/models/anpr_pipeline/infer"
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
CONCURRENCY_LEVELS = [2, 4, 8, 16, 25, 32]
NUM_REQUESTS = 32


def make_synthetic_plate_image(h=IMAGE_HEIGHT, w=IMAGE_WIDTH, num_plates=2):
    """
    Generate a car-like image with synthetic plate regions to trigger IWPOD detection.
    High-contrast white rectangle with dark character blocks simulates a license plate.
    """
    img = Image.new('RGB', (w, h), color=(70, 80, 90))
    draw = ImageDraw.Draw(img)

    # Car body
    draw.rectangle([30, 80, w - 30, h - 60], fill=(100, 110, 120))

    # Draw num_plates plates at different y positions
    for i in range(num_plates):
        px = 180 + i * 20
        py = 250 + i * 60
        pw, ph = 240, 58
        # White plate background, black border
        draw.rectangle([px, py, px + pw, py + ph], fill=(245, 245, 245))
        draw.rectangle([px, py, px + pw, py + ph], outline=(0, 0, 0), width=3)
        # Dark character blocks simulating plate text
        for j in range(7):
            cx = px + 10 + j * 31
            draw.rectangle([cx, py + 8, cx + 20, py + 48], fill=(15, 15, 15))

    return np.array(img)


def generate_plate_anpr_input():
    """Generate synthetic image with plates and corresponding car bbox."""
    image = make_synthetic_plate_image()
    # Full-frame car bbox so the whole image is searched for plates
    bboxes = np.array([[30, 80, IMAGE_WIDTH - 30, IMAGE_HEIGHT - 60]], dtype=np.int32)
    return image, bboxes


def make_anpr_request(image, bboxes):
    """Send inference request to ANPR pipeline."""
    payload = {
        "inputs": [
            {
                "name": "IMAGE",
                "shape": list(image.shape),
                "datatype": "UINT8",
                "data": image.flatten().tolist()
            },
            {
                "name": "CAR_BBOXES",
                "shape": list(bboxes.shape),
                "datatype": "INT32",
                "data": bboxes.flatten().tolist()
            }
        ],
        "outputs": []
    }
    
    start = time.time()
    try:
        response = requests.post(TRITON_URL, json=payload, timeout=60)
        latency = time.time() - start
        return latency, response.status_code
    except Exception as e:
        latency = time.time() - start
        return latency, None


def test_concurrency(concurrency):
    """Test at a specific concurrency level."""
    results = []
    
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for _ in range(NUM_REQUESTS):
            image, bboxes = generate_plate_anpr_input()
            futures.append(executor.submit(make_anpr_request, image, bboxes))
        
        for future in as_completed(futures):
            latency, status = future.result()
            if status == 200:
                results.append(latency)
    
    total_time = time.time() - start_time
    
    if results:
        return {
            "concurrency": concurrency,
            "successful": len(results),
            "total": NUM_REQUESTS,
            "latency_mean": statistics.mean(results),
            "latency_median": statistics.median(results),
            "latency_p95": sorted(results)[int(len(results) * 0.95)],
            "latency_max": max(results),
            "throughput": len(results) / total_time,
            "total_time": total_time
        }
    return None


def main():
    print("ANPR Pipeline Concurrency Scaling Test (with synthetic plate images)")
    print(f"Requests per level: {NUM_REQUESTS}")
    print(f"Note: Synthetic plate images ensure IWPOD+TrOCR slow path is exercised")
    print()
    print("Running tests...")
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
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Concurrency':<12} {'Throughput':<15} {'Latency (ms)':<20} {'P95 (ms)':<15} {'Max (ms)':<15}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['concurrency']:<12} {r['throughput']:<15.2f} "
              f"{r['latency_mean']*1000:<20.2f} {r['latency_p95']*1000:<15.2f} {r['latency_max']*1000:<15.2f}")
    
    # Find peak throughput
    max_result = max(results, key=lambda x: x['throughput'])
    print()
    print(f"Peak Throughput: {max_result['throughput']:.2f} req/s @ concurrency {max_result['concurrency']}")


if __name__ == "__main__":
    main()

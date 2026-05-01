#!/usr/bin/env python3
"""
Performance test for ANPR pipeline.
Tests inference latency, throughput, and consistency with concurrent requests.
"""
import time
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import statistics

TRITON_URL = "http://localhost:8300/v2/models/anpr_pipeline/infer"
CONCURRENCY = 8
NUM_REQUESTS = 32
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
NUM_CARS = 3  # Number of car bounding boxes per request


def generate_dummy_anpr_input():
    """Generate dummy image and car bounding boxes."""
    # IMAGE: [H, W, 3] UINT8
    image = np.random.randint(0, 256, (IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)
    
    # CAR_BBOXES: [N, 4] INT32 (x1, y1, x2, y2)
    bboxes = np.random.randint(0, 640, (NUM_CARS, 4), dtype=np.int32)
    # Ensure x1 < x2 and y1 < y2
    bboxes[:, [0, 2]] = np.sort(bboxes[:, [0, 2]], axis=1)
    bboxes[:, [1, 3]] = np.sort(bboxes[:, [1, 3]], axis=1)
    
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
        return latency, response.status_code, response.json() if response.status_code == 200 else None
    except Exception as e:
        latency = time.time() - start
        return latency, None, str(e)


def worker(queue):
    """Worker thread for concurrent requests."""
    image, bboxes = generate_dummy_anpr_input()
    latency, status, response = make_anpr_request(image, bboxes)
    return {"latency": latency, "status": status, "response": response}


def main():
    print(f"ANPR Pipeline Performance Test")
    print(f"Concurrency: {CONCURRENCY}")
    print(f"Total Requests: {NUM_REQUESTS}")
    print(f"Image Size: {IMAGE_HEIGHT}x{IMAGE_WIDTH}")
    print(f"Car Bboxes: {NUM_CARS} per request")
    print()
    
    results = []
    errors = 0
    
    print("Sending requests...")
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = [executor.submit(worker, i) for i in range(NUM_REQUESTS)]
        
        completed = 0
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1
            
            if result["status"] != 200:
                errors += 1
            
            if completed % 8 == 0:
                print(f"  Completed {completed}/{NUM_REQUESTS}")
    
    total_time = time.time() - start_time
    
    # Extract latencies from successful requests
    latencies = [r["latency"] for r in results if r["status"] == 200]
    
    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Total Time: {total_time:.2f} s")
    print(f"Successful: {len(latencies)}/{NUM_REQUESTS}")
    print(f"Errors: {errors}")
    
    if latencies:
        print()
        print("Latency Statistics (seconds):")
        print(f"  Min:     {min(latencies):.4f} s")
        print(f"  Max:     {max(latencies):.4f} s")
        print(f"  Mean:    {statistics.mean(latencies):.4f} s")
        print(f"  Median:  {statistics.median(latencies):.4f} s")
        print(f"  Std Dev: {statistics.stdev(latencies) if len(latencies) > 1 else 0:.4f} s")
        
        p95 = sorted(latencies)[int(len(latencies) * 0.95)]
        p99 = sorted(latencies)[int(len(latencies) * 0.99)]
        print(f"  P95:     {p95:.4f} s")
        print(f"  P99:     {p99:.4f} s")
        
        print()
        print(f"Throughput: {len(latencies) / total_time:.2f} inferences/sec")
        print(f"Average Latency: {statistics.mean(latencies):.4f} s")
    else:
        print("No successful requests!")
    
    print("=" * 60)


if __name__ == "__main__":
    main()

import os
import time
import requests
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

TRITON_URL = "http://localhost:8300/v2/models/pipeline/infer"  # Update if needed
INPUT_DIR = "model_analyzer_inputs/pipeline"
INPUT_NAME = "frames"  # Update if your model expects a different input name
CONCURRENCY = 25  # Number of parallel requests
NUM_REQUESTS = 25  # Total requests to send


# Generate dummy inputs matching the model config
def generate_dummy_inputs(num_samples=1, height=480, width=640):
    # frames: [16, H, W, 3], UINT8
    frames = [np.random.randint(0, 256, (16, height, width, 3), dtype=np.uint8) for _ in range(num_samples)]
    # required_models: [N], UINT8 (example: 3 models)
    required_models = [np.array([1, 2, 3], dtype=np.uint8) for _ in range(num_samples)]
    # owl_labels: [1, N], UINT8 (optional, example: 1 label)
    owl_labels = [np.array([[42]], dtype=np.uint8) for _ in range(num_samples)]
    return list(zip(frames, required_models, owl_labels))


def make_infer_request(frames, required_models, owl_labels):
    payload = {
        "inputs": [
            {
                "name": "frames",
                "shape": list(frames.shape),
                "datatype": "UINT8",
                "data": frames.flatten().tolist()
            },
            {
                "name": "required_models",
                "shape": list(required_models.shape),
                "datatype": "UINT8",
                "data": required_models.flatten().tolist()
            },
            {
                "name": "owl_labels",
                "shape": list(owl_labels.shape),
                "datatype": "UINT8",
                "data": owl_labels.flatten().tolist()
            }
        ],
        # List all expected outputs or use [] to get all
        "outputs": []
    }
    start = time.time()
    response = requests.post(TRITON_URL, json=payload)
    latency = time.time() - start
    return latency, response.status_code, response.text


def worker(inputs, results):
    frames, required_models, owl_labels = inputs
    latency, status, _ = make_infer_request(frames, required_models, owl_labels)
    results.append(latency)


def main():
    num_samples = 1  # Only need one dummy sample, reused for all requests
    inputs = generate_dummy_inputs(num_samples=num_samples)
    results = []
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = []
        for i in range(NUM_REQUESTS):
            sample = inputs[i % num_samples]
            futures.append(executor.submit(worker, sample, results))
        for f in as_completed(futures):
            pass
    total_time = time.time() - start_time
    if results:
        print(f"Sent {NUM_REQUESTS} requests with concurrency {CONCURRENCY}")
        print(f"Average latency: {np.mean(results):.4f} s")
        print(f"Median latency: {np.median(results):.4f} s")
        print(f"Max latency: {np.max(results):.4f} s")
        print(f"Min latency: {np.min(results):.4f} s")
        print(f"Total time: {total_time:.2f} s")
        print(f"Throughput: {NUM_REQUESTS / total_time:.2f} requests/sec")
    else:
        print("No successful requests.")

if __name__ == "__main__":
    main()

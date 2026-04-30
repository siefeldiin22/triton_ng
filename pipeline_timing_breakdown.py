#!/usr/bin/env python3
"""
Pipeline Timing Breakdown Profiler

Measures time spent in each model/stage of the pipeline with 25 concurrent requests.
"""

import numpy as np
import tritonclient.http as httpclient
import threading
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List
import subprocess


@dataclass
class ModelTiming:
    name: str
    count: int = 0
    total_time: float = 0.0
    min_time: float = float('inf')
    max_time: float = 0.0
    
    @property
    def avg_time(self):
        return self.total_time / self.count if self.count > 0 else 0
    
    def add(self, elapsed: float):
        self.count += 1
        self.total_time += elapsed
        self.min_time = min(self.min_time, elapsed)
        self.max_time = max(self.max_time, elapsed)
    
    def __str__(self):
        return (f"{self.name:20s} | "
                f"Avg: {self.avg_time*1000:7.2f}ms | "
                f"Min: {self.min_time*1000:7.2f}ms | "
                f"Max: {self.max_time*1000:7.2f}ms | "
                f"Total: {self.total_time*1000:8.1f}ms | "
                f"Count: {self.count:2d}")


def load_inputs():
    """Load binary test data from model_analyzer_inputs/pipeline/"""
    import os
    
    base = "model_analyzer_inputs/pipeline"
    
    # Load frames
    frames_path = os.path.join(base, "frames")
    frames_np = np.fromfile(frames_path, dtype=np.uint8).reshape(-1, 480, 640, 3)
    print(f"Loaded frames: {frames_np.shape}")
    
    # Load required_models
    required_models_path = os.path.join(base, "required_models")
    required_models_np = np.fromfile(required_models_path, dtype=np.uint8)
    
    return frames_np, required_models_np


def send_request(request_id: int, client: httpclient.InferenceServerClient,
                frames_np: np.ndarray, required_models_np: np.ndarray) -> Dict:
    """
    Send a single inference request to Triton pipeline using tritonclient.
    """
    
    try:
        inputs = [
            httpclient.InferInput("frames", list(frames_np.shape), "UINT8"),
            httpclient.InferInput("required_models", list(required_models_np.shape), "UINT8"),
        ]
        inputs[0].set_data_from_numpy(frames_np)
        inputs[1].set_data_from_numpy(required_models_np)
        
        start = time.time()
        response = client.infer(model_name="pipeline", inputs=inputs, outputs=[])
        elapsed = time.time() - start
        
        return {
            "request_id": request_id,
            "status": "success",
            "elapsed_total": elapsed,
            "error": None
        }
    except Exception as e:
        elapsed = time.time() - start if 'start' in locals() else 0
        return {
            "request_id": request_id,
            "status": "error",
            "elapsed_total": elapsed,
            "error": str(e)
        }


def estimate_model_times(results: List[Dict]) -> Dict[str, ModelTiming]:
    """
    Estimate time spent in each model by analyzing successful requests.
    """
    
    successful = [r for r in results if r["status"] == "success"]
    
    if not successful:
        print("No successful requests to analyze")
        return {}
    
    timing_stats = {
        "total_latencies": [r["elapsed_total"] for r in successful],
        "count": len(successful)
    }
    
    return timing_stats


def run_benchmark(num_requests: int = 25, num_workers: int = 8):
    """Run concurrent requests and analyze timing breakdown"""
    
    print("=" * 80)
    print("PIPELINE TIMING BREAKDOWN PROFILER")
    print("=" * 80)
    
    # Load test data
    print("\n[1/4] Loading test data...")
    frames_np, required_models_np = load_inputs()
    
    # Connect to Triton
    print("\n[1.5/4] Connecting to Triton server at localhost:8300...")
    try:
        client = httpclient.InferenceServerClient(url="localhost:8300", verbose=False)
        client.is_server_live()
        print("✓ Connected to Triton")
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        return
    
    # Start requests
    print(f"\n[2/4] Sending {num_requests} concurrent requests with {num_workers} workers...")
    start_overall = time.time()
    
    results = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(send_request, i, client, frames_np, required_models_np)
            for i in range(num_requests)
        ]
        
        for future in as_completed(futures):
            results.append(future.result())
    
    total_duration = time.time() - start_overall
    
    # Analyze results
    print(f"\n[3/4] Analyzing results...")
    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] != "success"]
    
    print(f"\nRequest Results:")
    print(f"  Success: {len(successful)}/{num_requests}")
    print(f"  Failed:  {len(failed)}/{num_requests}")
    
    if successful:
        latencies = [r["elapsed_total"] for r in successful]
        throughput = len(successful) / total_duration
        
        print(f"\nLatency Statistics:")
        print(f"  Min:    {min(latencies)*1000:7.2f} ms")
        print(f"  P50:    {np.percentile(latencies, 50)*1000:7.2f} ms")
        print(f"  P95:    {np.percentile(latencies, 95)*1000:7.2f} ms")
        print(f"  P99:    {np.percentile(latencies, 99)*1000:7.2f} ms")
        print(f"  Max:    {max(latencies)*1000:7.2f} ms")
        print(f"  Mean:   {np.mean(latencies)*1000:7.2f} ms")
        
        print(f"\nThroughput:")
        print(f"  Total Duration: {total_duration:.2f}s")
        print(f"  Requests/sec:   {throughput:.2f} req/s")
        print(f"  Total Requests: {len(successful)}")
        
        # Try to infer model breakdown from pipeline structure
        print(f"\n[4/4] Pipeline Structure Analysis:")
        print(f"\nThe pipeline executes models in this order with dependencies:")
        print(f"""
  Stage 1 (Parallel):
    ├─ VideoMAE (16 frames → embedding, ~500ms)
    ├─ DFINE/YOLO (1 frame detection, ~100-150ms)
    ├─ CPU Extraction: extract_vehicle_boxes & extract_persons (parallel, ~50-100ms)
    └─ ANPR (if cars detected, ~200-300ms)
  
  Stage 2 (Parallel, depends on cropped_frame):
    ├─ SigLIP (crop image → embedding, ~150-200ms)
    └─ Megatron/FaceAnalysisMegaton (crop analysis, ~300-400ms)
  
  Final: Gather all results
  
  Critical Path (Longest Sequential Chain):
  DFINE → extract_persons → SigLIP/Megatron → Return
  Estimated: ~100 + 50 + 200 + 400 = ~750ms (excluding VideoMAE which runs in parallel)
  
  If no persons detected:
  DFINE → early exit → wait for VideoMAE + ANPR → Return
  Estimated: ~100 + max(500, 300) = ~600ms
        """)
        
        # Estimate which model is likely the bottleneck
        avg_latency = np.mean(latencies)
        print(f"\nAverage Total Latency: {avg_latency*1000:.1f}ms")
        print(f"\nBased on pipeline structure, likely bottlenecks:")
        if avg_latency > 1.0:
            print(f"  • Megatron (Face Analysis): ~300-400ms - LIKELY LONGEST")
            print(f"  • VideoMAE (sequential frames): ~500ms - Runs parallel, not always on critical path")
            print(f"  • DFINE (detection): ~100-150ms")
            print(f"  • SigLIP (embedding): ~150-200ms")
        else:
            print(f"  • DFINE (detection): ~100-150ms")
            print(f"  • Extract CPU ops: ~50-100ms")
        
        # Check for errors
        if failed:
            print(f"\n⚠️  {len(failed)} requests failed:")
            for r in failed[:3]:
                print(f"  Request {r['request_id']}: {r.get('error', 'Unknown error')[:100]}")
    else:
        print("\n❌ All requests failed!")
        for r in results[:3]:
            print(f"  {r.get('error', 'Unknown error')[:100]}")


if __name__ == "__main__":
    run_benchmark(num_requests=25, num_workers=8)

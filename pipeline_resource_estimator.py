"""
Pipeline Resource Estimator
============================
Estimates resources required to sustain 25 concurrent requests to the
Triton pipeline model.

Measures:
  - Latency: min / P50 / P95 / P99 / max per request
  - Throughput: requests/sec
  - GPU memory: baseline → peak → delta (via nvidia-smi)
  - GPU utilisation: avg / peak during the load test

Usage:
    python3 pipeline_resource_estimator.py [--concurrency N] [--total N]
                                           [--url HOST:PORT]
                                           [--required-models "m1,m2,..."]
                                           [--warm-up N]
"""

import argparse
import os
import subprocess
import threading
import time
import numpy as np
import tritonclient.http as httpclient
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_URL             = "localhost:8300"
INPUT_DIR               = os.path.join(os.path.dirname(__file__), "model_analyzer_inputs", "pipeline")
FRAMES_FILE             = os.path.join(INPUT_DIR, "frames")
REQUIRED_MODELS_FILE    = os.path.join(INPUT_DIR, "required_models")
OWL_LABELS_FILE         = os.path.join(INPUT_DIR, "owl_labels")

FRAMES_SHAPE            = (16, 480, 640, 3)   # must match file size


# ---------------------------------------------------------------------------
# Load inputs
# ---------------------------------------------------------------------------
def load_inputs(required_models_override: str = None):
    """Load the real binary inputs from model_analyzer_inputs/pipeline/."""

    # --- frames ---
    frames_bytes = open(FRAMES_FILE, "rb").read()
    expected = int(np.prod(FRAMES_SHAPE))
    if len(frames_bytes) != expected:
        raise ValueError(
            f"frames file size {len(frames_bytes)} != expected {expected} "
            f"for shape {FRAMES_SHAPE}"
        )
    frames = np.frombuffer(frames_bytes, dtype=np.uint8).reshape(FRAMES_SHAPE)

    # --- required_models ---
    if required_models_override:
        rm_str = required_models_override
    else:
        rm_str = open(REQUIRED_MODELS_FILE, "rb").read().decode("utf-8").strip()

    # The pipeline decodes the tensor bytes as a UTF-8 CSV, so we send the
    # raw string bytes as a 1-D UINT8 array (shape = [len(bytes)]).
    required_models = np.frombuffer(rm_str.encode("utf-8"), dtype=np.uint8)

    # --- owl_labels ---
    owl_str = open(OWL_LABELS_FILE, "rb").read().decode("utf-8").strip()
    owl_labels = np.frombuffer(owl_str.encode("utf-8"), dtype=np.uint8).reshape(1, -1)

    return frames, required_models, owl_labels


# ---------------------------------------------------------------------------
# GPU monitoring (nvidia-smi polling)
# ---------------------------------------------------------------------------
class GpuMonitor:
    """Polls nvidia-smi every 250 ms in a background thread."""

    def __init__(self, gpu_id: int = 0, interval: float = 0.25):
        self.gpu_id   = gpu_id
        self.interval = interval
        self._stop    = threading.Event()
        self._thread  = None
        self.mem_used_mib: list[float] = []
        self.util_pct:     list[float] = []

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def _poll(self):
        cmd = [
            "nvidia-smi",
            f"--id={self.gpu_id}",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
            f"--loop-ms={int(self.interval * 1000)}",
        ]
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
            for line in proc.stdout:
                if self._stop.is_set():
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    mem, util = line.split(",")
                    self.mem_used_mib.append(float(mem.strip()))
                    self.util_pct.append(float(util.strip()))
                except ValueError:
                    pass
            proc.terminate()
        except FileNotFoundError:
            print("[GpuMonitor] nvidia-smi not found — GPU metrics unavailable.")


# ---------------------------------------------------------------------------
# Single inference
# ---------------------------------------------------------------------------
def run_inference(client, frames, required_models, owl_labels, model_name="pipeline"):
    """Send one request and return elapsed seconds."""
    inputs = [
        httpclient.InferInput("frames",          list(frames.shape),          "UINT8"),
        httpclient.InferInput("required_models",  list(required_models.shape), "UINT8"),
        httpclient.InferInput("owl_labels",       list(owl_labels.shape),      "UINT8"),
    ]
    inputs[0].set_data_from_numpy(frames,          binary_data=True)
    inputs[1].set_data_from_numpy(required_models, binary_data=True)
    inputs[2].set_data_from_numpy(owl_labels,      binary_data=True)

    t0 = time.perf_counter()
    client.infer(model_name, inputs, outputs=[])
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Pipeline resource estimator")
    parser.add_argument("--url",             default=DEFAULT_URL,
                        help="Triton HTTP endpoint (host:port)")
    parser.add_argument("--concurrency",     type=int, default=25,
                        help="Number of parallel in-flight requests")
    parser.add_argument("--total",           type=int, default=75,
                        help="Total requests to send (>= concurrency)")
    parser.add_argument("--warm-up",         type=int, default=3,
                        help="Warm-up requests before measurement")
    parser.add_argument("--required-models", default=None,
                        help="Comma-separated model list override "
                             "(default: read from model_analyzer_inputs)")
    parser.add_argument("--gpu-id",          type=int, default=0,
                        help="GPU device index for nvidia-smi monitoring")
    args = parser.parse_args()

    print("=" * 60)
    print("  Pipeline Resource Estimator")
    print("=" * 60)
    print(f"  Triton URL   : {args.url}")
    print(f"  Concurrency  : {args.concurrency}")
    print(f"  Total reqs   : {args.total}")
    print(f"  Warm-up reqs : {args.warm_up}")
    print()

    # Load inputs once
    frames, required_models, owl_labels = load_inputs(args.required_models)
    print(f"  frames shape        : {frames.shape}  ({frames.nbytes/1024/1024:.1f} MiB)")
    print(f"  required_models     : {open(REQUIRED_MODELS_FILE).read().strip()}")
    print(f"  owl_labels          : {open(OWL_LABELS_FILE).read().strip()}")
    print()

    # Shared client pool — one connection per worker thread
    def make_client():
        return httpclient.InferenceServerClient(args.url, verbose=False)

    # ----------------------------------------------------------------
    # Warm-up
    # ----------------------------------------------------------------
    print(f"  Running {args.warm_up} warm-up request(s)...")
    warmup_client = make_client()
    for _ in range(args.warm_up):
        try:
            run_inference(warmup_client, frames, required_models, owl_labels)
        except Exception as e:
            print(f"  [WARN] warm-up error: {e}")
    del warmup_client
    print("  Warm-up done.\n")

    # ----------------------------------------------------------------
    # Baseline GPU memory snapshot
    # ----------------------------------------------------------------
    def nvidia_smi_mem():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", f"--id={args.gpu_id}",
                 "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                text=True
            ).strip()
            used, total = out.split(",")
            return float(used.strip()), float(total.strip())
        except Exception:
            return None, None

    baseline_mem, total_mem = nvidia_smi_mem()
    if baseline_mem is not None:
        print(f"  GPU baseline memory : {baseline_mem:.0f} MiB / {total_mem:.0f} MiB")

    # ----------------------------------------------------------------
    # Start GPU monitor
    # ----------------------------------------------------------------
    gpu_monitor = GpuMonitor(gpu_id=args.gpu_id)
    gpu_monitor.start()

    # ----------------------------------------------------------------
    # Load test — truly concurrent via ThreadPoolExecutor
    # ----------------------------------------------------------------
    latencies:  list[float] = []
    errors:     int         = 0
    thread_local = threading.local()

    def get_client():
        if not hasattr(thread_local, "client"):
            thread_local.client = make_client()
        return thread_local.client

    def task(_):
        try:
            lat = run_inference(
                get_client(), frames, required_models, owl_labels
            )
            return lat
        except Exception as exc:
            return exc

    print(f"  Sending {args.total} requests at concurrency={args.concurrency}...")
    wall_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = list(pool.map(task, range(args.total)))

    wall_end = time.perf_counter()

    for r in futures:
        if isinstance(r, Exception):
            errors += 1
        else:
            latencies.append(r)

    gpu_monitor.stop()

    # ----------------------------------------------------------------
    # Peak GPU memory (post-load)
    # ----------------------------------------------------------------
    peak_mem, _ = nvidia_smi_mem()

    # ----------------------------------------------------------------
    # Results
    # ----------------------------------------------------------------
    wall_time   = wall_end - wall_start
    successful  = len(latencies)
    total_sent  = args.total

    print()
    print("=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  Requests sent      : {total_sent}")
    print(f"  Successful         : {successful}")
    print(f"  Errors             : {errors}")
    print()

    if latencies:
        lats = np.array(latencies)
        print(f"  --- Latency (per request) ---")
        print(f"  Min     : {lats.min():.3f} s")
        print(f"  P50     : {np.percentile(lats, 50):.3f} s")
        print(f"  P95     : {np.percentile(lats, 95):.3f} s")
        print(f"  P99     : {np.percentile(lats, 99):.3f} s")
        print(f"  Max     : {lats.max():.3f} s")
        print(f"  Mean    : {lats.mean():.3f} s")
        print()
        print(f"  --- Throughput ---")
        print(f"  Wall time          : {wall_time:.2f} s")
        print(f"  Throughput         : {successful / wall_time:.2f} req/s")
        print(f"  Concurrency cap    : {args.concurrency} simultaneous requests")
        print()

    if baseline_mem is not None:
        print(f"  --- GPU Memory (GPU {args.gpu_id}) ---")
        print(f"  Total VRAM         : {total_mem:.0f} MiB")
        print(f"  Baseline           : {baseline_mem:.0f} MiB")
        if peak_mem is not None:
            delta = peak_mem - baseline_mem
            print(f"  Peak during test   : {peak_mem:.0f} MiB  (Δ +{delta:.0f} MiB under load)")
        if gpu_monitor.mem_used_mib:
            poll_peak = max(gpu_monitor.mem_used_mib)
            poll_avg  = np.mean(gpu_monitor.mem_used_mib)
            print(f"  Peak (polled)      : {poll_peak:.0f} MiB")
            print(f"  Avg  (polled)      : {poll_avg:.0f} MiB")
        print()

    if gpu_monitor.util_pct:
        print(f"  --- GPU Utilisation (GPU {args.gpu_id}) ---")
        utils = np.array(gpu_monitor.util_pct)
        print(f"  Avg utilisation    : {utils.mean():.1f}%")
        print(f"  Peak utilisation   : {utils.max():.1f}%")
        print()

    # ----------------------------------------------------------------
    # Resource recommendation
    # ----------------------------------------------------------------
    print("=" * 60)
    print("  RESOURCE ESTIMATE FOR 25 CONCURRENT REQUESTS")
    print("=" * 60)
    if latencies:
        p95_lat = np.percentile(latencies, 95)
        throughput = successful / wall_time
        # Little's Law: N = λ × W  →  required concurrency = throughput × P95_latency
        littles_concurrency = throughput * p95_lat
        print(f"  Little's Law estimate (λ={throughput:.2f} req/s × W={p95_lat:.2f}s) :")
        print(f"    In-flight requests needed ≈ {littles_concurrency:.1f}")
        print()
    if baseline_mem is not None and gpu_monitor.mem_used_mib:
        poll_peak = max(gpu_monitor.mem_used_mib)
        headroom  = total_mem - poll_peak
        print(f"  VRAM required      : ~{poll_peak:.0f} MiB")
        print(f"  VRAM headroom left : ~{headroom:.0f} MiB  ({headroom/total_mem*100:.1f}%)")
    print()
    print("  Done.")


if __name__ == "__main__":
    main()

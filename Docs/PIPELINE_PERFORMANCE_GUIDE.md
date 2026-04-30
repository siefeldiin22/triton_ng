# Triton Inference Pipeline — Architecture, Performance & Hardware Guide

## Table of Contents
1. [Pipeline Architecture & Execution Flow](#1-pipeline-architecture--execution-flow)
2. [Parallelism Model](#2-parallelism-model)
3. [Resource Requirements for 25 Concurrent Requests](#3-resource-requirements-for-25-concurrent-requests)
4. [Benchmark Results](#4-benchmark-results)
5. [GPU Comparison: L40S 48GB vs A100 80GB](#5-gpu-comparison-l40s-48gb-vs-a100-80gb)
6. [Quantization: TensorRT FP16 → INT8 / FP8](#6-quantization-tensorrt-fp16--int8--fp8)
7. [Scaling Matrix: CPU × GPU → Requests/Second](#7-scaling-matrix-cpu-instances--gpu-size--requestssecond)

---

## 1. Pipeline Architecture & Execution Flow

### Input
Each request carries:
- **`frames`**: `[16, 480, 640, 3]` UINT8 — 16 video frames at 480×640 RGB
- **`required_models`**: comma-separated list of models to run
- **`owl_labels`**: optional object class labels for detection filtering

**Payload size per request:** ~14.1 MiB

---

### Model Inventory

| Model | Type | Role | Backend |
|-------|------|------|---------|
| `dfine` | Ensemble | Object detection (persons, vehicles) | TensorRT |
| `yolofd` | Ensemble | Fire / smoke / drone detection | TensorRT |
| `videomae` | Ensemble | Temporal video classification (16-frame) | TensorRT |
| `siglip` | Ensemble | Vision embedding for person crop | TensorRT |
| `face_analysis_inspireface` | TensorRT | Face detection + attributes | TensorRT |
| `anpr_pipeline` | Ensemble | License plate detection + OCR | TensorRT + Python |

Each ensemble model is composed of three Triton steps:
```
step=1_preprocess  (Python BEP, CPU)
step=2_*           (TensorRT, GPU)
step=3_postprocess (Python BEP, CPU)
```

---

### Execution Graph (Per Request)

```
REQUEST ARRIVES
│
├──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
▼                                                                              ▼
[VideoMAE]                                                             [DFINE / YOLO-FD]
 16 frames → temporal embedding                                          last frame → detections
 ~400-500ms (GPU)                                                        ~100-150ms (GPU)
 Runs fully in background ─────────────────────────────────┐            │
                                                           │            ▼
                                                           │   [CPU: extract_vehicle_boxes] ──► fire ANPR ──┐
                                                           │   [CPU: extract_persons]         parallel      │
                                                           │          │ ~50-100ms CPU                       │
                                                           │          ▼                                     │
                                                           │   (persons found?)                             │
                                                           │          │ YES                                 │
                                                           │          ▼                                     │
                                                           │   ┌─────────────────┐                          │
                                                           │   │     SigLIP      │  ~150-200ms (GPU)        │
                                                           │   └─────────────────┘                          │
                                                           │   ┌─────────────────────────────┐              │
                                                           │   │  Face Analysis (Megatron)   │  ~300-400ms  │
                                                           │   └─────────────────────────────┘              │
                                                           │                                                │
                                                           └────────────────────────────────────────────────┘
                                                                   FINAL GATHER (asyncio.gather)
                                                                         │
                                                                         ▼
                                                                    RESPONSE
```

### Critical Path (Longest Sequential Chain)

```
DFINE detection     (~100ms)
  └─► CPU extract    (~80ms)
        └─► Megatron (~350ms)
              └─► Return
                  ─────────────────────
                  Total: ~540ms base latency per request

With GPU queuing overhead at 25 concurrent:
  P50 Latency: ~960ms
  P99 Latency: ~795–1,213ms (depends on CPU instance count)
```

### Early Exit Path (No Persons Detected)
```
DFINE (100ms) → extract (50ms) → wait for VideoMAE + ANPR → Return
Total: ~500ms  (VideoMAE runs in parallel, not on critical path)
```

---

## 2. Parallelism Model

### Architecture: Async + Threaded

The pipeline uses a **two-layer concurrency model**:

```
Layer 1: Pipeline Instances (Triton instance_group)
  count: 2 CPU instances × 16 ThreadPool workers = 32 parallel CPU slots

Layer 2: AsyncIO Event Loop (per instance)
  ┌──────────────────────────────────────────────┐
  │  asyncio.Queue (persistent drain loop)       │
  │       │                                      │
  │       ▼                                      │
  │  _drain() ── asyncio.create_task() ──►       │
  │       process_request() × N concurrent       │
  │                                              │
  │  Multiple requests overlap freely:           │
  │  Req N awaiting GPU → Req N+1 starts CPU     │
  └──────────────────────────────────────────────┘

Layer 3: ThreadPoolExecutor (per instance, 16 workers)
  ┌──────────────────────────────────────────┐
  │  extract_vehicle_boxes() ──┐             │
  │  extract_persons()     ────┴──► parallel │
  │  (GIL released by numpy C-level ops)     │
  └──────────────────────────────────────────┘

Layer 4: Triton Dynamic Batching (per GPU model)
  ┌────────────────────────────────────────────┐
  │  preferred_batch_size: [4, 8, 16]          │
  │  max_queue_delay: 50,000 µs (50ms)         │
  │  Aggregates requests from multiple         │
  │  pipeline instances into single GPU batch  │
  └────────────────────────────────────────────┘
```

### What Runs in Parallel per Request

| Operation | Runs Concurrently With |
|-----------|------------------------|
| VideoMAE inference | DFINE, YOLO-FD, CPU extraction, ANPR, SigLIP, Megatron |
| DFINE inference | VideoMAE, YOLO-FD |
| YOLO-FD inference | DFINE, VideoMAE |
| `extract_vehicle_boxes` | `extract_persons` (separate threads) |
| SigLIP inference | ANPR, VideoMAE |
| Face Analysis (Megatron) | ANPR, VideoMAE, SigLIP |
| ANPR inference | SigLIP, Face Analysis, VideoMAE |

---

## 3. Resource Requirements for 25 Concurrent Requests

### VRAM Breakdown (Estimated)

| Component | VRAM |
|-----------|------|
| VideoMAE TRT engine | ~4,500 MiB |
| DFINE TRT engine | ~2,500 MiB |
| YOLO-FD TRT engine | ~1,500 MiB |
| SigLIP Vision TRT engine | ~2,500 MiB |
| Face Analysis TRT engine | ~4,500 MiB |
| ANPR (pp_det + iwpod + TrOCR) | ~2,500 MiB |
| SigLIP text + vision helpers | ~1,500 MiB |
| Python BEP stubs (×8 instances) | ~3,600 MiB |
| CUDA pools + kernel workspace | ~4,000 MiB |
| Runtime I/O buffers (25 requests) | ~6,400 MiB |
| **Total** | **~37,500 MiB** |

**Hard constraint:** Only ~2,500 MiB free at rest on A100 40GB — insufficient to scale CPU instances beyond 2 without VRAM overflow.

---

## 4. Benchmark Results

### Test Configuration
- **Input:** 16×640×640×3 UINT8 (real binary data from `model_analyzer_inputs/pipeline/`)
- **Concurrency:** 25 simultaneous requests
- **Total Requests:** 75 (3 warm-up)
- **GPU:** NVIDIA A100 40GB SXM4

### Results: 2 CPU Instances (Stable)

| Metric | Value |
|--------|-------|
| **Throughput** | **33.4 req/s** |
| P50 Latency | 960ms |
| P95 Latency | 1,566ms |
| P99 Latency | 795ms |
| Min Latency | 195ms |
| GPU Utilization (avg/peak) | 64% / 72% |
| VRAM under load | 38,408 MiB (93.8%) |
| VRAM headroom | 2,552 MiB (6.2%) |
| Latency budget (600ms) | ❌ Fails |

### Results: 8 CPU Instances (VRAM Overflow)

| Metric | Value |
|--------|-------|
| **Throughput** | **48.1 req/s** |
| P99 Latency | 1,213ms |
| GPU Utilization | 72% avg |
| VRAM under load | **41,643 MiB (101.7%)** ← Overflow |
| Latency budget (600ms) | ❌ Fails |

### Wall-Clock Time for All 25 Concurrent Requests

```
2 CPU instances (stable):   ~0.75 seconds
8 CPU instances (overflow): ~0.52 seconds
Target (50 req/s):          ~0.50 seconds
```

---

## 5. GPU Comparison: L40S 48GB vs A100 80GB

### Hardware Specifications

| Spec | A100 40GB | L40S 48GB | A100 80GB |
|------|----------------------|-----------|-----------|
| **VRAM** | 40 GB HBM2e | **48 GB GDDR6** | **80 GB HBM2e** |
| **Memory Bandwidth** | 1,935 GB/s | 864 GB/s | 2,000 GB/s |
| **FP16 Compute** | 312 TFLOPS | **733 TFLOPS** | 312 TFLOPS |
| **INT8 Compute** | 624 TOPS | **1,457 TOPS** | 624 TOPS |
| **FP8 Compute** | ❌ | **1,457 TFLOPS** | ❌ |
| **Transformer Engine** | ❌ | ✅ | ❌ |
| **Architecture** | Ampere | Ada Lovelace | Ampere |
| **TDP** | 400W | 350W | 400W |
| **Est. Price** | **~$10,000–14,000** | **~$10,000–14,000** | **~$12,000–16,000** |

### VRAM Fit at 50 req/s (8 CPU Instances)

```
Required VRAM: 41,643 MiB

A100 40GB:  40,960 MiB  ❌  -683 MiB  (overflow)
L40S 48GB:  49,152 MiB  ✅  +7,509 MiB  (15% headroom)
A100 80GB:  81,920 MiB  ✅  +40,277 MiB (49% headroom)
```

### Projected Throughput

| GPU | CPU Instances | Throughput | VRAM Status |
|-----|--------------|------------|-------------|
| A100 40GB | 2 | 33.4 req/s | ✅ Stable |
| A100 40GB | 8 | 48.1 req/s | ❌ Overflow |
| **L40S 48GB** | **8** | **~55–65 req/s** | **✅ Stable** |
| **A100 80GB** | **8** | **~80–100 req/s** | **✅ Comfortable** |
| A100 80GB | 16 | ~120+ req/s | ✅ Room to grow |

### Projected P99 Latency (25 Concurrent Requests)

| GPU | P99 Latency | Within 600ms Budget? |
|-----|-------------|----------------------|
| A100 40GB     | **~795–1,213ms** | ❌ |
| **L40S 48GB** | **~450–550ms** | **✅** |
| **A100 80GB** | **~300–400ms** | **✅** |

### Memory Bandwidth Trade-off (Transformer Models)

VideoMAE, SigLIP, and Face Analysis are **transformer-based** and **memory-bandwidth bound** at inference — model weights must stream from VRAM to tensor cores each forward pass.

```
A100 40GB:  1,935 GB/s  ← Baseline
A100 80GB:  2,000 GB/s  ← Near identical (+3%)
L40S 48GB:    864 GB/s  ← 2.3× lower bandwidth

Impact on L40S without quantization:
  Per-request latency may be ~15–25% higher for transformers
  despite 2.3× higher TFLOPS (bandwidth starves tensor cores)

Impact on L40S WITH FP8 quantization:
  Model weights halved in size → bandwidth demand halved
  → L40S bandwidth fully sufficient → TFLOPS advantage unlocked
```

### Head-to-Head Verdict

| Criterion | L40S 48GB | A100 80GB |
|-----------|:---------:|:---------:|
| Handles 50 req/s (no changes) | ✅ | ✅ |
| Handles 100 req/s (no changes) | ⚠️ | ✅ |
| Transformer bandwidth | ❌ | ✅ |
| FP8 native support | ✅ | ❌ |
| Throughput with FP8 quantization | **~110+ req/s** | N/A |
| Price | **~$12K** | ~$14K |
| Long-term scaling ceiling | Higher (FP8) | Lower (no FP8) |

> **Choose L40S 48GB** if you plan to apply INT8/FP8 quantization — better long-term ROI.

---

## 6. Quantization: TensorRT FP16 → INT8 / FP8

### What Quantization Does

```
FP32  (32-bit): Full precision, largest VRAM, slowest  — not used
FP16  (16-bit): Current format, TRT default
INT8  (8-bit):  4× smaller than FP32, ~2× faster than FP16  ← A100 compatible
FP8   (8-bit):  4× smaller than FP32, ~3× faster than FP16  ← L40S only (Ada)
```

### VRAM Savings Per Model

| Model | Current FP16 | After INT8 / FP8 | Saved |
|-------|-------------|------------------|-------|
| VideoMAE | ~4,500 MiB | ~2,250 MiB | **-2,250 MiB** |
| Face Analysis | ~4,500 MiB | ~2,250 MiB | **-2,250 MiB** |
| SigLIP Vision | ~2,500 MiB | ~1,250 MiB | **-1,250 MiB** |
| DFINE | ~2,500 MiB | ~1,250 MiB | **-1,250 MiB** |
| YOLO-FD | ~1,500 MiB | ~750 MiB | **-750 MiB** |
| **Total saved** | | | **~7,750 MiB** |

**Effect on A100 40GB with INT8:**
```
VRAM at 50 req/s (before): 41,643 MiB  ← overflow
VRAM at 50 req/s (after):  ~33,893 MiB ← 82.7% full, 7 GB headroom
→ 8 CPU instances run stably
→ Projected throughput: 55–60 req/s
→ Projected P99: < 500ms ✅
```

### Inference Speedup

| Model Type | FP16 → INT8 Speedup | FP16 → FP8 Speedup (L40S) |
|-----------|:-------------------:|:-------------------------:|
| DFINE / YOLO detection | **1.5–2.0×** | **2.5–3.0×** |
| SigLIP / VideoMAE (ViT) | **1.3–1.8×** | **2.0–2.5×** |
| Face Analysis | **1.5–2.0×** | **2.0–3.0×** |

**End-to-end pipeline improvement with INT8:**

```
Before (FP16):
  DFINE: 100ms + extract: 80ms + Megatron: 350ms = 530ms base
  P99 at 25 concurrent: 795ms  ← exceeds 600ms budget

After (INT8):
  DFINE: ~60ms  + extract: 80ms + Megatron: ~200ms = 340ms base
  P99 at 25 concurrent: ~450ms ← within 600ms budget ✅
  Throughput: ~55 req/s  (from 33 req/s)
```

### Accuracy Impact

| Model | INT8 Accuracy Loss | FP8 Accuracy Loss | Notes |
|-------|:-----------------:|:-----------------:|-------|
| DFINE | < 1% mAP | < 1% mAP | Detection robust to quant |
| YOLO-FD | < 1% mAP | < 1% mAP | Well-studied architecture |
| SigLIP | < 0.5% cosine | < 0.3% cosine | Embedding distances preserved |
| VideoMAE | **< 2% top-1** | < 1% top-1 | Most sensitive — validate carefully |
| Face Analysis | < 1–2% AP | < 1% AP | Quality scores may shift slightly |


### Recommended Quantization Order

```
Step 1: Face Analysis (Megatron) → biggest latency gain (-2.2 GB VRAM)
Step 2: VideoMAE                 → biggest VRAM saving  (-2.2 GB VRAM)
Step 3: Re-test with 8 CPU instances (~7 GB freed total)
Step 4: SigLIP Vision            → additional improvement (-1.2 GB)
Step 5: Re-profile with model-analyzer, validate P99 < 600ms
```

---

## 7. Scaling Matrix: CPU Instances × GPU Size → Requests/Second

The pipeline has two stages that must stay in sync. Throughput is always determined by the **slower stage**:

```
CPU Stage                    GPU Stage
─────────────────────        ──────────────────────
Preprocess frame        →    Run model inference
extract_persons         →    DFINE / SigLIP / Megatron
Postprocess results     ←    Return tensors

Throughput = min(CPU feed rate, GPU handle rate)
```

### The Three Regimes

| Regime | CPU | GPU | Result | Symptom |
|--------|-----|-----|--------|---------|
| **CPU-Starved** | Bottleneck | Idle | Low throughput | GPU util < 50% |
| **GPU-Starved** | Idle | Bottleneck | Low throughput | GPU util > 90%, VRAM full |
| **Balanced** ✅ | ~70-80% | ~80-90% | Maximum throughput | Target state |

### Scaling Table

| CPU Instances | GPU VRAM Free | GPU Compute | Throughput | Bottleneck |
|:------------:|:-------------:|:-----------:|:----------:|:----------:|
| 2 *(current)* | 2.5 GB | 64% util | **33 req/s** | CPU queue + VRAM |
| 8 | 2.5 GB | 72% util | **48 req/s** | VRAM overflow ❌ |
| 8 | 8 GB *(INT8 quant)* | 80% util | **~55 req/s** | GPU compute |
| 8 | 42 GB *(A100 80GB)* | 85% util | **~90 req/s** | GPU compute |
| 16 | 42 GB *(A100 80GB)* | 95% util | **~120 req/s** | GPU compute |
| 16 | 42 GB + FP8 *(L40S)* | 90% util | **~150 req/s** | GPU compute |

### Throughput vs CPU Instances (Visual)

```
req/s
  │
150├──────────────────────────────────────────────●  16 CPU + L40S FP8
  │
120├────────────────────────────────────────────●    16 CPU + A100 80GB
  │
 90├──────────────────────────────────────────●      8 CPU + A100 80GB
  │
 55├────────────────────────────────────────●        8 CPU + INT8 (current GPU)
  │
 48├──────────────────────────────────────●          8 CPU (VRAM overflow)
  │
 33├────────────────────────────────────●  ← NOW    2 CPU (stable)
  │
  └──────┬──────────┬──────────┬──────────┬───────►
       2 CPU      4 CPU      8 CPU     16 CPU
              (GPU VRAM is the ceiling until freed)
```

### Unlock Sequence

```
Step 1: Free VRAM (quantize models to INT8)
        → Allows 8 CPU instances without overflow
        → 33 req/s → ~55 req/s  (+67%)

Step 2: More CPU instances feed GPU faster
        → GPU compute becomes the new ceiling
        → GPU util rises from 64% → 80-85%

Step 3: Larger GPU (A100 80GB) or faster GPU (L40S FP8)
        → CPU and GPU balanced at 90-150 req/s
        → P99 latency drops below 300ms
```

### Key Rule
```
More CPU cores  → only helps if GPU has VRAM headroom
More GPU VRAM   → only helps if CPU can feed fast enough
More GPU TFLOPS → only helps once CPU and VRAM are not the limit

All three must scale together to reach each next level.
```

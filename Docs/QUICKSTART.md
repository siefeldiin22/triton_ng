# Quick Start Guide — Triton Pipeline Builder

## 5-Minute Setup

### 1. Launch the GUI

```bash
python pipeline_builder.py
```

A window will open with:
- **Left side:** Available models list and stage management
- **Right side:** Concurrency input and resource results

### 2. Build Your Pipeline

1. **Select Models** — Click models in the "Available Models" list (hold Ctrl for multiple)
2. **Create Stage** — Click "+ Add Stage" (selected models form a parallel stage)
3. **Repeat** — Select more models and add another stage (runs after first)
4. **Set Concurrency** — Enter predicted concurrent requests (e.g., 10, 50, 100)
5. **Calculate** — Click "Calculate Resources"

### 3. Read Results

```
Resource Requirements:
  GPU Memory: 2549.71 MB (2.49 GB)
  RAM: 10697.94 MB (10.45 GB)
```

This means: Your GPU needs 2.49 GB VRAM, and your system needs 10.45 GB RAM for 8 concurrent requests.

---

## Common Pipelines (Copy-Paste Friendly)

### Detection + Embedding (Recommended Start)

```
Stage 1: owl
Stage 2: siglip_text, siglip_vision
Concurrency: 8
→ GPU: 2.49 GB | RAM: 10.45 GB
```

**Use case:** Detect objects, then generate embeddings

### Multiple Detectors

```
Stage 1: owl, dfine
Stage 2: siglip_text, siglip_vision
Concurrency: 16
→ GPU: 2.67 GB | RAM: 22.16 GB
```

**Use case:** Compare multiple detection models in parallel

### Full Analysis Pipeline

```
Stage 1: owl, dfine
Stage 2: siglip_text, siglip_vision, videomae
Concurrency: 16
→ GPU: 2.67 GB | RAM: 22.16 GB
```

**Use case:** Detection + embeddings + violence classification

### Text + Vision Only

```
Stage 1: siglip_text, siglip_vision
Concurrency: 32
→ GPU: 2.55 GB | RAM: 27-30 GB
```

**Use case:** Only embedding generation, no detection

---

## CLI Mode (No GUI)

### List all models:
```bash
python pipeline_builder_cli.py --list
```

### Run example:
```bash
python pipeline_builder_cli.py --example owl_siglip
python pipeline_builder_cli.py --example dfine_siglip
python pipeline_builder_cli.py --example full_pipeline
```

### Interactive mode:
```bash
python pipeline_builder_cli.py
```

Follow prompts:
```
[Stage 1]
Enter model names (comma-separated) or 'done' to finish:
> owl, siglip_text

[Stage 2]  
Enter model names (comma-separated) or 'done' to finish:
> siglip_vision

Enter concurrency level (default: 10):
> 8
```

---

## Understanding Model Sizes

**Large Models (>1 GB):**
- `hf_siglip_text_encoder.trt` — 1.72 GB (text embedding)
- `siglip_text_v2.trt` — 2.16 GB (text embedding v2)

**Medium Models (300-800 MB):**
- `dfine-xlarge-obj365.trt` — 291 MB (object detection)
- `owlv2_dynamic_prompts_fp16.trt` — 301 MB (open-world detection)
- `hf_siglip_vision_encoder_fp16.trt` — 830 MB (vision embedding)
- `siglip_vision_v2.trt` — 615 MB (vision embedding v2)

**Small Models (<200 MB):**
- `videomaev2_distill_amp.trt` — 187 MB (violence classification)

---

## Resource Estimation Rules

### GPU Memory
```
GPU Memory = sum of all model engine sizes in pipeline

Why?
- Each model's engine is loaded into GPU VRAM
- Running in parallel = all in memory simultaneously
```

### RAM Memory
```
RAM = Base (512 MB) 
    + Per-model overhead (256 MB × models)
    + Concurrency overhead (128 MB × requests)
    + Tensor buffers (20% of GPU memory × requests)

Higher concurrency = more RAM for request queuing & intermediate tensors
```

---

## GPU Hardware Requirements

### Minimum
- 4 GB VRAM (single small model)
- 8 GB system RAM

### Recommended
- 8 GB VRAM (most common pipelines)
- 16 GB system RAM (concurrency >10)

### High-Performance
- 16+ GB VRAM (multiple heavy models)
- 32+ GB system RAM (concurrency >20)

---

## Concurrency Explained

**Concurrency** = Expected number of requests being processed simultaneously

Examples:
- `concurrency=1` — Sequential processing (slow, low resource use)
- `concurrency=8` — 8 images simultaneously (typical)
- `concurrency=32` — Batch server (high throughput, high resource use)

**Impact:**
- Higher concurrency → Higher RAM, more GPU memory for buffers
- Lower concurrency → Lower resource use, slower throughput

---

## Troubleshooting

**Q: GPU Memory shows 0.00 MB**
A: Engine files might not be in `model_repository/MODEL/1/`. Check with:
```bash
Get-ChildItem model_repository -Filter "*.trt" -Recurse
```

**Q: Can't find model_repository**
A: Specify path:
```bash
python pipeline_builder_cli.py --repo C:\path\to\model_repository
```

**Q: Model name not found in list**
A: Ensemble models may not list all sub-components. Use model names from "Available Models" output only.

**Q: RAM seems too high**
A: Intentionally conservative. Includes:
  - Triton server base: 512 MB
  - Model loading overhead: 256 MB/model
  - Request queuing: 128 MB/concurrent request
  - Intermediate tensors: 20% of GPU × concurrency

---

## Next Steps

1. **Test with your GPU** — Note actual memory usage vs. calculated
2. **Profile your pipeline** — Add metrics for accuracy
3. **Optimize staging** — Move models between stages based on GPU utilization
4. **Scale concurrency** — Find optimal balance for your hardware

---

## Files in This Package

| File | Purpose |
|------|---------|
| `pipeline_builder.py` | GUI application |
| `pipeline_builder_cli.py` | Command-line tool |
| `PIPELINE_BUILDER_README.md` | Full documentation |
| `QUICKSTART.md` | This file |

Happy pipelining! 🚀

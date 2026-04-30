# Triton Pipeline Builder with Resource Calculator

A comprehensive tkinter-based tool for building Triton inference server pipelines with automatic GPU memory and RAM requirement calculation.

## Features

✅ **Model Repository Scanning** — Automatically discover all models and their configurations from `model_repository/`

✅ **Pipeline Builder GUI** — Intuitive tkinter interface to:
  - Select models from the repository
  - Create processing stages
  - Arrange models to run in parallel within stages
  - Set concurrency level (number of simultaneous requests)

✅ **Automatic Dependency Resolution** — Recursively identifies all dependencies for ensemble models

✅ **Resource Calculation** — Computes:
  - **GPU Memory** — Sum of all model engine file sizes for the pipeline
  - **RAM** — Estimated based on model complexity, concurrency, and intermediate tensor sizes

✅ **Ensemble Model Support** — Properly handles ensemble models by fetching their sub-component configs

✅ **CLI Interface** — Command-line tool for scripting and testing

## Installation

The tools use only Python standard library + tkinter (included with Python):

```bash
# No additional dependencies required
# Python 3.8+ with tkinter support
```

## Usage

### GUI Mode (Interactive)

```bash
python pipeline_builder.py
```

This launches an interactive tkinter window where you can:

1. **Select Models** — Choose multiple models from the "Available Models" listbox
2. **Add Stage** — Click "+ Add Stage" to create a new processing stage with selected models
3. **Manage Stages** — Remove stages using "Remove Stage" buttons
4. **Set Concurrency** — Input the number of concurrent requests expected
5. **Calculate** — Click "Calculate Resources" to compute requirements

**Output:** 
- GPU Memory required (MB and GB)
- RAM required (MB and GB)  
- Per-stage breakdown
- Model details with dependencies

### CLI Mode (Non-interactive)

#### List all available models:
```bash
python pipeline_builder_cli.py --list
```

Output:
```
AVAILABLE MODELS
═══════════════
  owl
    Platform: ensemble
    Engine Size: 0.00 MB (0.00 GB)
    Dependencies: owlv2_step=1_preprocess, owlv2_step=2_detection, owlv2_step=3_postprocess

  siglip_text
    Platform: tensorrt_plan
    Engine Size: 1719.56 MB (1.68 GB)

  ...
```

#### Run a predefined example:
```bash
python pipeline_builder_cli.py --example owl_siglip
```

Available examples:
- `owl_siglip` — OWL detector + SigLIP embeddings (Stage 1: owl | Stage 2: siglip_text, siglip_vision)
- `dfine_siglip` — D-FINE detector + SigLIP embeddings
- `full_pipeline` — All models in parallel stages

#### Interactive pipeline builder:
```bash
python pipeline_builder_cli.py
```

Follow the prompts to:
1. Enter model names for each stage (comma-separated)
2. Specify concurrency level
3. View calculated resource requirements

## Understanding the Output

### GPU Memory Calculation

```
GPU Memory = Sum of all unique model engine file sizes in the pipeline

Example:
  Stage 1: owl (includes owlv2_step=2_detection with 301.01 MB engine)
  Stage 2: siglip_text (1719.56 MB) + siglip_vision (830.15 MB)
  
  Total GPU Memory = 301.01 + 1719.56 + 830.15 = 2850.72 MB ≈ 2.79 GB
```

**Note:** Ensemble models themselves have 0 MB size; their memory comes from their component engines.

### RAM Calculation

RAM is estimated based on:

1. **Base Overhead** — 512 MB for Triton server
2. **Per-Model Overhead** — 256 MB × (number of unique models)
3. **Concurrency Overhead** — 128 MB × (concurrency level)
4. **Tensor Buffer** — 20% of total GPU memory × concurrency level

Formula:
```
RAM = 512 + (models × 256) + (concurrency × 128) + (gpu_memory × 0.2 × concurrency)
```

Example for owl_siglip with concurrency=8:
```
RAM = 512 + (3 × 256) + (8 × 128) + (2550 × 0.2 × 8)
RAM = 512 + 768 + 1024 + 4080 = 6384 MB ≈ 6.24 GB
```

## Pipeline Architecture

Pipelines consist of **stages** where:
- Models **within a stage** run in **parallel**
- Stages execute **sequentially**

Example pipeline:

```
Stage 1 (Parallel)
├── owl (OpenWorld Label detector)
└── dfine (D-FINE object detector)
           ↓
Stage 2 (Parallel)
├── siglip_text (Text embedding)
├── siglip_vision (Vision embedding)
└── videomae (Violence detection)
```

GPU memory required = max(Stage 1 models + Stage 2 models)
RAM required = Stage 1 RAM + Stage 2 RAM (cumulative)

## Examples

### Example 1: Simple Detection + Embedding Pipeline

```python
# CLI: python pipeline_builder_cli.py --example owl_siglip

Pipeline:
  Stage 1: owl
  Stage 2: siglip_text, siglip_vision
  Concurrency: 8 requests

Results:
  GPU Memory: 2549.71 MB (2.49 GB)
  RAM: 10697.94 MB (10.45 GB)
```

**Interpretation:**
- Needs 2.49 GB GPU VRAM to load all models
- Needs 10.45 GB system RAM to handle 8 concurrent requests
- Can process 8 images simultaneously through detection → embedding

### Example 2: Full Pipeline with Multiple Detectors

```python
Pipeline:
  Stage 1: owl, dfine (parallel detectors)
  Stage 2: siglip_text, siglip_vision, videomae (embeddings + classification)
  Concurrency: 16 requests

Results:
  GPU Memory: ~3.5 GB
  RAM: ~18-20 GB
```

## Model Details Reference

### Tensorrt_plan Models (Standalone Engines)

| Model | Size | Purpose |
|-------|------|---------|
| dfine-xlarge-obj365.trt | 290.92 MB | Object detection |
| owlv2_dynamic_prompts_fp16.trt | 301.01 MB | Open-world detection |
| hf_siglip_text_encoder.trt | 1719.56 MB | Text embedding |
| hf_siglip_vision_encoder_fp16.trt | 830.15 MB | Vision embedding |
| siglip_text_v2.trt | 2160.30 MB | Text embedding (v2) |
| siglip_vision_v2.trt | 615.07 MB | Vision embedding (v2) |
| videomaev2_distill_amp.trt | 187.22 MB | Violence detection |

### Ensemble Models (Pipeline Components)

| Model | Components | Purpose |
|-------|-----------|---------|
| owl | owlv2_step=1_preprocess, owlv2_step=2_detection, owlv2_step=3_postprocess | Complete OWL pipeline |
| dfine | dfine_step=1_preprocess, dfine_step=2_detection, dfine_step=3_postprocess | Complete D-FINE pipeline |
| siglip | siglip_step=1_preprocess, siglip_step=2_embeddings | Complete SigLIP pipeline |
| videomae | videomae_step=1_preprocess, videomae_step=2_classification | Complete VideoMAE pipeline |

## API Usage (Python)

```python
from pipeline_builder import ModelRepository, ResourceCalculator, Stage

# Load repository
repo = ModelRepository(Path("model_repository"))

# Create stages
stage1 = Stage(1, models=["owl"])
stage2 = Stage(2, models=["siglip_text", "siglip_vision"])

# Calculate resources
calculator = ResourceCalculator(repo)
gpu_mb, ram_mb = calculator.calculate_pipeline_resources(
    stages=[stage1, stage2],
    concurrency=8
)

print(f"GPU: {gpu_mb:.2f} MB ({gpu_mb/1024:.2f} GB)")
print(f"RAM: {ram_mb:.2f} MB ({ram_mb/1024:.2f} GB)")
```

## Troubleshooting

### Issue: "Could not find model_repository"

**Solution:** The tool searches in:
1. `./model_repository` (current directory)
2. Script's parent directory / model_repository
3. `~/deployed_inference_triton/model_repository`

Manually specify:
```bash
python pipeline_builder_cli.py --repo /path/to/model_repository
```

### Issue: GPU Memory shows 0.00 MB

**Cause:** Model engines not found in expected location

**Solution:** Check that engine files exist in `model_repository/MODEL_NAME/1/*.trt`

```powershell
Get-ChildItem -Path model_repository -Filter "*.trt" -Recurse
```

### Issue: Dependencies not resolved

**Cause:** Ensemble model's sub-components have different names in config

**Solution:** The tool attempts fuzzy matching. If that fails, manually verify in config.pbtxt:

```bash
cat model_repository/owl/config.pbtxt | Select-String "model_name"
```

## Advanced Configuration

### Custom Resource Estimation

Modify `_estimate_ram()` method in `ResourceCalculator` class:

```python
def _estimate_ram(self, model_names: Set[str], concurrency: int) -> float:
    # Your custom calculation
    return custom_ram_estimate
```

### Model Profiling

Get detailed memory breakdown:

```python
for model_name in repo.get_model_names():
    model = repo.get_model(model_name)
    print(f"{model.name}: {model.engine_size_mb:.2f} MB")
```

## Performance Tips

1. **Maximize Parallelism** — Put heavy models (siglip_text_v2 at 2.16 GB) in the same stage with lightweight ones to balance pipeline

2. **Stage Ordering** — Place detection models (owl, dfine) before embedding models for optimal throughput

3. **Concurrency Tuning** — 
   - Low concurrency (≤4): Simple pipelines, limited GPU memory
   - Medium (5-16): Balanced throughput and memory
   - High (>16): High-throughput scenarios, requires ≥16 GB GPU VRAM

4. **Memory Headroom** — Add 20-30% buffer to calculated GPU memory for safety

## Files

- `pipeline_builder.py` — Main GUI application + core logic
- `pipeline_builder_cli.py` — Command-line interface
- `README.md` — This documentation

## License

Built for the Triton inference server ecosystem.

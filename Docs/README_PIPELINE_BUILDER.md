# 🚀 Triton Pipeline Builder with Resource Calculator

**A production-ready tkinter application for building and analyzing Triton inference server pipelines with GPU memory and RAM requirement calculations.**

![Version](https://img.shields.io/badge/Version-1.0-blue)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

## What This Tool Does

Build complex inference pipelines by:
- ✅ **Selecting models** from your Triton repository
- ✅ **Creating processing stages** (models run parallel within stage)
- ✅ **Setting concurrency** (simultaneous requests)
- ✅ **Calculating resource needs** (GPU memory & RAM)
- ✅ **Handling ensemble models** (automatically resolves dependencies)

Get outputs like:
```
Pipeline: owl → siglip_text + siglip_vision
Concurrency: 8 simultaneous requests

Requirements:
  GPU Memory: 2.49 GB
  RAM: 10.45 GB
```

## 🎯 Use Cases

- **Plan deployments** — Know hardware requirements before deploying
- **Optimize pipelines** — Find best model combinations for your GPU
- **Budget costs** — Understand resource costs per concurrency level
- **Compare configurations** — Test different model arrangements
- **Scale operations** — Determine maximum throughput for given hardware

## 🚀 Quick Start (2 Minutes)

### Option 1: GUI (Easiest)
```bash
python pipeline_builder.py
```
Then click "+ Add Stage", select models, set concurrency, and calculate!

### Option 2: Command Line
```bash
# See all models
python pipeline_builder_cli.py --list

# Run example
python pipeline_builder_cli.py --example owl_siglip

# Interactive builder
python pipeline_builder_cli.py
```

### Option 3: Python Code
```python
from pipeline_builder import ModelRepository, ResourceCalculator, Stage
from pathlib import Path

repo = ModelRepository(Path("model_repository"))
calc = ResourceCalculator(repo)
gpu, ram = calc.calculate_pipeline_resources([Stage(1, ["owl"])], concurrency=8)
print(f"GPU: {gpu/1024:.2f} GB | RAM: {ram/1024:.2f} GB")
```

## 📋 What's Included

```
├── pipeline_builder.py              # Main GUI application (500 lines)
├── pipeline_builder_cli.py           # CLI interface (250 lines)
├── examples.py                       # 7 comprehensive examples
├── launch_gui.bat                    # Windows launcher script
├── launch_gui.sh                     # Linux/macOS launcher script
├── requirements.txt                  # Dependencies (Python 3.8+)
├── QUICKSTART.md                     # 5-minute guide
├── PIPELINE_BUILDER_README.md        # Full documentation (500+ lines)
└── SOLUTION_SUMMARY.md              # Complete overview
```

## 🎓 Core Concepts

### Stages
Models are arranged into **stages** where:
- **Models within a stage** run in **parallel**
- **Stages** execute **sequentially**

Example:
```
┌─────────────────────────────────┐
│ Stage 1 (Parallel)              │
│  owl (detection) = 301 MB       │
└─────────────────────────────────┘
           ↓
┌─────────────────────────────────┐
│ Stage 2 (Parallel)              │
│  siglip_text = 1720 MB          │
│  siglip_vision = 830 MB         │
└─────────────────────────────────┘

GPU Memory = max(Stage1, Stage2) = max(301, 2550) = 2550 MB
```

### Resource Calculation

**GPU Memory** = Sum of engine file sizes for unique models
```
owl (301) + siglip_text (1720) + siglip_vision (830) = 2851 MB
```

**RAM** = Base (512 MB) + Model overhead + Concurrency overhead + Tensor buffers
```
512 + (models × 256) + (concurrency × 128) + (gpu_memory × 0.2 × concurrency)
```

## 📊 Real Examples

### Example 1: Simple Detection
```python
stages = [Stage(1, ["owl"])]
concurrency = 8
→ GPU: 0.29 GB | RAM: 2.93 GB
```

### Example 2: Detection + Embedding
```python
stages = [
    Stage(1, ["owl"]),
    Stage(2, ["siglip_text", "siglip_vision"])
]
concurrency = 8
→ GPU: 2.49 GB | RAM: 10.45 GB
```

### Example 3: Full Analysis
```python
stages = [
    Stage(1, ["owl", "dfine"]),
    Stage(2, ["siglip_text", "siglip_vision", "videomae"])
]
concurrency = 16
→ GPU: 2.67 GB | RAM: 22.16 GB
```

## 🔧 Features

### Model Discovery
- Automatically scans model_repository/
- Reads config.pbtxt for each model
- Detects platform types (tensorrt_plan, ensemble, etc.)
- Measures engine file sizes

### Ensemble Handling
- Automatically resolves ensemble dependencies
- OWL = owlv2_step=1 + owlv2_step=2 + owlv2_step=3
- DFINE = dfine_step=1 + dfine_step=2 + dfine_step=3
- Prevents double-counting in resource calculation

### Resource Analysis
- Per-stage breakdown
- Scaling with concurrency
- Model details and dependencies
- Cost-benefit analysis

### Multiple Interfaces
- **GUI**: Intuitive tkinter interface
- **CLI**: Command-line tool for scripting
- **API**: Python library for integration
- **Examples**: 7 ready-to-run examples

## 📚 Documentation

| Document | Purpose |
|----------|---------|
| **QUICKSTART.md** | 5-minute getting started guide |
| **PIPELINE_BUILDER_README.md** | Complete feature documentation |
| **SOLUTION_SUMMARY.md** | Overview and architecture |
| **examples.py** | 7 working examples (runnable) |

## 💻 System Requirements

### Minimum
- **Python**: 3.8 or later
- **OS**: Windows, macOS, or Linux
- **RAM**: 4 GB
- **Disk**: 10 MB

### Recommended
- **Python**: 3.10+
- **GPU**: 8+ GB VRAM (for pipelines you're planning)
- **RAM**: 16+ GB

### No External Dependencies!
Everything uses Python's standard library + tkinter (included with Python).

## 🎯 Typical Workflow

1. **Launch the tool**
   ```bash
   python pipeline_builder.py
   ```

2. **Build your pipeline**
   - Select owl model → Add Stage
   - Select siglip_text, siglip_vision → Add Stage
   
3. **Set concurrency**
   - Enter: 8 (or 16, 32, etc.)

4. **Calculate**
   - Click "Calculate Resources"

5. **Review results**
   - GPU Memory: 2.49 GB
   - RAM: 10.45 GB

6. **Deploy**
   - Use results to configure your server
   - Allocate GPU and system memory
   - Set concurrency limits

## 🔍 Example Output

```
Resource Calculation Results
════════════════════════════════════════

Pipeline Configuration:
  Stages: 2
  Total Models: 3
  Concurrency: 8 requests

Resource Requirements:
  GPU Memory: 2549.71 MB (2.49 GB)
  RAM: 10697.94 MB (10.45 GB)

Stage Breakdown:

  Stage 1:
    Models: owl
    GPU: 301.01 MB (0.29 GB)
    RAM: 2648.00 MB (2.59 GB)

  Stage 2:
    Models: siglip_text, siglip_vision
    GPU: 2549.71 MB (2.49 GB)
    RAM: 8049.94 MB (7.86 GB)

Model Details:

  owl:
    Platform: ensemble
    Size: 0.00 MB (includes sub-models)

  owlv2_step=2_detection:
    Platform: tensorrt_plan
    Size: 301.01 MB

  siglip_text:
    Platform: tensorrt_plan
    Size: 1719.56 MB

  siglip_vision:
    Platform: tensorrt_plan
    Size: 830.15 MB
```

## 🎓 Examples

All examples are runnable and tested:

```bash
# Run all 7 examples
python examples.py

# Output shows:
# - Simple detection + embedding
# - Multi-detector ensemble
# - Full analysis pipeline
# - Scaling analysis (concurrency scaling)
# - Model information and dependencies
# - Finding optimal concurrency
# - Cost-benefit analysis
```

## 🛠️ Advanced Usage

### Finding Optimal Concurrency
```python
# Given: 8 GB GPU, 24 GB RAM
# Find: Maximum concurrency
for concurrency in range(1, 100):
    gpu, ram = calc.calculate_pipeline_resources(stages, concurrency)
    if gpu/1024 > 8 or ram/1024 > 24:
        print(f"Optimal: {concurrency-1}")
        break
```

### Cost-Benefit Analysis
```python
configs = [
    ("lightweight", ["owl"], 8),
    ("balanced", ["owl", "siglip_text"], 16),
    ("heavy", ["owl", "dfine", "siglip_text"], 32),
]

for name, models, concurrency in configs:
    stage = Stage(1, models)
    gpu, ram = calc.calculate_pipeline_resources([stage], concurrency)
    throughput = f"{concurrency} req/s"
    print(f"{name}: {gpu/1024:.2f}GB GPU, {ram/1024:.2f}GB RAM, {throughput}")
```

### Model Profiling
```python
# Get detailed model information
for name in repo.get_model_names():
    model = repo.get_model(name)
    deps = repo.get_all_dependencies(name)
    print(f"{name}: {model.engine_size_mb:.2f}MB, deps: {deps}")
```

## ⚙️ Configuration

### Model Repository Path
The tool searches for `model_repository/` in:
1. Current working directory
2. Script's parent directory
3. `~/deployed_inference_triton/model_repository`

To specify manually:
```bash
python pipeline_builder_cli.py --repo /path/to/model_repository
```

### Concurrency Ranges

| Range | Use Case | GPU RAM | System RAM |
|-------|----------|---------|-----------|
| 1-4 | Low latency, edge | 4-8 GB | 8-12 GB |
| 5-16 | Balanced (recommended) | 8-12 GB | 16-24 GB |
| 17-32 | High throughput | 12-16 GB | 24-32 GB |
| 33+ | Batch processing | 16+ GB | 32+ GB |

## 🐛 Troubleshooting

### GUI Won't Open
```bash
# Check if tkinter is installed
python -m tkinter

# If not, reinstall Python with tkinter option
# Or: sudo apt-get install python3-tk (Linux)
```

### Models Not Appearing
```bash
# Verify model_repository exists
ls model_repository/

# Check if config.pbtxt files exist
find model_repository -name "config.pbtxt"
```

### GPU Memory Shows 0
```bash
# Check if .trt files exist
find model_repository -name "*.trt"

# Verify engine files are in MODEL_NAME/1/ subdirectory
ls model_repository/owl/1/
```

### RAM Seems Too High
The calculation is **conservative** to be safe:
- Includes 512 MB Triton base overhead
- Adds 256 MB per model
- Adds 128 MB per concurrent request
- Adds 20% of GPU memory as tensor buffer

This is intentional to avoid out-of-memory errors.

## 📞 Support

For issues or questions:
1. Check **QUICKSTART.md** for common problems
2. Review **examples.py** for working examples
3. See **PIPELINE_BUILDER_README.md** for detailed docs
4. Run `python examples.py` to verify installation

## 📄 License

MIT License — Use freely, modify as needed.

## 🎉 Getting Started

### Windows
```bash
# Double-click launch_gui.bat
# OR
python pipeline_builder.py
```

### macOS/Linux
```bash
# Make executable
chmod +x launch_gui.sh

# Run
./launch_gui.sh

# OR
python3 pipeline_builder.py
```

## 🚀 What's Next?

1. **Try the GUI** — Immediate visual feedback
2. **Run examples** — See working configurations
3. **Build your pipeline** — Combine models for your use case
4. **Test on hardware** — Verify calculations match real usage
5. **Optimize** — Adjust concurrency for throughput

---

**Built for Triton Inference Server** | Supports TensorRT, ONNX, Ensemble Models

**Version**: 1.0 | **Last Updated**: 2024

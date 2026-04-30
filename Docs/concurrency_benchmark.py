"""
Concurrency benchmark for all ThreadPoolExecutor preprocess/postprocess modules.

For each module two measurements are taken (wall-clock time):

  sequential  –  execute([req]) called <concurrency> times in a loop
  concurrent  –  execute([req_0, ..., req_{N-1}]) called once

  speedup = sequential_mean / concurrent_mean

True parallelism: speedup ≈ min(concurrency, max_workers).
GIL note: cv2 + NumPy release the GIL; torch ATen ops also release the GIL.

Usage:
    python Docs/concurrency_benchmark.py [--concurrency N] [--warmup W] [--iterations I] [--json PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional

import numpy as np  # type: ignore[import-not-found]

try:
    import torch  # type: ignore[import-not-found]
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# pb_utils stub  (DLPack-aware so torch-based postprocess models work)
# ---------------------------------------------------------------------------

class _Tensor:
    def __init__(self, name: str, value: Any):
        self.name = name
        self._value = value

    def as_numpy(self) -> Any:
        if HAS_TORCH and isinstance(self._value, torch.Tensor):
            return self._value.numpy()
        return self._value

    def __dlpack__(self, stream: Any = None):
        if hasattr(self._value, "__dlpack__"):
            try:
                return self._value.__dlpack__(stream)
            except TypeError:
                return self._value.__dlpack__()
        raise TypeError(f"{type(self._value)} does not support DLPack")

    def __dlpack_device__(self) -> tuple:
        if hasattr(self._value, "__dlpack_device__"):
            return self._value.__dlpack_device__()
        return (1, 0)  # CPU

    @staticmethod
    def from_dlpack(name: str, value: Any) -> "_Tensor":
        return _Tensor(name, value)


class _PbUtils(ModuleType):
    Tensor = _Tensor

    class InferenceResponse:
        def __init__(self, output_tensors: Optional[List[Any]] = None, error: Any = None):
            self.output_tensors = output_tensors or []

    @staticmethod
    def get_input_tensor_by_name(request: Dict[str, Any], name: str) -> Any:
        return request[name]


def _ensure_pb_utils() -> None:
    if "triton_python_backend_utils" not in sys.modules:
        stub = _PbUtils("triton_python_backend_utils")
        sys.modules["triton_python_backend_utils"] = stub


def _ensure_transformers_stubs() -> None:
    """Minimal HuggingFace stubs so HF-dependent models import without downloading weights."""
    if "transformers" in sys.modules:
        return

    mod = ModuleType("transformers")

    class _FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, *a, **kw) -> "_FakeAutoProcessor":
            return cls()
        def post_process_object_detection(self, outputs, threshold, target_sizes):
            return [{"scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long),
                     "boxes": torch.zeros((0, 4))}] if HAS_TORCH else [{}]
        def post_process_grounded_object_detection(self, outputs, threshold, target_sizes, text_labels):
            return [{"scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long),
                     "boxes": torch.zeros((0, 4), dtype=torch.int32), "text_labels": []}] if HAS_TORCH else [{}]

    class _FakeAutoConfig:
        id2label: Dict[int, str] = {i: f"cls_{i}" for i in range(512)}
        @classmethod
        def from_pretrained(cls, *a, **kw) -> "_FakeAutoConfig":
            return cls()

    class _FakeCLIPTokenizerFast:
        @classmethod
        def from_pretrained(cls, *a, **kw) -> "_FakeCLIPTokenizerFast":
            return cls()
        def __call__(self, texts, padding=None, max_length=16, truncation=None, return_tensors=None):
            n = len(texts)
            return {"input_ids":      np.zeros((n, max_length), dtype=np.int64),
                    "attention_mask": np.ones((n, max_length),  dtype=np.int64)}

    mod.AutoProcessor        = _FakeAutoProcessor
    mod.AutoConfig           = _FakeAutoConfig
    mod.CLIPTokenizerFast    = _FakeCLIPTokenizerFast
    sys.modules["transformers"] = mod


def _load_model(model_dir: str, init_args: dict):
    """Import model.py, instantiate TritonPythonModel, and call initialize()."""
    path = REPO_ROOT / "model_repository" / model_dir / "1" / "model.py"
    _ensure_pb_utils()
    _ensure_transformers_stubs()
    slug = model_dir.replace("=", "_").replace("/", "_")
    spec = importlib.util.spec_from_file_location(f"concbench_{slug}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TritonPythonModel()
    model.initialize(init_args)
    return model


# ---------------------------------------------------------------------------
# Request factories
# ---------------------------------------------------------------------------

def _pb() -> Any:
    return sys.modules["triton_python_backend_utils"]


def _req_frame_1080p() -> dict:
    frame = np.empty((1, 1080, 1920, 3), dtype=np.uint8)
    return {"frame": _pb().Tensor("frame", frame)}


def _req_videomae() -> dict:
    frames = np.empty((1, 16, 1080, 1920, 3), dtype=np.uint8)
    return {"frames": _pb().Tensor("frames", frames)}


def _req_yolo_post() -> dict:
    output0 = np.random.uniform(0, 1, (1, 15, 8400)).astype(np.float32)
    sizes   = np.array([[1080, 1920]], dtype=np.int32)
    return {
        "output0":          _pb().Tensor("output0",          output0),
        "orig_target_sizes": _pb().Tensor("orig_target_sizes", sizes),
    }


def _req_dfine_post() -> dict:
    if HAS_TORCH:
        logits     = torch.randn(1, 300, 80)
        pred_boxes = torch.rand(1, 300, 4)
        sizes      = torch.tensor([[1080, 1920]], dtype=torch.int32)
    else:
        logits     = np.random.randn(1, 300, 80).astype(np.float32)
        pred_boxes = np.random.rand(1, 300, 4).astype(np.float32)
        sizes      = np.array([[1080, 1920]], dtype=np.int32)
    return {
        "logits":            _pb().Tensor("logits",            logits),
        "pred_boxes":        _pb().Tensor("pred_boxes",        pred_boxes),
        "orig_target_sizes": _pb().Tensor("orig_target_sizes", sizes),
    }


def _req_owlv2_pre() -> dict:
    frame  = np.empty((1, 1080, 1920, 3), dtype=np.uint8)
    labels = np.frombuffer(b"person,car", dtype=np.uint8)
    return {
        "frame":      _pb().Tensor("frame",      frame),
        "owl_labels": _pb().Tensor("owl_labels", labels),
    }


# ---------------------------------------------------------------------------
# Module registry
# ---------------------------------------------------------------------------

@dataclass
class ModuleSpec:
    name: str
    model_dir: str
    init_args: dict
    make_request: Callable[[], dict]


_YOLO_POST_INIT = {
    "model_config": json.dumps({"parameters": {
        "conf_thresh":  {"string_value": "0.45"},
        "iou_thresh":   {"string_value": "0.45"},
        "max_det":      {"string_value": "50"},
        "pre_nms_topk": {"string_value": "600"},
        "imgsz":        {"string_value": "640"},
    }})
}

_DFINE_POST_INIT = {
    "model_config": json.dumps({"parameters": {
        "threshold":      {"string_value": "0.5"},
        "max_detections": {"string_value": "50"},
    }})
}

MODULES: List[ModuleSpec] = [
    ModuleSpec("siglip_preprocess",  "siglip_step=1_preprocess",  {},              _req_frame_1080p),
    ModuleSpec("dfine_preprocess",   "dfine_step=1_preprocess",   {},              _req_frame_1080p),
    ModuleSpec("yolofd_preprocess",  "yolofd_step=1_preprocess",  {},              _req_frame_1080p),
    ModuleSpec("videomae_preprocess","videomae_step=1_preprocess", {},              _req_videomae),
    ModuleSpec("yolofd_postprocess", "yolofd_step=3_postprocess",  _YOLO_POST_INIT, _req_yolo_post),
    ModuleSpec("dfine_postprocess",  "dfine_step=3_postprocess",   _DFINE_POST_INIT,_req_dfine_post),
    ModuleSpec("owlv2_preprocess",   "owlv2_step=1_preprocess",   {},              _req_owlv2_pre),
]


# ---------------------------------------------------------------------------
# Benchmark core
# ---------------------------------------------------------------------------

@dataclass
class ConcurrencyResult:
    name: str
    concurrency: int
    max_workers: int
    seq_mean_ms: float
    seq_std_ms:  float
    con_mean_ms: float
    con_std_ms:  float
    speedup: float
    ideal_speedup: float
    efficiency_pct: float
    verdict: str


def _verdict(efficiency: float) -> str:
    if efficiency >= 70:
        return "PARALLEL"
    if efficiency >= 40:
        return "PARTIAL"
    return "SERIAL"


def _bench_module(spec: ModuleSpec, concurrency: int, warmup: int, iterations: int) -> ConcurrencyResult:
    _ensure_pb_utils()
    model = _load_model(spec.model_dir, spec.init_args)
    max_workers: int = getattr(getattr(model, "_executor", None), "_max_workers", concurrency)

    # Pre-allocate all requests outside timed loops
    requests    = [spec.make_request() for _ in range(concurrency)]
    single_req  = [requests[0]]

    # Warmup: a couple of single-request calls
    for _ in range(warmup):
        model.execute(single_req)

    # ── Sequential: N × execute([req]) ─────────────────────────────────────
    seq_times: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        for req in requests:
            model.execute([req])
        seq_times.append((time.perf_counter() - t0) * 1_000.0)

    # ── Concurrent: execute([req_0, ..., req_{N-1}]) ───────────────────────
    con_times: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        model.execute(requests)
        con_times.append((time.perf_counter() - t0) * 1_000.0)

    if hasattr(model, "finalize"):
        try:
            model.finalize()
        except Exception:
            pass

    seq = np.array(seq_times)
    con = np.array(con_times)
    seq_mean = float(seq.mean())
    con_mean = float(con.mean())
    speedup   = seq_mean / con_mean if con_mean > 0 else float("nan")
    ideal     = float(min(concurrency, max_workers))
    eff       = (speedup / ideal) * 100.0 if ideal > 0 else float("nan")

    return ConcurrencyResult(
        name=spec.name,
        concurrency=concurrency,
        max_workers=max_workers,
        seq_mean_ms=seq_mean,
        seq_std_ms=float(seq.std()),
        con_mean_ms=con_mean,
        con_std_ms=float(con.std()),
        speedup=speedup,
        ideal_speedup=ideal,
        efficiency_pct=eff,
        verdict=_verdict(eff),
    )


# ---------------------------------------------------------------------------
# CLI + output
# ---------------------------------------------------------------------------

def _print_table(results: List[ConcurrencyResult]) -> None:
    W_NAME  = 22
    W_CON   = 5
    W_WRKR  = 6
    W_SEQ   = 12
    W_CONC  = 12
    W_SPD   = 8
    W_IDEAL = 7
    W_EFF   = 9
    W_VERD  = 9

    hdr = (
        f"{'module':<{W_NAME}} | {'N':>{W_CON}} | {'wrkrs':>{W_WRKR}} | "
        f"{'seq_mean_ms':>{W_SEQ}} | {'con_mean_ms':>{W_CONC}} | "
        f"{'speedup':>{W_SPD}} | {'ideal':>{W_IDEAL}} | {'eff%':>{W_EFF}} | {'verdict':<{W_VERD}}"
    )
    sep = "-" * len(hdr)
    print(sep)
    print(hdr)
    print(sep)
    for r in results:
        eff_str = f"{r.efficiency_pct:.1f}%" if not (r.efficiency_pct != r.efficiency_pct) else "n/a"
        spd_str = f"{r.speedup:.2f}x"        if not (r.speedup != r.speedup)              else "n/a"
        print(
            f"{r.name:<{W_NAME}} | {r.concurrency:>{W_CON}} | {r.max_workers:>{W_WRKR}} | "
            f"{r.seq_mean_ms:>{W_SEQ}.2f} | {r.con_mean_ms:>{W_CONC}.2f} | "
            f"{spd_str:>{W_SPD}} | {r.ideal_speedup:>{W_IDEAL}.1f}x | "
            f"{eff_str:>{W_EFF}} | {r.verdict:<{W_VERD}}"
        )
    print(sep)
    print()
    print("  seq_mean_ms  = total wall time for N sequential execute([req]) calls")
    print("  con_mean_ms  = wall time for one execute([req_0, ..., req_{N-1}]) call")
    print("  speedup      = seq / con  (ideal = min(N, max_workers))")
    print("  efficiency%  = speedup / ideal * 100  (100% = perfect linear parallelism)")
    print("  PARALLEL >= 70%  |  PARTIAL 40–70%  |  SERIAL < 40%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrency benchmark for pre/postprocess models")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="Number of requests per batch (default: 4)")
    parser.add_argument("--warmup",      type=int, default=3,
                        help="Warmup iterations (default: 3)")
    parser.add_argument("--iterations",  type=int, default=10,
                        help="Timed iterations per condition (default: 10)")
    parser.add_argument("--modules",     nargs="+", default=None,
                        help="Run only these module names (default: all)")
    parser.add_argument("--json",        type=str,  default=None,
                        help="Write results as JSON to this path")
    args = parser.parse_args()

    targets = [m for m in MODULES if args.modules is None or m.name in args.modules]

    print(f"\nConcurrency benchmark  |  N={args.concurrency}  warmup={args.warmup}  iter={args.iterations}\n")

    results: List[ConcurrencyResult] = []
    for spec in targets:
        print(f"  [{spec.name}] ...", end="", flush=True)
        try:
            r = _bench_module(spec, args.concurrency, args.warmup, args.iterations)
            results.append(r)
            print(f"  speedup={r.speedup:.2f}x  ({r.verdict})")
        except Exception as exc:
            print(f"  SKIPPED ({type(exc).__name__}: {exc})")

    print()
    _print_table(results)

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
        print(f"\nJSON written to {out_path}")


if __name__ == "__main__":
    main()

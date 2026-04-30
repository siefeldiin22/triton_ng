from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np  # type: ignore[import-not-found]

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional runtime dependency
    cv2 = None


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class BenchmarkTarget:
    name: str
    category: str
    file_path: Path
    callable_obj: Callable[..., Any]
    dummy_args_factory: Callable[[], Tuple[Tuple[Any, ...], Dict[str, Any]]]


@dataclass
class BenchmarkResult:
    name: str
    category: str
    file_path: str
    status: str
    mean_ms: Optional[float]
    min_ms: Optional[float]
    max_ms: Optional[float]
    std_ms: Optional[float]
    iterations: int
    details: str = ""


class _PbUtilsStub(ModuleType):
    """Lightweight stub to allow importing Triton backend model files."""

    class Tensor:
        def __init__(self, name: str, value: Any):
            self.name = name
            self._value = value

        def as_numpy(self) -> Any:
            return self._value

        @staticmethod
        def from_dlpack(name: str, value: Any) -> "_PbUtilsStub.Tensor":
            return _PbUtilsStub.Tensor(name, value)

    class InferenceResponse:
        def __init__(self, output_tensors: Optional[List[Any]] = None):
            self.output_tensors = output_tensors or []

    @staticmethod
    def get_input_tensor_by_name(request: Dict[str, Any], name: str) -> Any:
        return request[name]


def _ensure_pb_utils_stub() -> None:
    if "triton_python_backend_utils" not in sys.modules:
        sys.modules["triton_python_backend_utils"] = _PbUtilsStub("triton_python_backend_utils")


def _import_module_from_path(file_path: Path) -> ModuleType:
    module_name = f"runtime_est_{file_path.stem}_{abs(hash(str(file_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create import spec for {file_path}")

    module = importlib.util.module_from_spec(spec)
    _ensure_pb_utils_stub()
    spec.loader.exec_module(module)
    return module


def _discover_stage_files(root: Path) -> Iterable[Tuple[str, Path]]:
    patterns = [
        ("preprocess", "model_repository/**/*step=1_preprocess*/**/model.py"),
        ("postprocess", "model_repository/**/*step=3_postprocess*/**/model.py"),
    ]
    for category, pattern in patterns:
        for path in sorted(root.glob(pattern)):
            yield category, path


def _dummy_frame(h: int = 1080, w: int = 1920, batch: int = 1) -> np.ndarray:
    frame = np.random.randint(0, 256, size=(batch, h, w, 3), dtype=np.uint8)
    return frame


def _dummy_boxes(n: int = 3000) -> np.ndarray:
    x1y1 = np.random.uniform(0.0, 500.0, size=(n, 2)).astype(np.float32)
    wh = np.random.uniform(1.0, 140.0, size=(n, 2)).astype(np.float32)
    x2y2 = x1y1 + wh
    return np.concatenate([x1y1, x2y2], axis=1)


def _factory_for_function(func_name: str) -> Optional[Callable[[], Tuple[Tuple[Any, ...], Dict[str, Any]]]]:
    if func_name == "ultralytics_letterbox":
        return lambda: ((np.random.randint(0, 256, size=(1080, 1920, 3), dtype=np.uint8),), {})
    if func_name == "xywh_to_xyxy_np":
        return lambda: ((np.random.uniform(0.0, 640.0, size=(8400, 4)).astype(np.float32),), {})
    if func_name == "nms_xyxy_np":
        return lambda: ((_dummy_boxes(2000), np.random.uniform(0.0, 1.0, size=(2000,)).astype(np.float32)), {})
    if func_name == "nms_multiclass_fast":
        return lambda: (
            (
                _dummy_boxes(2000),
                np.random.uniform(0.0, 1.0, size=(2000,)).astype(np.float32),
                np.random.randint(0, 4, size=(2000,), dtype=np.int32),
                0.45,
                0.45,
                300,
            ),
            {},
        )
    if func_name == "letterbox_params":
        return lambda: ((1080, 1920), {})
    return None


def _factory_for_bound_method(owner_cls_name: str, method_name: str) -> Optional[Callable[[], Tuple[Tuple[Any, ...], Dict[str, Any]]]]:
    if method_name != "forward":
        return None

    if owner_cls_name == "SigLipTransform":
        return lambda: ((_dummy_frame(batch=1),), {})

    if owner_cls_name == "VideoMAEv2Transform":
        try:
            import torch  # type: ignore[import-not-found]
        except Exception:
            return None
        return lambda: ((torch.randint(0, 256, (1, 16, 3, 224, 224), dtype=torch.uint8),), {})

    return None


def _collect_targets_for_module(category: str, file_path: Path, module: ModuleType) -> List[BenchmarkTarget]:
    targets: List[BenchmarkTarget] = []

    for attr_name, attr in inspect.getmembers(module):
        if inspect.isfunction(attr):
            factory = _factory_for_function(attr_name)
            if factory is not None:
                display_name = attr_name
                if attr_name == "nms_xyxy_np":
                    display_name = "nms_xyxy_np[fallback_synthetic]"
                elif attr_name == "nms_multiclass_fast":
                    display_name = "nms_multiclass_fast[synthetic]"
                targets.append(
                    BenchmarkTarget(
                        name=f"{file_path.parent.parent.name}:{display_name}",
                        category=category,
                        file_path=file_path,
                        callable_obj=attr,
                        dummy_args_factory=factory,
                    )
                )

        if inspect.isclass(attr):
            if attr_name not in {"SigLipTransform", "VideoMAEv2Transform"}:
                continue
            try:
                instance = attr()
            except Exception:
                continue

            for method_name, method in inspect.getmembers(instance, predicate=callable):
                factory = _factory_for_bound_method(attr_name, method_name)
                if factory is None:
                    continue
                targets.append(
                    BenchmarkTarget(
                        name=f"{file_path.parent.parent.name}:{attr_name}.{method_name}",
                        category=category,
                        file_path=file_path,
                        callable_obj=method,
                        dummy_args_factory=factory,
                    )
                )

    # Add an execute-path benchmark for YOLO postprocess to reflect practical runtime.
    if category == "postprocess" and file_path.parent.parent.name == "yolofd_step=3_postprocess":
        model_cls = getattr(module, "TritonPythonModel", None)
        if model_cls is not None:
            try:
                model = model_cls()
                model.initialize(
                    {
                        "model_config": json.dumps(
                            {
                                "parameters": {
                                    "conf_thresh": {"string_value": "0.45"},
                                    "iou_thresh": {"string_value": "0.45"},
                                    "max_det": {"string_value": "50"},
                                    "pre_nms_topk": {"string_value": "600"},
                                    "imgsz": {"string_value": "640"},
                                }
                            }
                        )
                    }
                )

                pb_utils = sys.modules["triton_python_backend_utils"]

                _yolo_output0 = np.random.uniform(0.0, 1.0, size=(1, 8, 8400)).astype(np.float32)
                _yolo_orig_sizes = np.asarray([[1080, 1920]], dtype=np.int32)

                def _run_yolo_execute_once() -> None:
                    request = {
                        "output0": pb_utils.Tensor("output0", _yolo_output0),
                        "orig_target_sizes": pb_utils.Tensor("orig_target_sizes", _yolo_orig_sizes),
                    }
                    model.execute([request])

                targets.append(
                    BenchmarkTarget(
                        name=f"{file_path.parent.parent.name}:execute[full_path_mock]",
                        category=category,
                        file_path=file_path,
                        callable_obj=_run_yolo_execute_once,
                        dummy_args_factory=lambda: ((), {}),
                    )
                )
            except Exception:
                pass

    # Add execute-path benchmark for DFINE preprocess.
    if category == "preprocess" and file_path.parent.parent.name == "dfine_step=1_preprocess":
        model_cls = getattr(module, "TritonPythonModel", None)
        if model_cls is not None:
            try:
                model = model_cls()
                model.initialize({})
                pb_utils = sys.modules["triton_python_backend_utils"]

                # Pre-allocate once outside the timed closure so dummy input
                # generation is not included in the measured runtime.
                _dfine_pre_frame = np.empty((1, 1080, 1920, 3), dtype=np.uint8)

                def _run_dfine_pre_execute_once() -> None:
                    request = {"frame": pb_utils.Tensor("frame", _dfine_pre_frame)}
                    model.execute([request])

                targets.append(
                    BenchmarkTarget(
                        name=f"{file_path.parent.parent.name}:execute[full_path_mock]",
                        category=category,
                        file_path=file_path,
                        callable_obj=_run_dfine_pre_execute_once,
                        dummy_args_factory=lambda: ((), {}),
                    )
                )
            except Exception:
                pass

    # Add execute-path benchmark for DFINE postprocess.
    if category == "postprocess" and file_path.parent.parent.name == "dfine_step=3_postprocess":
        model_cls = getattr(module, "TritonPythonModel", None)
        if model_cls is not None:
            try:
                import torch  # type: ignore[import-not-found]

                class _FakeDfinePostProcessor:
                    def post_process_object_detection(self, outputs: Any, threshold: float, target_sizes: Any) -> List[Dict[str, Any]]:
                        logits = outputs["logits"]
                        pred_boxes = outputs["pred_boxes"]

                        if logits.ndim == 2:
                            logits = logits.unsqueeze(0)
                        if pred_boxes.ndim == 2:
                            pred_boxes = pred_boxes.unsqueeze(0)

                        batch = int(logits.shape[0])
                        out: List[Dict[str, Any]] = []
                        for b in range(batch):
                            cls_scores = torch.softmax(logits[b], dim=-1)
                            scores, labels = torch.max(cls_scores, dim=-1)
                            keep = scores >= threshold
                            if keep.any():
                                out.append(
                                    {
                                        "scores": scores[keep].to(dtype=torch.float32),
                                        "labels": labels[keep].to(dtype=torch.int64),
                                        "boxes": pred_boxes[b][keep].to(dtype=torch.float32),
                                    }
                                )
                            else:
                                out.append(
                                    {
                                        "scores": torch.empty((0,), dtype=torch.float32),
                                        "labels": torch.empty((0,), dtype=torch.int64),
                                        "boxes": torch.empty((0, 4), dtype=torch.float32),
                                    }
                                )
                        return out

                model = model_cls()
                model.threshold = 0.5
                model.max_detections = 50
                model.postprocessor = _FakeDfinePostProcessor()
                model.id2label = {i: f"cls_{i}" for i in range(512)}

                _dfine_post_logits = torch.randn(1, 300, 80, dtype=torch.float32)
                _dfine_post_boxes = torch.rand(1, 300, 4, dtype=torch.float32)
                _dfine_post_sizes = torch.tensor([[1080, 1920]], dtype=torch.int32)

                def _run_dfine_post_execute_once() -> None:
                    request = {
                        "logits": _dfine_post_logits,
                        "pred_boxes": _dfine_post_boxes,
                        "orig_target_sizes": _dfine_post_sizes,
                    }
                    model.execute([request])

                targets.append(
                    BenchmarkTarget(
                        name=f"{file_path.parent.parent.name}:execute[full_path_mock]",
                        category=category,
                        file_path=file_path,
                        callable_obj=_run_dfine_post_execute_once,
                        dummy_args_factory=lambda: ((), {}),
                    )
                )
            except Exception:
                pass

    return targets


def _run_single_target(target: BenchmarkTarget, warmup: int, iterations: int) -> BenchmarkResult:
    times_ms: List[float] = []

    try:
        for _ in range(max(0, warmup)):
            args, kwargs = target.dummy_args_factory()
            target.callable_obj(*args, **kwargs)

        for _ in range(max(1, iterations)):
            args, kwargs = target.dummy_args_factory()
            t0 = time.perf_counter()
            target.callable_obj(*args, **kwargs)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

        arr = np.asarray(times_ms, dtype=np.float64)
        return BenchmarkResult(
            name=target.name,
            category=target.category,
            file_path=str(target.file_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            status="ok",
            mean_ms=float(arr.mean()),
            min_ms=float(arr.min()),
            max_ms=float(arr.max()),
            std_ms=float(arr.std()),
            iterations=len(times_ms),
        )
    except Exception as exc:
        details = f"{type(exc).__name__}: {exc}"
        return BenchmarkResult(
            name=target.name,
            category=target.category,
            file_path=str(target.file_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            status="skipped",
            mean_ms=None,
            min_ms=None,
            max_ms=None,
            std_ms=None,
            iterations=0,
            details=details,
        )


def _format_results_table(results: List[BenchmarkResult]) -> str:
    headers = [
        "target",
        "type",
        "status",
        "mean_ms",
        "min_ms",
        "max_ms",
        "std_ms",
        "iterations",
        "details",
    ]

    rows: List[List[str]] = []
    for r in results:
        rows.append(
            [
                r.name,
                r.category,
                r.status,
                f"{r.mean_ms:.3f}" if r.mean_ms is not None else "-",
                f"{r.min_ms:.3f}" if r.min_ms is not None else "-",
                f"{r.max_ms:.3f}" if r.max_ms is not None else "-",
                f"{r.std_ms:.3f}" if r.std_ms is not None else "-",
                str(r.iterations),
                r.details,
            ]
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for idx, col in enumerate(row):
            widths[idx] = max(widths[idx], len(col))

    def fmt_row(cols: List[str]) -> str:
        return " | ".join(col.ljust(widths[idx]) for idx, col in enumerate(cols))

    sep = "-+-".join("-" * w for w in widths)
    out = [fmt_row(headers), sep]
    out.extend(fmt_row(row) for row in rows)
    return "\n".join(out)


def discover_targets(root: Path) -> List[BenchmarkTarget]:
    targets: List[BenchmarkTarget] = []
    for category, file_path in _discover_stage_files(root):
        try:
            module = _import_module_from_path(file_path)
        except Exception:
            continue

        targets.extend(_collect_targets_for_module(category, file_path, module))

    return targets


def run_benchmarks(root: Path, warmup: int, iterations: int) -> List[BenchmarkResult]:
    targets = discover_targets(root)
    results: List[BenchmarkResult] = []

    if not targets:
        return [
            BenchmarkResult(
                name="none",
                category="n/a",
                file_path="n/a",
                status="skipped",
                mean_ms=None,
                min_ms=None,
                max_ms=None,
                std_ms=None,
                iterations=0,
                details="No supported preprocess/postprocess callables discovered.",
            )
        ]

    for target in targets:
        results.append(_run_single_target(target, warmup=warmup, iterations=iterations))

    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate runtime of preprocess/postprocess callables with dummy inputs."
    )
    parser.add_argument("--warmup", type=int, default=3, help="Number of warmup runs per target.")
    parser.add_argument("--iterations", type=int, default=20, help="Timed runs per target.")
    parser.add_argument(
        "--json",
        type=str,
        default="",
        help="Optional output path for JSON report.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    results = run_benchmarks(REPO_ROOT, warmup=args.warmup, iterations=args.iterations)

    print(_format_results_table(results))

    if args.json:
        output = [r.__dict__ for r in results]
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report: {out_path}")

    ok_count = sum(1 for r in results if r.status == "ok")
    skip_count = len(results) - ok_count
    print(f"\nSummary: ok={ok_count}, skipped={skip_count}, total={len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from ultralytics import YOLO

_PRECISION_FLAGS: dict[str, list[str]] = {
    "fp32":  [],
    "fp16":  ["--fp16"],
    "fp8":   ["--fp8"],
    "int8":  ["--int8"],
    "int16": ["--int16"],
}

_FAST_TRT_FLAGS = [
    "--builderOptimizationLevel=0",
    "--minTiming=1",
    "--avgTiming=1",
]

# scp <user.name>@10.20.0.30:/home/ai-team/microspot-ai/police-deployment/triton_server/notebooks/scene-analysis-finetuning/models/fire_n_drone.pt .
# model = YOLO("../models/PPE_YOLO11L.pt") # ppe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export a YOLO11 model to a TensorRT engine.")
    p.add_argument(
        "--pt_path",
        type=Path,
        default=Path("./models/Fire_Smoke.pt"),
        help="Path to the YOLO11 .pt checkpoint (default: ./models/Fire_Smoke.pt).",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "exported_models",
        help="Directory where the .trt engine will be written.",
    )
    p.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Stem name for the output engine (default: derived from --pt_path).",
    )
    p.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square input resolution for export (default: 640).",
    )
    p.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index for TensorRT build (default: 0).",
    )
    p.add_argument(
        "--precision",
        choices=["fp32", "fp16", "fp8", "int8", "int16"],
        default="fp16",
        help="TensorRT engine precision (default: fp16).",
    )
    p.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast TensorRT build mode (lower optimization/timing iterations).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.fast:
        os.environ["TRT_FAST_MODE"] = "1"

    model_name = args.model_name or args.pt_path.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.pt_path))

    model_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=12,
        dynamic=True,
        simplify=True,
        batch=16,
    )

    engine_path = args.output_dir / f"{model_name}.trt"

    # Ultralytics can leave CUDA visibility set to CPU-only; ensure trtexec sees a GPU.
    trtexec_env = os.environ.copy()
    trtexec_env["CUDA_VISIBLE_DEVICES"] = str(args.device)

    print("Building TensorRT engine with profile")
    result = subprocess.run(
        [
            "trtexec",
            f"--onnx={model_path}",
            f"--saveEngine={engine_path}",
            f"--device={args.device}",
            "--noDataTransfers",
            "--useCudaGraph",
            "--useSpinWait",
            "--verbose",
            f"--minShapes=images:1x3x{args.imgsz}x{args.imgsz}",
            f"--optShapes=images:4x3x{args.imgsz}x{args.imgsz}",
            f"--maxShapes=images:16x3x{args.imgsz}x{args.imgsz}",
            *_PRECISION_FLAGS.get(args.precision, ["--fp16"]),
            *(_FAST_TRT_FLAGS if os.environ.get("TRT_FAST_MODE") == "1" else []),
        ],
        env=trtexec_env,
        capture_output=True,
        text=True,
    )

    print("trtexec stdout:\n", result.stdout)
    print("trtexec stderr:\n", result.stderr)
    result.check_returncode()
    print(f"Engine written to: {engine_path}")


if __name__ == "__main__":
    main()
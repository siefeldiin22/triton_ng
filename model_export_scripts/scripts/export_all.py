"""
Export All Triton Models
========================
Single entry-point to build every TensorRT engine required by the Triton server
and deploy each engine directly into the model repository.

Models covered
--------------
  anpr     – ANPR pipeline engines (5 total):
               iwpod_bs16_480x640.engine  → model_repository/iwpod_trt/1/
               pp_det_b16.trt             → model_repository/pp_det_trt/1/
               trocr_encoder_b32_fp16.engine  }
               decoder_init_b32_fp16.engine   } → model_repository/TrOCR/
               decoder_step_b32_fp16.engine   }

  dfine    – D-FINE object detector:
               dfine-xlarge-obj365.trt    → model_repository/dfine_step=2_detection/1/

    owl      – OWL ensemble + OWLv2 detector engine:
               owlv2_dynamic_prompts_fp16.trt → model_repository/owlv2_step=2_detection/1/
                         NOTE: model_repository/owl/ is an ensemble model and does not store
                         a TensorRT engine in owl/1/.

  siglip   – SigLIP text + vision encoders (written directly to model_repository):
               siglip_text/1/hf_siglip_text_encoder.trt
               siglip_text_v2/1/siglip_text_v2.trt
               siglip_vision_v1/1/siglip_vision_v1.trt
               siglip_vision_v2/1/siglip_vision_v2.trt
               siglip_vision/1/hf_siglip_vision_encoder_fp16.trt (copy of v1)
               siglip_step=2_embeddings/1/siglip_vision_v1.trt   (copy of v1)

  videomae – VideoMAEv2 violence classifier:
               videomaev2_distill_amp.trt → model_repository/videomae_step=2_classification/1/

  yolov11  – YOLO11 fire/smoke/drone detector:
               <model_name>.trt → model_repository/yolofd_step=2_detection/1/Fire_Smoke.trt
               (Triton config expects the filename Fire_Smoke.trt)


Usage
-----
    # Export all models (pp_det ONNX auto-downloaded when paddle2onnx unavailable):
    python export_all.py

    # Specific groups only:
    python export_all.py --models dfine owl

    # ANPR only, with a local pp_det ONNX:
    python export_all.py --models anpr --pp_det_onnx ./onnx_out/inference.onnx

    # Custom output and Triton repo paths:
    python export_all.py --output_dir /mnt/scratch/exports --triton_repo /mnt/triton/model_repository
"""

from __future__ import annotations

import argparse
import shutil
import sys
import subprocess
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent.resolve()
REPO_ROOT = SCRIPT_DIR.parent

ALL_MODELS = ["anpr", "dfine", "owl", "siglip", "videomae", "yolov11"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(script: Path, extra_args: list[str]) -> None:
    """Run *script* with *extra_args* as a subprocess; raise on failure."""
    cmd = [sys.executable, str(script)] + extra_args
    print(f"\n{'='*64}")
    print(f"  Running: {script.name}  {' '.join(extra_args)}")
    print(f"{'='*64}")
    subprocess.run(cmd, check=True, cwd=str(SCRIPT_DIR))


def _copy(src: Path, dst_dir: Path, *, rename: str | None = None) -> None:
    """
    Copy *src* into *dst_dir*, creating the directory if needed.
    Optionally rename the file to *rename* inside the destination.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (rename or src.name)
    shutil.copy2(str(src), str(dst))
    print(f"  Deployed: {src.name}  →  {dst}")


def _require(path: Path, label: str) -> bool:
    """Print a warning if *path* does not exist; return False in that case."""
    if not path.exists():
        print(f"  [WARN] Expected engine not found after export: {path}")
        print(f"         {label} may not be deployed to the Triton repository.")
        return False
    return True


# ---------------------------------------------------------------------------
# Per-group export + deploy
# ---------------------------------------------------------------------------

def export_anpr(
    output_dir: Path,
    triton_repo: Path,
    device: int,
    pp_det_onnx: str | None,
    skip_if_exist: bool = False,
    precision: str = "fp16",
    fast: bool = False,
) -> None:
    # Target files in the repo
    targets = [
        triton_repo / "iwpod_trt" / "1" / "iwpod_bs16_480x640.engine",
        triton_repo / "pp_det_trt" / "1" / "pp_det_b16.trt",
        triton_repo / "TrOCR" / "trocr_encoder_b32_fp16.engine",
        triton_repo / "TrOCR" / "decoder_init_b32_fp16.engine",
        triton_repo / "TrOCR" / "decoder_step_b32_fp16.engine",
    ]
    if skip_if_exist and any_targets_exist(targets):
        print("[SKIP] ANPR targets already exist. Skipping export.")
        return
    """
    Delegate to anpr_export.py (iwpod + pp_det + trocr x3), then copy each
    engine into its Triton model folder.
    """
    anpr_dir = output_dir / "anpr"

    extra = [
        "--models", "iwpod", "pp_det", "trocr",
        "--device", str(device),
        "--output_dir", str(anpr_dir),
        "--precision", precision,
    ]
    if fast:
        extra.append("--fast")
    if pp_det_onnx:
        extra += ["--pp_det_onnx", pp_det_onnx]

    _run(SCRIPT_DIR / "anpr_export.py", extra)

    # -- copy engines --
    iwpod_engine = anpr_dir / "iwpod" / "iwpod_bs16_480x640.engine"
    # Backward-compat: anpr_export.py renames .trt → .engine
    if _require(iwpod_engine, "iwpod"):
        _copy(iwpod_engine, triton_repo / "iwpod_trt" / "1")

    pp_det_engine = anpr_dir / "pp_det" / "pp_det_b16.trt"
    if _require(pp_det_engine, "pp_det"):
        _copy(pp_det_engine, triton_repo / "pp_det_trt" / "1")

    trocr_dir = anpr_dir / "trocr"
    for engine_name in [
        "trocr_encoder_b32_fp16.engine",
        "decoder_init_b32_fp16.engine",
        "decoder_step_b32_fp16.engine",
    ]:
        eng = trocr_dir / engine_name
        if _require(eng, engine_name):
            _copy(eng, triton_repo / "TrOCR")


def export_dfine(
    output_dir: Path,
    triton_repo: Path,
    device: int,
    skip_if_exist: bool = False,
    precision: str = "fp16",
    fast: bool = False,
) -> None:
    target = triton_repo / "dfine_step=2_detection" / "1" / "dfine-xlarge-obj365.trt"
    if skip_if_exist and target.exists():
        print("[SKIP] D-FINE target already exists. Skipping export.")
        return
    """
    Export D-FINE and deploy to dfine_step=2_detection.
    """
    dfine_dir = output_dir / "dfine"

    extra = [
        "--actions", "export",
        "--device", str(device),
        "--export_dir", str(dfine_dir),
        "--model_name", "dfine-xlarge-obj365",
        "--precision", precision,
    ]
    if fast:
        extra.append("--fast")
    _run(SCRIPT_DIR / "dfine.py", extra)

    engine = dfine_dir / "dfine-xlarge-obj365.trt"
    if _require(engine, "dfine"):
        _copy(engine, triton_repo / "dfine_step=2_detection" / "1")


def export_owl(
    output_dir: Path,
    triton_repo: Path,
    device: int,
    skip_if_exist: bool = False,
    precision: str = "fp16",
    fast: bool = False,
) -> None:
    target = triton_repo / "owlv2_step=2_detection" / "1" / "owlv2_dynamic_prompts_fp16.trt"
    if skip_if_exist and target.exists():
        print("[SKIP] OWL target already exists. Skipping export.")
        return
    """
    Export the OWLv2 engine used by the top-level owl ensemble.
    """
    owl_dir = output_dir / "owl"

    extra = [
        "--actions", "export",
        "--device", str(device),
        "--export_dir", str(owl_dir),
        "--model_name", "owlv2_dynamic_prompts_fp16",
        "--precision", precision,
    ]
    if fast:
        extra.append("--fast")
    _run(SCRIPT_DIR / "owlv2.py", extra)

    engine = owl_dir / "owlv2_dynamic_prompts_fp16.trt"
    if _require(engine, "owl"):
        _copy(engine, triton_repo / "owlv2_step=2_detection" / "1")


def export_siglip(
    triton_repo: Path,
    device: int,
    skip_if_exist: bool = False,
    precision: str = "fp16",
    fast: bool = False,
) -> None:
    expected = [
        triton_repo / "siglip_text" / "1" / "hf_siglip_text_encoder.trt",
        triton_repo / "siglip_text_v2" / "1" / "siglip_text_v2.trt",
        triton_repo / "siglip_vision_v1" / "1" / "siglip_vision_v1.trt",
        triton_repo / "siglip_vision_v2" / "1" / "siglip_vision_v2.trt",
        triton_repo / "siglip_vision" / "1" / "hf_siglip_vision_encoder_fp16.trt",
        triton_repo / "siglip_step=2_embeddings" / "1" / "siglip_vision_v1.trt",
    ]
    if skip_if_exist and any_targets_exist(expected):
        print("[SKIP] SigLIP targets already exist. Skipping export.")
        return
    """
    Export all SigLIP variants (text v1/v2, vision v1/v2).
    export_siglip_required.py writes engines directly into model_repository/
    so no separate copy step is needed.
    """
    # The script uses a hardcoded ROOT = Path(__file__).resolve().parents[1],
    # which resolves to REPO_ROOT when run from SCRIPT_DIR.  Pass device via
    # the DEVICE_INDEX constant workaround (the script does not accept CLI args
    # for device), so we patch nothing and just run it.
    extra = ["--precision", precision]
    if fast:
        extra.append("--fast")
    _run(SCRIPT_DIR / "export_siglip_required.py", extra)

    # Confirm expected files landed in the right places.
    for p in expected:
        if p.exists():
            print(f"  Verified: {p}")
        else:
            print(f"  [WARN] Missing after siglip export: {p}")


def export_yolov11(
    output_dir: Path,
    triton_repo: Path,
    device: int,
    pt_path: Path,
    model_name: str = "Fire_Smoke",
    skip_if_exist: bool = True,
    precision: str = "fp16",
    fast: bool = False,
) -> None:
    yolo_dir = output_dir / "yolov11"
    target = triton_repo / "yolofd_step=2_detection" / "1" / "Fire_Smoke.trt"
    print(f"  YOLOv11 export target: {target}")
    if skip_if_exist and target.exists():
        print("[SKIP] YOLOv11 target already exists. Skipping export.")
        return
    extra = [
        "--pt_path", str(pt_path),
        "--output_dir", str(yolo_dir),
        "--model_name", str(model_name),
        "--precision", precision,
    ]
    if fast:
        extra.append("--fast")
    _run(SCRIPT_DIR / "yolov11.py", extra)
    engine = yolo_dir / f"{model_name}.trt"
    if _require(engine, "yolov11"):
        _copy(engine, triton_repo / "yolofd_step=2_detection" / "1", rename="Fire_Smoke.trt")


def export_videomae(
    output_dir: Path,
    triton_repo: Path,
    device: int,
    skip_if_exist: bool = False,
    precision: str = "fp16",
    fast: bool = False,
) -> None:
    target = triton_repo / "videomae_step=2_classification" / "1" / "videomaev2_distill_amp.trt"
    if skip_if_exist and target.exists():
        print("[SKIP] VideoMAE target already exists. Skipping export.")
        return
    """Export VideoMAEv2 distill and deploy to videomae_step=2_classification."""
    videomae_dir = output_dir / "videomae"

    extra = [
        "--actions", "export",
        "--device", str(device),
        "--export_dir", str(videomae_dir),
        "--model_name", "videomaev2_distill_amp",
        "--precision", precision,
    ]
    if fast:
        extra.append("--fast")
    _run(SCRIPT_DIR / "videomaev2_distill.py", extra)

    engine = videomae_dir / "videomaev2_distill_amp.trt"
    if _require(engine, "videomae"):
        _copy(engine, triton_repo / "videomae_step=2_classification" / "1")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export all TensorRT engines required by the Triton inference server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=ALL_MODELS,
        metavar="MODEL",
        help=(
            f"Model groups to export. Choices: {ALL_MODELS}. "
            "Default: all groups."
        ),
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index used for all exports (default: 0).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=SCRIPT_DIR / "exported_models",
        help="Root directory for intermediate ONNX / engine files (default: ./exported_models).",
    )
    parser.add_argument(
        "--triton_repo",
        type=Path,
        default=REPO_ROOT.parent / "model_repository",
        help="Root of the Triton model repository (default: ../../model_repository).",
    )
    parser.add_argument(
        "--pp_det_onnx",
        type=str,
        default=None,
        help=(
            "Path to the pp_det ONNX file.  When omitted the script will try to "
            "auto-download from Hugging Face (requires huggingface_hub)."
        ),
    )
    parser.add_argument(
        "--yolo_pt",
        type=Path,
        default=REPO_ROOT.parent / "models" / "Fire_Smoke.pt",
        help=(
            "Path to the YOLO11 .pt checkpoint used by the yolov11 export group "
            "(default: <repo_root>/models/Fire_Smoke.pt)."
        ),
    )
    parser.add_argument(
        "--skip_if_exist",
        action="store_true",
        help="Skip export for a model group if its target files already exist in the Triton repo."
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "fp8", "int8", "int16"],
        default="fp16",
        help="TensorRT engine precision for all models (default: fp16).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast TensorRT build mode (lower optimization/timing iterations).",
    )
    return parser.parse_args()


def any_targets_exist(targets: list[Path]) -> bool:
    """Return True if any of the target files exist."""
    return any(p.exists() for p in targets)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = set(args.models)

    print(f"\n{'='*64}")
    print(f"  Triton Export — groups: {sorted(selected)}")
    print(f"  Device : cuda:{args.device}")
    print(f"  Fast   : {args.fast}")
    print(f"  Outputs: {args.output_dir}")
    print(f"  Repo   : {args.triton_repo}")
    print(f"{'='*64}")

    errors: list[str] = []

    def _attempt(label: str, fn) -> None:
        try:
            fn()
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            print(f"\n  [ERROR] {label} failed: {exc}")

    if "anpr" in selected:
        _attempt(
            "anpr",
            lambda: export_anpr(
                args.output_dir,
                args.triton_repo,
                args.device,
                args.pp_det_onnx,
                args.skip_if_exist,
                precision=args.precision,
                fast=args.fast,
            ),
        )

    if "dfine" in selected:
        _attempt(
            "dfine",
            lambda: export_dfine(
                args.output_dir,
                args.triton_repo,
                args.device,
                args.skip_if_exist,
                precision=args.precision,
                fast=args.fast,
            ),
        )

    if "owl" in selected:
        _attempt(
            "owl",
            lambda: export_owl(
                args.output_dir,
                args.triton_repo,
                args.device,
                args.skip_if_exist,
                precision=args.precision,
                fast=args.fast,
            ),
        )

    if "siglip" in selected:
        _attempt(
            "siglip",
            lambda: export_siglip(
                args.triton_repo,
                args.device,
                args.skip_if_exist,
                precision=args.precision,
                fast=args.fast,
            ),
        )

    if "videomae" in selected:
        _attempt(
            "videomae",
            lambda: export_videomae(
                args.output_dir,
                args.triton_repo,
                args.device,
                args.skip_if_exist,
                precision=args.precision,
                fast=args.fast,
            ),
        )

    if "yolov11" in selected:
        _attempt(
            "yolov11",
            lambda: export_yolov11(
                args.output_dir,
                args.triton_repo,
                args.device,
                args.yolo_pt,
                skip_if_exist=args.skip_if_exist,
                precision=args.precision,
                fast=args.fast,
            ),
        )

    # ── summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*64}")
    if errors:
        print(f"  Export finished with {len(errors)} error(s):")
        for e in errors:
            print(f"    • {e}")
    else:
        print("  All exports completed successfully.")

    if "owl" in selected:
        print()
        print("  NOTE — owl:")
        print("    owl is an ensemble model.")
        print("    The exported TensorRT engine is deployed to:")
        print("    model_repository/owlv2_step=2_detection/1/owlv2_dynamic_prompts_fp16.trt")
        print("    model_repository/owl/1/ does not contain an engine file.")

    if "yolov11" in selected:
        print()
        print("  NOTE — yolov11:")
        print("    The engine is always deployed as Fire_Smoke.trt regardless of the")
        print("    input checkpoint name, to match the Triton config's")
        print("    default_model_filename: Fire_Smoke.trt in yolofd_step=2_detection.")
        print("    To use a different checkpoint pass: --yolo_pt /path/to/model.pt")

    print(f"{'='*64}\n")

    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()

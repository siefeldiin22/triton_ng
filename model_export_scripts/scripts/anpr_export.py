"""
ANPR TRT Export Orchestrator
=============================
Delegates to the five individual per-model export scripts.

Models covered
--------------
1. iwpod         – licence-plate localiser  → iwpod_bs16_480x640.engine
2. pp_det        – PaddleOCR plate detector → pp_det_b16.trt
3. trocr_encoder – ViT image encoder        → trocr_encoder_b32_fp16.engine
4. trocr_decoder_init – first decode step   → decoder_init_b32_fp16.engine
5. trocr_decoder_step – subsequent steps    → decoder_step_b32_fp16.engine

Usage
-----
    # All five engines (pp_det ONNX will be auto-downloaded if possible):
    python anpr_export.py

    # Only TrOCR engines (downloads microsoft/trocr-base-printed automatically):
    python anpr_export.py --models trocr

    # IWPOD only (downloads IWPOD-NET weights from GitHub automatically):
    python anpr_export.py --models iwpod

    # pp_det from a local ONNX:
    python anpr_export.py --models pp_det --pp_det_onnx ./onnx_out/inference.onnx

Output layout
-------------
    exported_models/
        iwpod/   iwpod_bs16_480x640.engine   (+ .onnx, weights/, .log)
        pp_det/  pp_det_b16.trt              (+ .onnx, .log)
        trocr/   trocr_encoder_b32_fp16.engine
                 decoder_init_b32_fp16.engine
                 decoder_step_b32_fp16.engine  (+ .onnx, hf_cache/, .log)

Copy targets for Triton
-----------------------
    iwpod/iwpod_bs16_480x640.engine        → model_repository/iwpod_trt/1/
    pp_det/pp_det_b16.trt                  → model_repository/pp_det_trt/1/
    trocr/trocr_encoder_b32_fp16.engine    → model_repository/TrOCR/
    trocr/decoder_init_b32_fp16.engine     → model_repository/TrOCR/
    trocr/decoder_step_b32_fp16.engine     → model_repository/TrOCR/
"""

from __future__ import annotations

import argparse
import sys
import subprocess
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent.resolve()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(script: Path, extra_args: list[str]) -> None:
    """Run *script* with *extra_args* as a subprocess; raise on failure."""
    cmd = [sys.executable, str(script)] + extra_args
    print(f"\n{'='*64}")
    print(f"  Running: {script.name}")
    print(f"{'='*64}")
    # Don't capture output for long-running processes to avoid buffering issues
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd)


def _rename_trt_to_engine(path: Path) -> Path:
    """
    Backward-compatibility helper.
    If a script still emitted <path>.trt, rename it to <path>.engine.
    Newer scripts already emit .engine directly, in which case this is a no-op.
    """
    trt_file = path.with_suffix(".trt")
    eng_file = path.with_suffix(".engine")
    if trt_file.exists() and not eng_file.exists():
        trt_file.rename(eng_file)
        print(f"  Renamed: {trt_file.name} → {eng_file.name}")
    return eng_file


def _download_pp_det_onnx(target_path: Path) -> Path:
    """
    Try to discover and download a PP-OCRv5 detector ONNX from Hugging Face.
    """
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except Exception as exc:
        raise RuntimeError(
            "Auto-download for pp_det requires huggingface_hub. "
            "Install it or pass --pp_det_onnx explicitly."
        ) from exc

    seed_candidates = [
        "PaddlePaddle/PP-OCRV5_server_det_safetensors",
        "PaddlePaddle/PP-OCRv5_server_det",
        "PaddlePaddle/PP-OCRv5_server_det_infer",
    ]
    api = HfApi()

    # Expand candidate list by searching public HF models for PP-OCRv5 det repos.
    dynamic_candidates: list[str] = []
    for term in ("pp-ocrv5", "ppocrv5", "pp-ocr", "paddleocr"):
        try:
            found = api.list_models(search=term, limit=200)
        except Exception:
            continue
        for model in found:
            model_id = getattr(model, "id", None)
            if model_id:
                low = model_id.lower()
                if "det" in low and ("ocr" in low or "pp" in low):
                    dynamic_candidates.append(model_id)

    # Preserve order while deduplicating.
    seen: set[str] = set()
    candidates: list[str] = []
    for rid in [*seed_candidates, *dynamic_candidates]:
        if rid not in seen:
            seen.add(rid)
            candidates.append(rid)

    def _rank(file_name: str) -> tuple[int, int, str]:
        base = file_name.lower()
        score = 0
        if "det" in base:
            score += 4
        if "ocr" in base:
            score += 2
        if "infer" in base or "inference" in base:
            score += 2
        # Prefer short canonical names like inference.onnx
        return (-score, len(base), base)

    for repo_id in candidates:
        try:
            repo_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
        except Exception:
            continue

        onnx_files = [
            f for f in repo_files
            if f.lower().endswith(".onnx") and any(k in f.lower() for k in ("det", "ocr", "infer", "inference"))
        ]
        if not onnx_files:
            continue

        onnx_files.sort(key=_rank)
        selected = onnx_files[0]
        print(f"  Auto-downloading pp_det ONNX from {repo_id}: {selected}")

        downloaded = hf_hub_download(repo_id=repo_id, filename=selected, repo_type="model")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(Path(downloaded).read_bytes())
        print(f"  Saved pp_det ONNX to: {target_path}")
        return target_path

    raise RuntimeError(
        "Could not auto-download a pp_det ONNX from known Hugging Face repos. "
        "Pass --pp_det_onnx /path/to/your/pp_det.onnx explicitly."
    )


# ---------------------------------------------------------------------------
# Per-model export wrappers
# ---------------------------------------------------------------------------

def export_iwpod(output_dir: Path, device: int, precision: str = "fp16", fast: bool = False) -> None:
    sub_dir = output_dir / "iwpod"
    max_batch = "8" if fast else "16"
    max_h = "480" if fast else "640"
    max_w = "640"
    workspace_mb = "256" if fast else "512"

    extra = [
        "--actions", "export",
        "--export_dir", str(sub_dir),
        "--model_name", "iwpod_bs16_480x640",
        "--max_batch", max_batch,
        "--opt_h", "480",
        "--opt_w", "640",
        "--max_h", max_h,
        "--max_w", max_w,
        "--trt_workspace_mb", workspace_mb,
        "--trt_builder_opt_level", "0" if fast else "2",
        "--device", str(device),
        "--precision", precision,
    ]
    if fast:
        extra.append("--fast")

    try:
        _run(SCRIPT_DIR / "iwpod_export.py", extra)
    except subprocess.CalledProcessError:
        if not (fast and precision == "fp8"):
            raise

        # IWPOD is often the first and most memory-sensitive engine in the ANPR chain.
        # On FP8 OOM/failure, retry with a smaller profile and FP16 to keep the pipeline moving.
        print("  [WARN] IWPOD FP8 fast export failed; retrying with low-memory FP16 fallback profile.")
        retry = [
            "--actions", "export",
            "--export_dir", str(sub_dir),
            "--model_name", "iwpod_bs16_480x640",
            "--max_batch", "1",
            "--opt_h", "320",
            "--opt_w", "320",
            "--max_h", "480",
            "--max_w", "640",
            "--trt_workspace_mb", "128",
            "--trt_builder_opt_level", "0",
            "--device", str(device),
            "--precision", "fp16",
            "--fast",
        ]
        _run(SCRIPT_DIR / "iwpod_export.py", retry)

    # Keep compatibility if older exporter wrote .trt
    _rename_trt_to_engine(sub_dir / "iwpod_bs16_480x640")


def export_pp_det(
    output_dir: Path,
    device: int,
    onnx_path: str | None,
    precision: str = "fp16",
    fast: bool = False,
) -> None:
    sub_dir = output_dir / "pp_det"
    resolved_onnx: Path | None = Path(onnx_path).expanduser().resolve() if onnx_path else None

    if resolved_onnx is None:
        # Auto-download path for users who do not have a local pp_det ONNX.
        resolved_onnx = _download_pp_det_onnx(sub_dir / "pp_det_b16.onnx")

    extra = ["--onnx_path", str(resolved_onnx)]
    cmd = [
        "--actions", "export",
        "--export_dir", str(sub_dir),
        "--model_name", "pp_det_b16",
        "--device", str(device),
        "--precision", precision,
        *extra,
    ]
    if fast:
        cmd.append("--fast")
    _run(SCRIPT_DIR / "ppocrv5_det_export.py", cmd)
    # pp_det Triton config expects pp_det_b16.trt


def export_trocr(output_dir: Path, device: int, precision: str = "fp16", fast: bool = False) -> None:
    sub_dir = output_dir / "trocr"

    # --- encoder ---
    cmd = [
        "--actions", "export",
        "--export_dir", str(sub_dir),
        "--model_name", "trocr_encoder_b32_fp16",
        "--max_batch", "32",
        "--device", str(device),
        "--precision", precision,
    ]
    if fast:
        cmd.append("--fast")
    _run(SCRIPT_DIR / "trocr_encoder_export.py", cmd)
    _rename_trt_to_engine(sub_dir / "trocr_encoder_b32_fp16")

    # --- decoder init ---
    cmd = [
        "--actions", "export",
        "--export_dir", str(sub_dir),
        "--model_name", "decoder_init_b32_fp16",
        "--max_batch", "32",
        "--device", str(device),
        "--precision", precision,
    ]
    if fast:
        cmd.append("--fast")
    _run(SCRIPT_DIR / "trocr_decoder_init_export.py", cmd)
    _rename_trt_to_engine(sub_dir / "decoder_init_b32_fp16")

    # --- decoder step ---
    cmd = [
        "--actions", "export",
        "--export_dir", str(sub_dir),
        "--model_name", "decoder_step_b32_fp16",
        "--max_batch", "32",
        "--device", str(device),
        "--precision", precision,
    ]
    if fast:
        cmd.append("--fast")
    _run(SCRIPT_DIR / "trocr_decoder_step_export.py", cmd)
    _rename_trt_to_engine(sub_dir / "decoder_step_b32_fp16")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ALL_MODELS = ["iwpod", "pp_det", "trocr"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate TRT export for all ANPR models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=ALL_MODELS,
        help="Which model groups to export (default: all).",
    )
    parser.add_argument("--device", type=int, default=0, help="CUDA device index.")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=SCRIPT_DIR / "exported_models",
        help="Root output directory (sub-dirs per model are created automatically).",
    )
    parser.add_argument(
        "--pp_det_onnx",
        type=str,
        default=None,
        help=(
            "Path to the pp_det ONNX file.  Required when --models includes pp_det, "
            "because paddle2onnx export is disabled on non-Paddle environments."
        ),
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "fp8", "int8", "int16"],
        default="fp16",
        help="TensorRT engine precision for all ANPR models (default: fp16).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast TensorRT build mode (lower optimization/timing iterations).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = set(args.models)

    if "iwpod" in selected:
        export_iwpod(args.output_dir, args.device, args.precision, fast=args.fast)

    if "pp_det" in selected:
        export_pp_det(args.output_dir, args.device, args.pp_det_onnx, args.precision, fast=args.fast)

    if "trocr" in selected:
        export_trocr(args.output_dir, args.device, args.precision, fast=args.fast)

    # ── copy guidance ────────────────────────────────────────────────────────
    out = args.output_dir
    print(f"\n{'='*64}")
    print("  All requested exports complete.")
    print(f"  Output root: {out}")
    print(f"\n  Copy targets for Triton:")
    print(f"    {out}/iwpod/iwpod_bs16_480x640.engine  →  model_repository/iwpod_trt/1/")
    print(f"    {out}/pp_det/pp_det_b16.trt            →  model_repository/pp_det_trt/1/")
    print(f"    {out}/trocr/trocr_encoder_b32_fp16.engine  →  model_repository/TrOCR/")
    print(f"    {out}/trocr/decoder_init_b32_fp16.engine   →  model_repository/TrOCR/")
    print(f"    {out}/trocr/decoder_step_b32_fp16.engine   →  model_repository/TrOCR/")
    print(f"{'='*64}")


if __name__ == "__main__":
    main()

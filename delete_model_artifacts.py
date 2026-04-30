#!/usr/bin/env python3
"""Delete model artifact files (.trt, .engine, .onnx) from a repository.

Usage examples:
  python delete_model_artifacts.py
  python delete_model_artifacts.py --repo c:/Users/siefe/triton_ng
  python delete_model_artifacts.py --execute
  python delete_model_artifacts.py --execute --yes
"""

from __future__ import annotations

import argparse
from pathlib import Path

TARGET_EXTENSIONS = {".trt", ".engine", ".onnx"}
SKIP_DIRS = {".git", "__pycache__"}


def find_target_files(repo: Path) -> list[Path]:
    matches: list[Path] = []
    for path in repo.rglob("*"):
        if not path.is_file():
            continue

        # Skip paths under known non-repo-interest folders.
        if any(part in SKIP_DIRS for part in path.parts):
            continue

        if path.suffix.lower() in TARGET_EXTENSIONS:
            matches.append(path)

    return sorted(matches)


def format_size(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Find and delete .trt/.engine/.onnx files in a repository.",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Repository root to scan (default: script directory).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete files. Without this flag, script runs in dry-run mode.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirmation when --execute is used.",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    if not repo.exists() or not repo.is_dir():
        print(f"[ERROR] Invalid repository path: {repo}")
        return 2

    targets = find_target_files(repo)
    total_size = sum(p.stat().st_size for p in targets)

    print(f"Repository: {repo}")
    print(f"Found {len(targets)} target files, total size: {format_size(total_size)}")

    if not targets:
        print("Nothing to delete.")
        return 0

    for path in targets:
        print(path)

    if not args.execute:
        print("\nDry-run only. Re-run with --execute to delete these files.")
        return 0

    if not args.yes:
        answer = input("\nType 'delete' to confirm removal: ").strip().lower()
        if answer != "delete":
            print("Cancelled. No files were deleted.")
            return 1

    deleted = 0
    failed = 0
    for path in targets:
        try:
            path.unlink()
            deleted += 1
        except Exception as exc:
            failed += 1
            print(f"[ERROR] Failed to delete {path}: {exc}")

    print(f"\nDeleted: {deleted}")
    print(f"Failed : {failed}")
    return 0 if failed == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())

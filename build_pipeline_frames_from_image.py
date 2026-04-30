#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception:
    cv2 = None

from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create model_analyzer raw frames tensor from a single image"
    )
    parser.add_argument("--image", required=True, help="Path to source image")
    parser.add_argument("--out", required=True, help="Path to output raw tensor file")
    parser.add_argument("--frames", type=int, default=16, help="Temporal length T")
    parser.add_argument("--height", type=int, default=480, help="Output frame height")
    parser.add_argument("--width", type=int, default=640, help="Output frame width")
    parser.add_argument(
        "--keep-bgr",
        action="store_true",
        help="Keep OpenCV BGR channel order (default converts to RGB)",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="Write backup next to output as <out>.bak before replacing",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    out_path = Path(args.out)

    if cv2 is not None:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        resized = cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
        if not args.keep_bgr:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    else:
        pil = Image.open(image_path).convert("RGB").resize((args.width, args.height), Image.BILINEAR)
        resized = np.asarray(pil, dtype=np.uint8)

    tensor = np.repeat(resized[None, ...], args.frames, axis=0).astype(np.uint8, copy=False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.backup and out_path.exists():
        # Write backup next to the script, not in the input dir, to avoid
        # perf_analyzer treating it as a model input.
        bak_path = Path(__file__).parent / (out_path.name + ".bak")
        shutil.copy2(out_path, bak_path)
        print(f"backup: {bak_path}")

    out_path.write_bytes(tensor.tobytes(order="C"))

    expected = args.frames * args.height * args.width * 3
    written = out_path.stat().st_size
    print(f"wrote: {out_path}")
    print(f"shape: ({args.frames}, {args.height}, {args.width}, 3), dtype=uint8")
    print(f"bytes: {written}")
    if written != expected:
        raise RuntimeError(f"Size mismatch: expected {expected}, got {written}")


if __name__ == "__main__":
    main()

"""Shared image helpers used across all models: PIL ↔ numpy RGB conversion utilities."""

import numpy as np
from PIL import Image
import cv2

from typing import Any, Tuple, Optional


def _valid_xyxy(x0: int, y0: int, x1: int, y1: int, min_size: int = 2) -> bool:
    return (x1 - x0) >= min_size and (y1 - y0) >= min_size


def _crop_car(
    frame_u8: np.ndarray, car_xyxy: np.ndarray
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int], Tuple[int, int]]:
    """
    Helper:
      - crops a car from the full frame using xyxy (frame coords)
      - returns (crop, clipped_car_xyxy, offset_xy=(x0,y0))
    """
    h, w = frame_u8.shape[:2]
    x0, y0, x1, y1 = map(int, car_xyxy.reshape(-1)[:4])
    x0, y0, x1, y1 = _clip_xyxy(x0, y0, x1, y1, w, h)

    if not _valid_xyxy(x0, y0, x1, y1):
        return None, (x0, y0, x1, y1), (x0, y0)

    crop = frame_u8[y0:y1, x0:x1].copy()  # copy => safe/contiguous for downstream
    return crop, (x0, y0, x1, y1), (x0, y0)


def _clip_xyxy(
    x0: int, y0: int, x1: int, y1: int, w: int, h: int
) -> Tuple[int, int, int, int]:
    x0 = max(0, min(int(x0), w - 1))
    y0 = max(0, min(int(y0), h - 1))
    x1 = max(0, min(int(x1), w))
    y1 = max(0, min(int(y1), h))
    return x0, y0, x1, y1


def _project_bbox_from_crop_to_frame(
    plate_bbox_in_crop: Tuple[int, int, int, int],
    crop_offset_xy: Tuple[int, int],
    frame_w: int,
    frame_h: int,
) -> Tuple[int, int, int, int]:
    """
    Helper:
      - plate bbox is in CAR-CROP coords (xyxy)
      - add crop offset to project into FRAME coords
    """
    ox, oy = crop_offset_xy
    px0, py0, px1, py1 = map(int, plate_bbox_in_crop)

    fx0 = ox + px0
    fy0 = oy + py0
    fx1 = ox + px1
    fy1 = oy + py1

    fx0, fy0, fx1, fy1 = _clip_xyxy(fx0, fy0, fx1, fy1, frame_w, frame_h)
    return fx0, fy0, fx1, fy1


def to_rgb_u8(image: Any) -> np.ndarray:
    """
    Convert input image (path | PIL.Image | numpy array) to RGB uint8 HWC.

    Accepted inputs:
      - str / Path-like: image file path
      - PIL.Image.Image
      - numpy.ndarray:
          * HWC (H,W,3) assumed RGB or BGR (we auto-detect common cases)
          * HW (H,W) grayscale -> expanded to RGB
          * values can be uint8 or float (0..1 or 0..255)

    Returns:
      np.ndarray uint8 with shape (H, W, 3) in RGB order.
    """
    # 1) Load -> PIL if path
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        img = Image.open(image)  # type: ignore[arg-type]
        img = img.convert("RGB")
        return np.asarray(img, dtype=np.uint8)

    # 2) PIL -> np
    if isinstance(image, Image.Image):
        img = image.convert("RGB")
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    # 3) numpy -> normalize
    if isinstance(image, np.ndarray):
        arr = image

        # grayscale -> RGB
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)

        # CHW -> HWC (common if someone passes torch-like numpy)
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))

        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"Expected image with shape (H,W,3) after normalization, got {arr.shape}"
            )

        # dtype handling
        if arr.dtype == np.uint8:
            out = arr
        else:
            a = arr.astype(np.float32, copy=False)
            # if looks like 0..1 float, scale up
            if a.max() <= 1.5:
                a = a * 255.0
            out = np.clip(a, 0, 255).astype(np.uint8)

        # We cannot reliably detect RGB vs BGR without metadata.
        # IMPORTANT: In this project we enforce that numpy inputs should be RGB.
        return out

    raise TypeError(f"Unsupported image type: {type(image)}")


def np_to_pil_rgb(arr: np.ndarray) -> Image.Image:
    """numpy array (H, W, 3) -> PIL RGB Image."""
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def ensure_rgb(img: Image.Image) -> Image.Image:
    """Ensure PIL image is RGB."""
    return img.convert("RGB")


def to_pil_rgb(x):
    """Accepts: path(str/Path), PIL.Image, numpy array (HWC/HW) -> returns PIL RGB."""
    from pathlib import Path
    import numpy as np
    from PIL import Image

    if isinstance(x, Image.Image):
        return x.convert("RGB")

    if isinstance(x, (str, Path)):
        return Image.open(x).convert("RGB")

    if isinstance(x, np.ndarray):
        if x.ndim == 2:
            return Image.fromarray(x).convert("RGB")
        if x.ndim == 3:
            if x.dtype != np.uint8:
                x = np.clip(x, 0, 255).astype(np.uint8)
            return Image.fromarray(x).convert("RGB")

    raise TypeError(f"Unsupported image input type: {type(x)}")


def resize_scale_rgb_u8(img_rgb_u8: np.ndarray, *, fx: float, fy: float) -> np.ndarray:
    """
    Scale-resize RGB uint8 HWC image using Lanczos4 (high-quality upscale).
    """
    if img_rgb_u8.dtype != np.uint8:
        raise ValueError("resize_scale_rgb_u8 expects uint8 image.")
    if img_rgb_u8.ndim != 3 or img_rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected RGB HWC, got {img_rgb_u8.shape}")
    if fx <= 0 or fy <= 0:
        raise ValueError("fx and fy must be > 0")

    out = cv2.resize(
        img_rgb_u8, None, fx=float(fx), fy=float(fy), interpolation=cv2.INTER_LANCZOS4
    )
    return out


def im2single_rgb(rgb_u8: np.ndarray, out_hwc: bool = True) -> np.ndarray:
    """
    uint8 RGB -> float32 RGB in [0..1]
    Supports output layout:
      - out_hwc=True  : HWC
      - out_hwc=False : CHW
    """
    if rgb_u8.dtype != np.uint8:
        raise TypeError("im2single_rgb expects uint8 input")

    if rgb_u8.ndim != 3 or rgb_u8.shape[-1] != 3:
        raise ValueError(
            f"im2single_rgb expects HWC RGB input with shape (H,W,3), got {rgb_u8.shape}"
        )

    x = rgb_u8.astype(np.float32) / 255.0  # already float32

    if out_hwc:
        return x  # HWC
    else:
        return np.transpose(x, (2, 0, 1))  # CHW

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from anpr_lib.utils.boxes import crop_poly_bbox_rgb_u8
from anpr_lib.utils.image import to_rgb_u8


# ---------------------------------------------------------------------------
# Module-level singleton — one ONNX-RT CUDA session shared across all worker
# instances.  ONNX Runtime sessions are thread-safe for concurrent run()
# calls, so this is safe even with many simultaneous anpr_pipeline workers.
# ---------------------------------------------------------------------------
_recognizer_lock = threading.Lock()
_recognizer_cache: dict = {}   # key: model_name → LicensePlateRecognizer


def _is_plate_config_none_error(exc: Exception) -> bool:
    msg = str(exc)
    return "PlateConfig() argument after ** must be a mapping, not NoneType" in msg


def _get_or_create_recognizer(model_name: str, fcfg: dict):
    """Return the shared recognizer for model_name, creating it if needed."""
    if model_name in _recognizer_cache:
        return _recognizer_cache[model_name]

    with _recognizer_lock:
        # Double-checked locking
        if model_name in _recognizer_cache:
            return _recognizer_cache[model_name]

        try:
            from fast_plate_ocr import LicensePlateRecognizer
            from fast_plate_ocr.inference.hub import download_model
        except Exception as e:
            raise RuntimeError(
                "fast-plate-ocr is not installed. Install it in the Triton container "
                "(e.g. pip install fast-plate-ocr)"
            ) from e

        model_path = model_name.strip()
        if model_path.endswith(".onnx"):
            plate_cfg = fcfg.get("plate_config_path")
            if plate_cfg:
                recognizer = LicensePlateRecognizer(
                    onnx_model_path=model_path,
                    plate_config_path=str(plate_cfg),
                )
            else:
                raise RuntimeError(
                    "fast_plate_ocr ONNX mode requires 'plate_config_path' in anpr.yaml"
                )
        else:
            try:
                recognizer = LicensePlateRecognizer(model_path)
            except TypeError as e:
                if not _is_plate_config_none_error(e):
                    raise
                resolved_model_path, resolved_plate_cfg = download_model(model_path)
                recognizer = LicensePlateRecognizer(
                    onnx_model_path=str(resolved_model_path),
                    plate_config_path=str(resolved_plate_cfg),
                )

        # Warmup once at creation time
        try:
            dummy = np.zeros((48, 144, 3), dtype=np.uint8)
            recognizer.run([dummy], return_confidence=True)
        except Exception:
            pass

        _recognizer_cache[model_name] = recognizer
        return recognizer


class FastPlateOCRStage:
    """FastPlateOCR-backed OCR stage.

    Output shape matches TrOCR stage API for compatibility:
      texts_pp:  [P][K_i][num_beams]
      scores_pp: [P][K_i][num_beams]

    The underlying ONNX-RT CUDA session is shared across all worker instances
    via a module-level singleton, so only one cuBLAS handle is allocated
    regardless of how many anpr_pipeline instances are loaded.
    """

    def __init__(self, cfg: Dict[str, Any], bls=None):
        self.cfg = cfg
        self.crop_pad = int(cfg.get("anpr", {}).get("crop_pad", 2))

        fcfg = cfg.get("fast_plate_ocr", {})
        self.model_name = str(fcfg.get("model_name", "cct-s-v2-global-model"))
        self.num_beams = int(fcfg.get("num_beams", 1))

        self.recognizer = _get_or_create_recognizer(self.model_name, fcfg)

    def _is_full_plate_poly(self, poly) -> bool:
        return isinstance(poly, np.ndarray)

    @staticmethod
    def _extract_text_score(pred: Any) -> Tuple[str, float]:
        # API can return str or rich prediction objects depending on args/version.
        if isinstance(pred, str):
            return pred, 1.0

        text = ""
        score = 1.0

        for attr in ("plate", "text", "prediction"):
            if hasattr(pred, attr):
                v = getattr(pred, attr)
                if v is not None:
                    text = str(v)
                    break

        for attr in ("confidence", "avg_confidence", "score", "prob"):
            if hasattr(pred, attr):
                try:
                    score = float(getattr(pred, attr))
                    break
                except Exception:
                    pass

        return text, float(max(0.0, min(1.0, score)))

    def _run_crops(self, crops_rgb_u8: List[np.ndarray]) -> Tuple[List[str], List[float]]:
        if not crops_rgb_u8:
            return [], []

        preds = self.recognizer.run(crops_rgb_u8, return_confidence=True)

        texts: List[str] = []
        scores: List[float] = []
        for p in preds:
            t, s = self._extract_text_score(p)
            texts.append(t)
            scores.append(s)
        return texts, scores

    def run_batch_plates(
        self,
        plates_rgb_u8: Sequence[np.ndarray],
        polys_per_plate: Sequence[Sequence[Sequence[Sequence[int]]]],
        *,
        crop_batch: Optional[int] = None,
    ) -> Tuple[List[List[List[str]]], List[List[List[float]]]]:
        P = len(plates_rgb_u8)
        if P == 0:
            return [], []
        if len(polys_per_plate) != P:
            raise ValueError(
                f"len(polys_per_plate)={len(polys_per_plate)} must equal len(plates_rgb_u8)={P}"
            )

        if crop_batch is None:
            crop_batch = int(self.cfg.get("fast_plate_ocr", {}).get("crop_batch", 64))
        if crop_batch <= 0:
            crop_batch = 10**9

        B = max(1, self.num_beams)

        texts_pp: List[List[List[str]]] = []
        scores_pp: List[List[List[float]]] = []

        flat_crops: List[np.ndarray] = []
        flat_map: List[Tuple[int, int]] = []

        for pi in range(P):
            plate = plates_rgb_u8[pi]
            polys = list(polys_per_plate[pi]) if polys_per_plate[pi] is not None else []

            if plate is None or getattr(plate, "size", 0) == 0:
                texts_pp.append([])
                scores_pp.append([])
                continue

            plate = to_rgb_u8(plate)

            texts_i: List[List[str]] = [[""] * B for _ in range(len(polys))]
            scores_i: List[List[float]] = [[0.0] * B for _ in range(len(polys))]
            texts_pp.append(texts_i)
            scores_pp.append(scores_i)

            for pj, poly in enumerate(polys):
                if self._is_full_plate_poly(poly):
                    crop = plate
                else:
                    crop = crop_poly_bbox_rgb_u8(plate, poly, pad=self.crop_pad)

                if crop is None or getattr(crop, "size", 0) == 0:
                    continue
                if crop.shape[0] < 2 or crop.shape[1] < 2:
                    continue

                flat_crops.append(to_rgb_u8(crop))
                flat_map.append((pi, pj))

        N = len(flat_crops)
        if N == 0:
            return texts_pp, scores_pp

        for start in range(0, N, crop_batch):
            end = min(N, start + crop_batch)
            crops_chunk = flat_crops[start:end]
            map_chunk = flat_map[start:end]

            texts, scores = self._run_crops(crops_chunk)
            for j, (pi, pj) in enumerate(map_chunk):
                t = texts[j] if j < len(texts) else ""
                s = scores[j] if j < len(scores) else 0.0
                texts_pp[pi][pj] = [t] * B
                scores_pp[pi][pj] = [float(s)] * B

        return texts_pp, scores_pp

    def run(
        self,
        plate_rgb_u8: np.ndarray,
        polys: Sequence[Sequence[Sequence[int]]],
    ) -> Tuple[List[List[str]], List[List[float]]]:
        texts_pp, scores_pp = self.run_batch_plates([plate_rgb_u8], [polys])
        if not texts_pp:
            return [], []
        return texts_pp[0], scores_pp[0]

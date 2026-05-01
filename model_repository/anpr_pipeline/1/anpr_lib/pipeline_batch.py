from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import triton_python_backend_utils as pb_utils

from anpr_lib.bls import BLSRunner
from anpr_lib.stages.iwpod_stage_batch import IwpodStage
from anpr_lib.stages.ppdet_stage_batch import PPDetStage
from anpr_lib.stages.trocr_stage_batch import TrOCRStage
from anpr_lib.stages.fast_plate_ocr_stage_batch import FastPlateOCRStage
from anpr_lib.stages.postprocess_stage_batch import PostProcessStage

from anpr_lib.utils.image import _clip_xyxy, _project_bbox_from_crop_to_frame, _crop_car

import time


# -------------------------------------------------------------------
# Helper: string packing for TYPE_STRING output dims: [-1]
# -------------------------------------------------------------------
def _pack_str_list(strs: List[str]) -> np.ndarray:
    """
    Helper: Pack a list[str] to Triton TYPE_STRING numpy array (dtype=object of bytes).
    Output shape: (B,)
    """
    if not strs:
        return np.empty((0,), dtype=object)
    arr = np.empty((len(strs),), dtype=object)
    for i, s in enumerate(strs):
        if s is None:
            s = ""
        arr[i] = str(s).encode("utf-8")
    return arr


# -------------------------------------------------------------------
# Helper: bbox utilities + cropping + projection
# -------------------------------------------------------------------


def _full_plate_poly(plate_w: int, plate_h: int) -> List[List[int]]:
    """
    Helper: fallback poly when PPDET returns no text boxes.
    quad in plate coords: [[x,y] * 4]
    """
    return [[0, 0], [plate_w - 1, 0], [plate_w - 1, plate_h - 1], [0, plate_h - 1]]


# TODO:
# TEMP FUNCTION
# def print_timing_stats(times, unit="ms"):
#     if not times:
#         # print("No timings provided.")
#         return

#     a = np.asarray(times, dtype=float)

#     stats = {
#         "count": a.size,
#         "avg": float(a.mean()),
#         "median": float(np.median(a)),
#         "p90": float(np.percentile(a, 90)),
#         "p95": float(np.percentile(a, 95)),
#         "min": float(a.min()),
#         "max": float(a.max()),
#     }

#     suf = f" {unit}".rstrip()
#     print(
#         f"count={stats['count']}\n"
#         f"avg={stats['avg']:.6f}{suf}\n"
#         f"median={stats['median']:.6f}{suf}\n"
#         f"p90={stats['p90']:.6f}{suf}\n"
#         f"p95={stats['p95']:.6f}{suf}\n"
#         f"min={stats['min']:.6f}{suf}\n"
#         f"max={stats['max']:.6f}{suf}"
#     )


class ANPRPipeline:
    def __init__(self, cfg: Dict, *, bls: Optional[BLSRunner] = None) -> None:
        self.cfg = cfg
        self.bls = bls or BLSRunner()

        models = (cfg or {}).get("models", {})
        self.m_iwpod = models.get("iwpod", "iwpod_trt")
        self.m_ppdet = models.get("ppdet", "pp_det")

        # stage objects
        self.stage_iwpod = IwpodStage(self.cfg, self.bls)
        self.stage_ppdet = PPDetStage(self.cfg, self.bls)

        ocr_backend = str((self.cfg or {}).get("app", {}).get("ocr_backend", "trocr")).lower()
        if ocr_backend in {"fast_plate_ocr", "fastplate", "fast_plate"}:
            self.stage_ocr = FastPlateOCRStage(self.cfg, self.bls)
        else:
            self.stage_ocr = TrOCRStage(self.cfg, self.bls)

        self.stage_post = PostProcessStage(self.cfg)

        self.cropping_t = []
        self.iwpod_t = []
        self.pp_det_t = []
        self.trocr_t = []
        self.plate_prep = []
        self.post_t = []
        self.total_t = []

    def execute(self, requests: List[pb_utils.InferenceRequest]) -> List[pb_utils.InferenceResponse]:
        responses: List[pb_utils.InferenceResponse] = []
        for req in requests:
            try:
                total = time.time()

                t_img = pb_utils.get_input_tensor_by_name(req, "IMAGE")
                if t_img is None:
                    raise ValueError("Missing input tensor: IMAGE")

                t_boxes = pb_utils.get_input_tensor_by_name(req, "CAR_BBOXES")
                if t_boxes is None:
                    raise ValueError("Missing input tensor: CAR_BBOXES")

                frame = t_img.as_numpy()
                if frame.ndim == 4 and frame.shape[0] == 1:
                    frame = frame[0]
                if frame.ndim != 3 or frame.shape[2] != 3:
                    raise ValueError(f"IMAGE must be HWC uint8 with 3 channels, got shape={frame.shape}")

                car_bboxes = t_boxes.as_numpy()
                if car_bboxes.ndim == 3 and car_bboxes.shape[0] == 1:
                    car_bboxes = car_bboxes[0]
                if car_bboxes.ndim != 2 or car_bboxes.shape[1] != 4:
                    raise ValueError(f"CAR_BBOXES must be [B,4], got shape={car_bboxes.shape}")

                B = int(car_bboxes.shape[0])
                Hf, Wf = frame.shape[:2]

                # Outputs aligned with car order
                plate_numbers: List[str] = [""] * B
                plate_codes: List[str] = [""] * B
                plate_bboxes = np.zeros((B, 4), dtype=np.int32)
                number_scores = np.zeros((B,), dtype=np.float32)
                code_scores = np.zeros((B,), dtype=np.float32)

                # 0) crop cars (aligned with CAR_BBOXES index)
                car_crops: List[Optional[np.ndarray]] = [None] * B
                car_offsets: List[Tuple[int, int]] = [(0, 0)] * B

                t1 = time.time()
                for i in range(B):
                    crop, _clipped_car_xyxy, offset_xy = _crop_car(frame, car_bboxes[i])
                    car_crops[i] = crop
                    car_offsets[i] = offset_xy
                e = (time.time() - t1) * 1000
                self.cropping_t.append(e)
                # -------------------- 1) IWPOD (BATCH over cars) --------------------
                # returns list aligned with car_crops order: len == B
                t1 = time.time()
                if hasattr(self.stage_iwpod, "run_batch"):
                    dets = self.stage_iwpod.run_batch(car_crops, model_name=self.m_iwpod)
                else:
                    dets = [
                        (self.stage_iwpod.run(c, model_name=self.m_iwpod) if c is not None else None) for c in car_crops
                    ]
                e = (time.time() - t1) * 1000
                self.iwpod_t.append(e)

                # Build plates list (compact) + mapping back to car index
                plates: List[np.ndarray] = []
                plate_to_car: List[int] = []

                t1 = time.time()
                # Also fill plate bbox output (projected to FRAME coords) in car order
                for car_i, det in enumerate(dets):
                    if det is None:
                        plate_bboxes[car_i] = np.array([0, 0, 1, 1], dtype=np.int32)
                        continue

                    plate_rgb = det["plate_rgb"]
                    plate_bbox_crop = det["bbox"]  # xyxy in CAR-CROP coords

                    fx0, fy0, fx1, fy1 = _project_bbox_from_crop_to_frame(plate_bbox_crop, car_offsets[car_i], Wf, Hf)
                    plate_bboxes[car_i] = np.array([fx0, fy0, fx1, fy1], dtype=np.int32)

                    plates.append(plate_rgb)
                    plate_to_car.append(car_i)

                e = (time.time() - t1) * 1000
                self.plate_prep.append(e)

                # If no plates detected: return empty strings/scores + bbox defaults
                if len(plates) == 0:
                    out_num = pb_utils.Tensor("PLATE_NUMBER", _pack_str_list(plate_numbers))
                    out_code = pb_utils.Tensor("PLATE_CODE", _pack_str_list(plate_codes))
                    out_bbox = pb_utils.Tensor("PLATE_BBOX", plate_bboxes.astype(np.int32))
                    out_ns = pb_utils.Tensor("NUMBER_SCORE", number_scores.astype(np.float32))
                    out_cs = pb_utils.Tensor("CODE_SCORE", code_scores.astype(np.float32))
                    responses.append(
                        pb_utils.InferenceResponse(output_tensors=[out_num, out_code, out_bbox, out_ns, out_cs])
                    )
                    continue

                t1 = time.time()
                # -------------------- 2) PP-DET (BATCH over plates) --------------------
                if hasattr(self.stage_ppdet, "run_batch"):
                    polys_pp = self.stage_ppdet.run_batch(plates, model_name=self.m_ppdet)  # len == P
                else:
                    polys_pp = [self.stage_ppdet.run(p, model_name=self.m_ppdet) for p in plates]
                e = (time.time() - t1) * 1000
                self.pp_det_t.append(e)

                # ensure at least 1 poly per plate (keeps TrOCR+post consistent)
                for j, polys in enumerate(polys_pp):
                    if not polys:
                        ph, pw = plates[j].shape[:2]
                        polys_pp[j] = [_full_plate_poly(pw, ph)]

                t1 = time.time()
                # -------------------- 3) OCR (BATCH over plates+polys) --------------------
                if hasattr(self.stage_ocr, "run_batch_plates"):
                    texts_pp, scores_pp = self.stage_ocr.run_batch_plates(plates, polys_pp)
                else:
                    # fallback: per-plate
                    texts_pp, scores_pp = [], []
                    for plate_img, polys in zip(plates, polys_pp):
                        t, s = self.stage_ocr.run(plate_img, polys)
                        texts_pp.append(t)
                        scores_pp.append(s)

                e = (time.time() - t1) * 1000
                self.trocr_t.append(e)

                t1 = time.time()
                # -------------------- 4) Postprocess (BATCH over plates) --------------------
                if hasattr(self.stage_post, "run_batch_plates"):
                    plate_outs = self.stage_post.run_batch_plates(texts_pp, scores_pp, polys_pp)  # len == P
                else:
                    plate_outs = [self.stage_post.run(t, s, p) for t, s, p in zip(texts_pp, scores_pp, polys_pp)]
                # -------------------- Scatter back to car order --------------------
                for j, car_i in enumerate(plate_to_car):
                    pn, pc, ns, cs = plate_outs[j]
                    plate_numbers[car_i] = pn or ""
                    plate_codes[car_i] = pc or ""
                    number_scores[car_i] = float(ns or 0.0)
                    code_scores[car_i] = float(cs or 0.0)

                e = (time.time() - t1) * 1000
                self.post_t.append(e)

                # Pack outputs
                out_num = pb_utils.Tensor("PLATE_NUMBER", _pack_str_list(plate_numbers))
                out_code = pb_utils.Tensor("PLATE_CODE", _pack_str_list(plate_codes))
                out_bbox = pb_utils.Tensor("PLATE_BBOX", plate_bboxes.astype(np.int32))
                out_ns = pb_utils.Tensor("NUMBER_SCORE", number_scores.astype(np.float32))
                out_cs = pb_utils.Tensor("CODE_SCORE", code_scores.astype(np.float32))

                responses.append(
                    pb_utils.InferenceResponse(output_tensors=[out_num, out_code, out_bbox, out_ns, out_cs])
                )
                end = (time.time() - total) * 1000
                self.total_t.append(end)
            except Exception as e:
                import traceback

                pb_utils.Logger.log_error(traceback.format_exc())
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(str(e))))

        # print("+++++ Cropping Stats:")
        # print_timing_stats(self.cropping_t)
        # print("-" * 60)
        # print("+++++ IWPOD Stats:")
        # print_timing_stats(self.iwpod_t)
        # print("-" * 60)
        # print("+++++ Plates Preparation Stats:")
        # print_timing_stats(self.plate_prep)
        # print("-" * 60)
        # print("+++++ PP_det Stats:")
        # print_timing_stats(self.pp_det_t)
        # print("-" * 60)
        # print("+++++ TrOCR Stats:")
        # print_timing_stats(self.trocr_t)
        # print("-" * 60)
        # print("+++++ Post-Process Stats:")
        # print_timing_stats(self.post_t)
        # print("-" * 60)
        # print("+++++ Total Stats:")
        # print_timing_stats(self.total_t)
        # print("=" * 60)
        return responses

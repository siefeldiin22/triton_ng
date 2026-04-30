# TODO: Enable Batch Inference
"""
anpr_lib/stages/ppdet_stage.py

PP-DET stage:
- preprocess plate image to model input (NCHW float32)
- BLS infer to `ppdet_trt`
- DB postprocess -> polys list[list[list[int]]]
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import cv2

from anpr_lib.bls import BLSRunner
from anpr_lib.utils.image import im2single_rgb, to_rgb_u8
import triton_python_backend_utils as pb_utils


class PPDetStage:
    def __init__(self, cfg: Dict[str, Any], bls: BLSRunner) -> None:
        self.cfg = cfg
        self.bls = bls

        # postprocess params
        self.thresh = float(cfg["ppdet"]["thresh"])
        self.box_thresh = float(cfg["ppdet"]["box_thresh"])
        self.unclip_ratio = float(cfg["ppdet"]["unclip_ratio"])

        # keep these in cfg (even if not used by the TRT engine) for future compatibility
        self.limit_side_len = int(cfg["ppdet"].get("limit_side_len", 960))
        self.limit_type = str(cfg["ppdet"].get("limit_type", "max"))

        # local DB postprocess (we will implement in anpr_lib/ppdet/db_postprocess.py)
        from anpr_lib.ppdet.db_postprocess import DBPostProcessConfig, DBPostProcess

        db_post_config = DBPostProcessConfig(
            thresh=self.thresh,
            box_thresh=self.box_thresh,
            unclip_ratio=self.unclip_ratio,
        )
        self.db_post = DBPostProcess(db_post_config)

    def _resize_and_pad(
        self, img_rgb_u8: np.ndarray, limit_side_len: int, limit_type: str
    ):
        h, w = img_rgb_u8.shape[:2]

        if limit_type == "max":
            scale = float(limit_side_len) / float(max(h, w))
        else:
            scale = float(limit_side_len) / float(min(h, w))

        scale = min(1.0, scale)
        nh = max(1, int(round(h * scale)))
        nw = max(1, int(round(w * scale)))

        resized = cv2.resize(img_rgb_u8, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pad_h = (32 - nh % 32) % 32
        pad_w = (32 - nw % 32) % 32

        if pad_h or pad_w:
            resized = np.pad(
                resized,
                ((0, pad_h), (0, pad_w), (0, 0)),
                mode="constant",
                constant_values=0,
            )

        ratio_h = nh / float(h)
        ratio_w = nw / float(w)
        return resized, ratio_h, ratio_w, nh, nw

    @staticmethod
    def _full_plate_poly(src_w: int, src_h: int) -> List[List[int]]:
        # quad covering the full plate in (x,y)
        return [[0, 0], [src_w - 1, 0], [src_w - 1, src_h - 1], [0, src_h - 1]]

    def run_batch(
        self, plates_rgb_u8: Sequence[np.ndarray], *, model_name: str
    ) -> List[List[List[List[int]]]]:
        """
        Batched PP-DET over multiple plates.
        Returns: list (len=Nb) of polys, each polys is list[poly4], poly4 is list[[x,y]...]
        """
        N = len(plates_rgb_u8)
        out_polys: List[List[List[List[int]]]] = [[] for _ in range(N)]
        if N == 0:
            return out_polys

        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

        xs = []
        metas: List[Tuple[int, int, float, float, int, int]] = (
            []
        )  # src_w,src_h, ratio_w,ratio_h, valid_w,valid_h

        for i, plate in enumerate(plates_rgb_u8):
            plate = to_rgb_u8(plate)
            src_h, src_w = plate.shape[:2]

            img_pad, ratio_h, ratio_w, valid_h, valid_w = self._resize_and_pad(
                plate,
                limit_side_len=int(self.cfg["ppdet"]["limit_side_len"]),
                limit_type=str(self.cfg["ppdet"]["limit_type"]),
            )
            x = img_pad.astype(np.float32) / 255.0
            x = (x - mean) / std
            x = np.transpose(x, (2, 0, 1)).astype(np.float32)  # [3,Hp,Wp]

            xs.append(x)
            metas.append((src_w, src_h, ratio_w, ratio_h, valid_w, valid_h))

        x_batch = np.stack(xs, axis=0)  # [B,3,Hp,Wp]

        try:
            out = self.bls.infer(
                model_name=model_name, inputs={"x": x_batch}, outputs=["fetch_name_0"]
            )
            pred = out["fetch_name_0"]
            if pred.ndim == 4:
                prob_maps = pred[:, 0, :, :]  # [B,Hp,Wp]
            elif pred.ndim == 3:
                prob_maps = pred  # [B,Hp,Wp]
            else:
                raise RuntimeError(f"Unexpected PP-DET output shape: {pred.shape}")

            for b in range(N):
                src_w, src_h, ratio_w, ratio_h, valid_w, valid_h = metas[b]
                polys = self.db_post(
                    prob_maps[b],
                    src_w=src_w,
                    src_h=src_h,
                    ratio_w=ratio_w,
                    ratio_h=ratio_h,
                    valid_w=valid_w,
                    valid_h=valid_h,
                )
                if not polys:
                    polys = [self._full_plate_poly(src_w, src_h)]
                out_polys[b] = polys

        except Exception:
            # fallback per-item (works before you rebuild engines for batching)
            for b in range(N):
                src_w, src_h, ratio_w, ratio_h, valid_w, valid_h = metas[b]
                xb = x_batch[b : b + 1]
                out = self.bls.infer(
                    model_name=model_name, inputs={"x": xb}, outputs=["fetch_name_0"]
                )
                pred = out["fetch_name_0"]
                pm = pred[0, 0] if pred.ndim == 4 else pred[0]
                polys = self.db_post(
                    pm,
                    src_w=src_w,
                    src_h=src_h,
                    ratio_w=ratio_w,
                    ratio_h=ratio_h,
                    valid_w=valid_w,
                    valid_h=valid_h,
                )
                if not polys:
                    polys = [self._full_plate_poly(src_w, src_h)]
                out_polys[b] = polys

        return out_polys

    def run(
        self, plate_rgb_u8: np.ndarray, *, model_name: str
    ) -> List[List[List[int]]]:
        return self.run_batch([plate_rgb_u8], model_name=model_name)[0]

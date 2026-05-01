from collections import defaultdict
from typing import Any, Dict, Optional, Tuple, List, Sequence

import numpy as np
import cv2

from anpr_lib.bls import BLSRunner
from anpr_lib.utils.image import to_rgb_u8, im2single_rgb, resize_scale_rgb_u8
from anpr_lib.utils.boxes import clip_bbox

from anpr_lib.iwpod.label import Label
from anpr_lib.iwpod.utils import getWH, nms
from anpr_lib.iwpod.projection_utils import getRectPts, find_T_matrix
from anpr_lib.iwpod.nms_fast import nms_fast


class DLabel(Label):
    def __init__(self, cl: int, pts: np.ndarray, prob: float):
        self.pts = pts
        tl = np.amin(pts, 1)
        br = np.amax(pts, 1)
        super().__init__(cl, tl, br, prob)


class IwpodStage:
    def __init__(self, cfg: Dict[str, Any], bls: BLSRunner) -> None:
        self.cfg = cfg
        self.bls = bls
        iwp = (cfg or {}).get("iwpod", {})
        self.trt_in_h = int(iwp.get("trt_input_h", 480))
        self.trt_max_w = int(iwp.get("trt_max_w", 640))
        self.net_step = int(iwp.get("net_step", 16))

        # ----------------------------
        # Helper knobs (read from YAML)
        # ----------------------------
        iwp = (cfg or {}).get("iwpod", {})

        # Most common TRT export for IWPOD is fixed H=480 (NHWC). Your error confirms fixed dim=480.
        self.trt_in_h: int = int(iwp.get("trt_input_h", 480))

        # If your TRT engine also requires fixed width, set this in YAML.
        # If None, width can vary but then we bucket by (H,W) and still batch per-bucket.
        self.trt_in_w: Optional[int] = iwp.get("trt_input_w", None)
        if self.trt_in_w is not None:
            self.trt_in_w = int(self.trt_in_w)

        # IWPOD net step is 16 (2**4)
        self.net_step: int = int(iwp.get("net_step", 16))

        # Don’t exceed TRT max_batch_size (your iwpod engine likely 16)
        self.max_batch: int = int(iwp.get("max_batch", 16))

    def _compute_wpod_params(
        self, img_w: int, img_h: int
    ) -> Tuple[float, int, Tuple[int, int]]:
        vtype = str(self.cfg["iwpod"]["vtype"])

        ppdet_input_size = self.cfg["iwpod"]["ppdet_input_size"]  # [H,W]
        out_size = (int(ppdet_input_size[1]), int(ppdet_input_size[0]))  # (W,H)

        if vtype in ["car", "bus", "truck"]:
            aspect = max(1.0, min(2.75, float(img_w) / float(img_h)))
            wpod_res = 256
        elif vtype == "fullimage":
            aspect = 1.0
            wpod_res = 480
        else:
            aspect = 1.0
            wpod_res = 208

        return float(aspect), int(wpod_res), out_size

    # ----------------------------
    # Helper: TRT-friendly fixed resize (NHWC float32 0..1)
    # ----------------------------
    def _resize_to_trt_input(self, I_single: np.ndarray) -> np.ndarray:
        """
        Output: float32 RGB HWC, scaled + padded so that:
        - H == self.trt_in_h (480)
        - W <= self.trt_max_w (640)
        - W is multiple of net_step (16) when possible
        """
        h0, w0 = I_single.shape[:2]
        if h0 <= 0 or w0 <= 0:
            return I_single

        Ht = int(self.trt_in_h)
        Wmax = int(self.trt_max_w)
        step = int(self.net_step)

        # scale to fit within (Ht, Wmax) while preserving aspect
        scale_h = float(Ht) / float(h0)
        scale_w = float(Wmax) / float(w0)
        scale = min(scale_h, scale_w)  # allows up/down scale

        rh = max(1, int(round(h0 * scale)))
        rw = max(1, int(round(w0 * scale)))

        # resize
        resized = cv2.resize(I_single, (rw, rh), interpolation=cv2.INTER_CUBIC)

        # pad height to exactly Ht
        pad_h = Ht - rh
        if pad_h < 0:
            # should not happen due to scale=min(...), but guard anyway
            resized = resized[:Ht, :, :]
            pad_h = 0

        # choose padded width:
        # - round up to multiple of step
        # - but never exceed Wmax
        target_w = ((rw + step - 1) // step) * step
        if target_w > Wmax:
            target_w = Wmax

        # if still wider than target_w, crop (center crop)
        if resized.shape[1] > target_w:
            x0 = (resized.shape[1] - target_w) // 2
            resized = resized[:, x0 : x0 + target_w, :]

        pad_w = target_w - resized.shape[1]
        if pad_w < 0:
            pad_w = 0

        # pad right + bottom with zeros
        out = np.pad(
            resized,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
        return out

    # ---- reconstruct/decode functions ----

    def _reconstruct_new_original(self, Iorig, Iresized, Y, out_size, threshold):
        """Original per-cell Python loop — kept for benchmarking comparison."""
        net_stride = 2**4
        side = ((208.0 + 40.0) / 2.0) / net_stride

        Probs = Y[..., 0]
        Affines = Y[..., -6:]

        xx, yy = np.where(Probs > threshold)
        WH = getWH(Iresized.shape)
        MN = WH / net_stride

        vxx = vyy = 0.5
        base = lambda vx, vy: np.matrix(
            [[-vx, -vy, 1.0], [vx, -vy, 1.0], [vx, vy, 1.0], [-vx, vy, 1.0]]
        ).T

        labels: List[DLabel] = []
        for i in range(len(xx)):
            y, x = xx[i], yy[i]
            affine = Affines[y, x]
            prob = float(Probs[y, x])

            mn = np.array([float(x) + 0.5, float(y) + 0.5])

            A = np.reshape(affine, (2, 3))
            A[0, 0] = max(A[0, 0], 0.0)
            A[1, 1] = max(A[1, 1], 0.0)

            pts = np.array(A * base(vxx, vyy))
            pts_MN_center_mn = pts * side
            pts_MN = pts_MN_center_mn + mn.reshape((2, 1))
            pts_prop = pts_MN / MN.reshape((2, 1))

            labels.append(DLabel(0, pts_prop, prob))

        final_labels = nms(labels, 0.1)
        crops: List[np.ndarray] = []
        Hs: List[np.ndarray] = []

        if len(final_labels):
            final_labels.sort(key=lambda x: x.prob(), reverse=True)
            for label in final_labels:
                ptsh = np.concatenate(
                    (label.pts * getWH(Iorig.shape).reshape((2, 1)), np.ones((1, 4)))
                )  # (3,4)

                t_ptsh = getRectPts(0, 0, out_size[0], out_size[1])
                H = find_T_matrix(ptsh, t_ptsh)

                Ilp = cv2.warpPerspective(
                    Iorig, H, out_size, flags=cv2.INTER_CUBIC, borderValue=0.0
                )

                crops.append(Ilp)
                Hs.append(np.asarray(H, dtype=np.float32))

        return final_labels, crops, Hs

    # Fixed base matrix (vxx=vyy=0.5): shape (3,4)
    # base(0.5,0.5).T = [[-0.5,-0.5,1],[0.5,-0.5,1],[0.5,0.5,1],[-0.5,0.5,1]]
    # transposed:       [[-0.5,0.5,0.5,-0.5],[-0.5,-0.5,0.5,0.5],[1,1,1,1]]
    _BASE_MAT = np.array(
        [[-0.5,  0.5,  0.5, -0.5],
         [-0.5, -0.5,  0.5,  0.5],
         [ 1.0,  1.0,  1.0,  1.0]],
        dtype=np.float64,
    )

    def _reconstruct_new(self, Iorig, Iresized, Y, out_size, threshold):
        """Vectorized decode — eliminates the per-cell Python loop."""
        net_stride = 2**4
        side = ((208.0 + 40.0) / 2.0) / net_stride

        Probs = Y[..., 0]
        Affines = Y[..., -6:]

        xx, yy = np.where(Probs > threshold)
        WH = getWH(Iresized.shape)
        MN = WH / net_stride  # shape (2,): [W/stride, H/stride]

        labels: List[DLabel] = []
        if len(xx):
            # Gather all above-threshold values at once
            affs  = Affines[xx, yy]          # (N, 6)
            probs = Probs[xx, yy]             # (N,)

            # Reshape and clamp diagonal in-place
            A_batch = affs.reshape(-1, 2, 3).copy()  # (N, 2, 3)
            A_batch[:, 0, 0] = np.maximum(A_batch[:, 0, 0], 0.0)
            A_batch[:, 1, 1] = np.maximum(A_batch[:, 1, 1], 0.0)

            # pts_batch: (N, 2, 3) @ (3, 4) → (N, 2, 4)
            pts_batch = A_batch @ self._BASE_MAT

            # Scale and shift by cell center
            pts_batch *= side
            # mn = [x+0.5, y+0.5] where x=yy (col), y=xx (row)
            mn_batch = np.stack([yy + 0.5, xx + 0.5], axis=1)  # (N, 2)
            pts_batch += mn_batch[:, :, np.newaxis]              # broadcast (N,2,1)

            # Normalise to proportional coords
            pts_prop_batch = pts_batch / MN[np.newaxis, :, np.newaxis]  # (N, 2, 4)

            for k in range(len(xx)):
                labels.append(DLabel(0, pts_prop_batch[k], float(probs[k])))

        final_labels = nms_fast(labels, 0.1)
        crops: List[np.ndarray] = []
        Hs: List[np.ndarray] = []

        if len(final_labels):
            final_labels.sort(key=lambda x: x.prob(), reverse=True)
            WH_orig = getWH(Iorig.shape).reshape((2, 1))
            W0, H0 = int(WH_orig[0, 0]), int(WH_orig[1, 0])
            # Destination rectangle for the warped plate (4 corners, float32)
            dst_pts = np.array(
                [[0, 0], [out_size[0] - 1, 0],
                 [out_size[0] - 1, out_size[1] - 1], [0, out_size[1] - 1]],
                dtype=np.float32,
            )
            for label in final_labels:
                # pts shape (2,4): row0=x_norm, row1=y_norm
                src_pts = np.stack(
                    [label.pts[0] * W0, label.pts[1] * H0], axis=1
                ).astype(np.float32)  # (4,2)

                # cv2.getPerspectiveTransform: analytic 4-point homography, no SVD
                H = cv2.getPerspectiveTransform(src_pts, dst_pts)

                Ilp = cv2.warpPerspective(
                    Iorig, H, out_size, flags=cv2.INTER_CUBIC, borderValue=0.0
                )

                crops.append(Ilp)
                Hs.append(H.astype(np.float32))

        return final_labels, crops, Hs

    def _decode_one(
        self,
        *,
        img_u8: np.ndarray,
        Iresized: np.ndarray,
        Y: np.ndarray,
        out_size: Tuple[int, int],
    ) -> Optional[Dict[str, Any]]:
        H0, W0 = img_u8.shape[:2]
        lp_threshold = float(self.cfg["iwpod"]["lp_threshold"])

        final_labels, TLps, Hs = self._reconstruct_new(
            img_u8, Iresized, Y, out_size, lp_threshold
        )
        if not final_labels or not TLps:
            return None

        plate = TLps[0]
        lab = final_labels[0]
        H_src_to_warp = Hs[0]

        pts = np.asarray(lab.pts, dtype=np.float32)  # (2,4) normalized
        poly_xy = np.stack(
            [pts[0, :] * float(W0), pts[1, :] * float(H0)], axis=1
        ).astype(np.float32)

        xs = poly_xy[:, 0]
        ys = poly_xy[:, 1]
        x0 = int(np.floor(xs.min()))
        y0 = int(np.floor(ys.min()))
        x1 = int(np.ceil(xs.max()))
        y1 = int(np.ceil(ys.max()))
        bbox = clip_bbox(x0, y0, x1, y1, W0, H0)

        plate_u8 = to_rgb_u8(plate)
        plate_u8 = cv2.medianBlur(plate_u8, 3)
        plate_u8_resized = resize_scale_rgb_u8(
            fx=self.cfg["anpr"]["plate_scale_fx"],
            fy=self.cfg["anpr"]["plate_scale_fy"],
            img_rgb_u8=plate_u8,
        )
        H_warp_to_src = np.linalg.inv(H_src_to_warp).astype(np.float32)
        return {
            "plate_rgb": plate_u8_resized,
            "bbox": bbox,
            "poly_xy": poly_xy,
            "H_warp_to_src": H_warp_to_src,
            "warped_size": (int(out_size[0]), int(out_size[1])),
        }

    def run_batch(
        self, images: Sequence[np.ndarray], *, model_name: str
    ) -> List[Optional[Dict[str, Any]]]:
        """
        Batched IWPOD over multiple car crops.

        Fixed TRT input size => stable shapes => true batching.
        - If trt_in_w is None: width may still vary (after scaling + step alignment),
          so we bucket by (H,W) to stack.
        - If trt_in_w is set: all items share same (H,W) => single batch (fast).
        """
        N = len(images)
        results: List[Optional[Dict[str, Any]]] = [None] * N
        if N == 0:
            return results

        # preprocess all
        prepped = []
        for i, image in enumerate(images):
            if image is None or getattr(image, "size", 0) == 0:
                continue

            img_u8 = to_rgb_u8(image)
            H0, W0 = img_u8.shape[:2]
            _aspect, _wpod_res, out_size = self._compute_wpod_params(W0, H0)

            I = im2single_rgb(img_u8)  # float32 0..1 RGB
            Iresized = self._resize_to_trt_input(I)

            prepped.append((i, img_u8, Iresized, out_size))

        if not prepped:
            return results

        # bucket by resized shape (usually 1 bucket if trt_in_w is set)
        buckets = defaultdict(list)
        for item in prepped:
            _, _, Iresized, _ = item
            buckets[Iresized.shape[:2]].append(item)  # key=(h,w)

        for (h, w), items in buckets.items():
            # stack input [B,h,w,3]
            inp_full = np.stack([it[2] for it in items], axis=0).astype(np.float32)

            # chunk by max_batch to respect TRT max_batch_size
            Btot = int(inp_full.shape[0])
            for s in range(0, Btot, self.max_batch):
                e = min(Btot, s + self.max_batch)
                inp = inp_full[s:e]

                # True batched inference
                out = self.bls.infer(
                    model_name=model_name,
                    inputs={"input": inp},
                    outputs=["concatenate_2"],
                )
                Yb = out["concatenate_2"]  # [B,ry,rx,7]

                # decode
                for b in range(e - s):
                    idx, img_u8, Iresized, out_size = items[s + b]
                    det = self._decode_one(
                        img_u8=img_u8,
                        Iresized=Iresized,
                        Y=Yb[b],
                        out_size=out_size,
                    )
                    results[idx] = det

        return results

    def run(self, image: np.ndarray, *, model_name: str) -> Optional[Dict[str, Any]]:
        return self.run_batch([image], model_name=model_name)[0]

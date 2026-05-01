import json
from typing import List

import numpy as np
import triton_python_backend_utils as pb_utils
from transformers import AutoConfig


class TritonPythonModel:
    def initialize(self, args: dict) -> None:
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        self.threshold = float(params.get("threshold", {"string_value": "0.5"})["string_value"])
        self.max_detections = int(params.get("max_detections", {"string_value": "50"})["string_value"])
        config = AutoConfig.from_pretrained("ustc-community/dfine-medium-obj365")
        # Pre-built numpy string array for fast vectorised label lookup (no Python loop per detection)
        num_classes = len(config.id2label)
        self._id2label_arr = np.array(
            [config.id2label[i] for i in range(num_classes)], dtype=object
        )

    def _process_one(self, request) -> "pb_utils.InferenceResponse":
        logits_t = pb_utils.get_input_tensor_by_name(request, "logits")
        pred_boxes_t = pb_utils.get_input_tensor_by_name(request, "pred_boxes")
        orig_target_sizes_t = pb_utils.get_input_tensor_by_name(request, "orig_target_sizes")

        # [B, 300, 366]  [B, 300, 4]  [B, 2]
        logits = logits_t.as_numpy()
        pred_boxes = pred_boxes_t.as_numpy()
        orig_target_sizes = orig_target_sizes_t.as_numpy()  # [[h, w], ...]

        batch_size = logits.shape[0]

        # --- sigmoid + per-query argmax ---
        # Numerically stable sigmoid via numpy
        probs = 1.0 / (1.0 + np.exp(-logits))           # [B, 300, 366]
        scores_per_query = probs.max(axis=-1)             # [B, 300]
        labels_per_query = probs.argmax(axis=-1)          # [B, 300]

        # --- box decode: cx,cy,w,h (normalised) → x1,y1,x2,y2 (pixels) ---
        # pred_boxes shape: [B, 300, 4]
        cx = pred_boxes[..., 0]
        cy = pred_boxes[..., 1]
        w  = pred_boxes[..., 2]
        h  = pred_boxes[..., 3]

        # orig_target_sizes: [B, 2] → heights[:, None], widths[:, None]
        img_h = orig_target_sizes[:, 0:1].astype(np.float32)  # [B, 1]
        img_w = orig_target_sizes[:, 1:2].astype(np.float32)  # [B, 1]

        x1 = (cx - w / 2.0) * img_w
        y1 = (cy - h / 2.0) * img_h
        x2 = (cx + w / 2.0) * img_w
        y2 = (cy + h / 2.0) * img_h

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=-1)  # [B, 300, 4]

        # Clip to image bounds
        boxes_xyxy[..., 0] = np.clip(boxes_xyxy[..., 0], 0, img_w)
        boxes_xyxy[..., 1] = np.clip(boxes_xyxy[..., 1], 0, img_h)
        boxes_xyxy[..., 2] = np.clip(boxes_xyxy[..., 2], 0, img_w)
        boxes_xyxy[..., 3] = np.clip(boxes_xyxy[..., 3], 0, img_h)

        all_scores, all_label_strs, all_boxes = [], [], []
        num_detections = np.zeros(batch_size, dtype=np.int32)

        for i in range(batch_size):
            mask = scores_per_query[i] > self.threshold       # [300] bool
            s = scores_per_query[i][mask].astype(np.float32)
            l_ids = labels_per_query[i][mask]                 # integer class IDs
            b = boxes_xyxy[i][mask].astype(np.float32)

            if self.max_detections >= 0 and s.shape[0] > self.max_detections:
                top_idx = np.argpartition(s, -self.max_detections)[-self.max_detections:]
                top_idx = top_idx[np.argsort(s[top_idx])[::-1]]
                s, l_ids, b = s[top_idx], l_ids[top_idx], b[top_idx]

            all_scores.append(s)
            # Vectorised string lookup — no Python loop per detection
            all_label_strs.extend(self._id2label_arr[l_ids].tolist())
            all_boxes.append(b)
            num_detections[i] = s.shape[0]

        scores_cat = np.concatenate(all_scores)  if all_scores else np.empty(0, dtype=np.float32)
        boxes_cat  = np.concatenate(all_boxes)   if all_boxes  else np.empty((0, 4), dtype=np.float32)

        # Encode label names as UTF-8 CSV bytes (same wire format as before)
        labels_bytes = ",".join(all_label_strs).encode("utf-8") if all_label_strs else b""
        labels_cat   = np.frombuffer(labels_bytes, dtype=np.uint8)

        return pb_utils.InferenceResponse(
            output_tensors=[
                pb_utils.Tensor("scores", scores_cat),
                pb_utils.Tensor("labels", labels_cat),
                pb_utils.Tensor("boxes", boxes_cat),
                pb_utils.Tensor("num_detections", num_detections),
            ]
        )

    def execute(self, requests) -> List["pb_utils.InferenceResponse"]:
        # Per-request work is ~0.1 ms — sequential loop beats thread-pool overhead here.
        return [self._process_one(req) for req in requests]

    def finalize(self) -> None:
        print("Cleaning up...")

import json
from typing import List

import numpy as np
import torch
import triton_python_backend_utils as pb_utils
from transformers import AutoConfig, AutoProcessor


class AttrDict(dict):
    """dot.notation access to dict attributes"""

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class TritonPythonModel:
    def initialize(self, args: dict) -> None:
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        self.threshold = float(params.get("threshold", {"string_value": "0.5"})["string_value"])
        self.max_detections = int(params.get("max_detections", {"string_value": "50"})["string_value"])
        self.postprocessor = AutoProcessor.from_pretrained("ustc-community/dfine-xlarge-obj365", use_fast=True)
        config = AutoConfig.from_pretrained("ustc-community/dfine-xlarge-obj365")
        self.id2label = config.id2label

    def _process_one(self, request) -> "pb_utils.InferenceResponse":
        logits = pb_utils.get_input_tensor_by_name(request, "logits")
        pred_boxes = pb_utils.get_input_tensor_by_name(request, "pred_boxes")
        orig_target_sizes = pb_utils.get_input_tensor_by_name(request, "orig_target_sizes")

        logits = torch.from_dlpack(logits)
        pred_boxes = torch.from_dlpack(pred_boxes)
        orig_target_sizes = torch.from_dlpack(orig_target_sizes)

        outputs = AttrDict({"logits": logits, "pred_boxes": pred_boxes})
        results = self.postprocessor.post_process_object_detection(
            outputs=outputs, threshold=self.threshold, target_sizes=orig_target_sizes
        )

        scores, labels, boxes = [], [], []
        for result in results:
            result_scores = result["scores"]
            result_labels = result["labels"]
            result_boxes = result["boxes"]

            if self.max_detections >= 0 and result_scores.numel() > self.max_detections:
                result_scores, top_indices = torch.topk(
                    result_scores, k=self.max_detections, largest=True, sorted=True
                )
                result_labels = result_labels[top_indices]
                result_boxes = result_boxes[top_indices]

            scores.append(result_scores)
            labels.append([self.id2label[label.item()] for label in result_labels])
            boxes.append(result_boxes)

        scores_cat = torch.cat(scores)
        labels_cat = [label for batch_labels in labels for label in batch_labels]
        boxes_cat = torch.cat(boxes)

        labels_cat = torch.tensor(list(",".join(labels_cat).encode())).byte().contiguous()
        num_detections = torch.tensor([len(s) for s in scores], dtype=torch.int32)

        return pb_utils.InferenceResponse(
            output_tensors=[
                pb_utils.Tensor.from_dlpack("scores", scores_cat),
                pb_utils.Tensor.from_dlpack("labels", labels_cat),
                pb_utils.Tensor.from_dlpack("boxes", boxes_cat),
                pb_utils.Tensor.from_dlpack("num_detections", num_detections),
            ]
        )

    def execute(self, requests) -> List["pb_utils.InferenceResponse"]:
        # Per-request work is ~0.1 ms — sequential loop beats thread-pool overhead here.
        return [self._process_one(req) for req in requests]

    def finalize(self) -> None:
        print("Cleaning up...")

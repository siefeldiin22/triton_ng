import triton_python_backend_utils as pb_utils
import numpy as np
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import logging

from helper import (
    append_empty_anpr_outputs,
    extract_persons,
    extract_vehicle_boxes,
    build_frame_tensor,
    ensure_models_loaded,
    ret_empty_stage_2_resp,
    DFINE_MODEL_NAME,
    YOLO_FD_MODEL_NAME,
    VIDEOMAE_MODEL_NAME,
    SIGLIP_MODEL_NAME,
    MEGATRON_MODEL_NAME,
    ANPR_MODEL_NAME,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Wrappers so run_in_executor can call multi-arg functions
# ---------------------------------------------------------------------------

def _run_extract_vehicle_boxes(boxes, labels, scores, num_dets, labels_decoded=None):
    return extract_vehicle_boxes(boxes, labels, scores, num_dets, labels_decoded=labels_decoded).reshape(-1, 4)


def _run_extract_persons(frame, boxes, labels, scores, num_dets, labels_decoded=None):
    return extract_persons(
        frame=frame,
        boxes=boxes,
        labels=labels,
        scores=scores,
        num_detections=num_dets,
        min_area=0,
        padding=0,
        labels_decoded=labels_decoded,
    )


def _pad_boxes_xyxy(boxes: np.ndarray, frame_h: int, frame_w: int,
                    ratio: float = 0.15, min_pad_px: int = 8) -> np.ndarray:
    """Pad xyxy boxes for ANPR crops and clamp to image boundaries."""
    if boxes.size == 0:
        return boxes.astype(np.int32, copy=False)

    b = boxes.astype(np.float32, copy=True)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    w = np.maximum(1.0, x2 - x1)
    h = np.maximum(1.0, y2 - y1)

    pad_x = np.maximum(min_pad_px, (w * ratio).astype(np.int32)).astype(np.float32)
    pad_y = np.maximum(min_pad_px, (h * ratio).astype(np.int32)).astype(np.float32)

    x1 = np.clip(x1 - pad_x, 0, frame_w - 1)
    y1 = np.clip(y1 - pad_y, 0, frame_h - 1)
    x2 = np.clip(x2 + pad_x, 0, frame_w - 1)
    y2 = np.clip(y2 + pad_y, 0, frame_h - 1)

    out = np.stack([x1, y1, x2, y2], axis=1).astype(np.int32)

    # Ensure non-degenerate boxes after clipping.
    out[:, 2] = np.maximum(out[:, 2], out[:, 0] + 1)
    out[:, 3] = np.maximum(out[:, 3], out[:, 1] + 1)
    return out

def _to_numpy(tensor):
    """Convert a Triton tensor to numpy, handling GPU tensors via DLPack."""
    try:
        return tensor.as_numpy()
    except Exception:
        import torch
        return torch.from_dlpack(tensor.to_dlpack()).cpu().numpy()


def _unpack_anpr_outputs(anpr_res, out_tensors):
    """Extract ANPR result tensors and append to out_tensors."""
    for key in ["PLATE_NUMBER", "PLATE_CODE", "PLATE_BBOX", "NUMBER_SCORE", "CODE_SCORE"]:
        tensor = _to_numpy(pb_utils.get_output_tensor_by_name(anpr_res, key))
        out_tensors.append(pb_utils.Tensor(key, tensor))


def _append_empty_megatron_outputs(out_tensors):
    out_tensors.append(pb_utils.Tensor("megatron_embeddings", np.empty((0, 512), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_yaw", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_pitch", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_roll", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_quality", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_age_bracket", np.empty((0,), dtype=np.int32)))
    out_tensors.append(pb_utils.Tensor("megatron_gender", np.empty((0,), dtype=np.int32)))
    out_tensors.append(pb_utils.Tensor("megatron_race", np.empty((0,), dtype=np.int32)))


class TritonPythonModel:

    def initialize(self, args):
        params = json.loads(args.get("model_config", "{}")).get("parameters", {})
        cpu_workers = int(params.get("cpu_workers", {}).get("string_value", "8"))
        self.thread_pool = ThreadPoolExecutor(max_workers=cpu_workers)
        # Persistent pipeline queue — created lazily inside the event loop
        # on the first execute() call so it belongs to the correct loop.
        self._queue = None
        self._drain_task = None
        self._shutting_down = False

    async def _get_queue(self):
        """Lazily create the queue and drain worker on the first execute() call."""
        if self._queue is None:
            self._queue = asyncio.Queue()
            self._drain_task = asyncio.create_task(self._drain())
        return self._queue

    async def _drain(self):
        """
        Background task that runs for the lifetime of the model instance.

        It continuously pulls (request, future) pairs from the queue and
        schedules each as an independent coroutine via create_task().
        Because tasks are created immediately — without awaiting the previous
        one — requests from different execute() call batches overlap freely:
        while Batch N requests are awaiting GPU results, Batch N+1 requests
        are already in preprocess, keeping the GPU always in-flight.
        """
        while not self._shutting_down:
            try:
                req, fut = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            asyncio.create_task(self._run_and_resolve(req, fut))

    async def _run_and_resolve(self, req, fut):
        """Run a single request and resolve its Future when done."""
        try:
            result = await self.process_request(req)
            if not fut.done():
                fut.set_result(result)
        except Exception as e:
            if not fut.done():
                fut.set_exception(e)

    async def execute(self, requests):
        q = await self._get_queue()
        loop = asyncio.get_running_loop()
        # One Future per request — resolved by _run_and_resolve when done.
        futures = [loop.create_future() for _ in requests]
        for req, fut in zip(requests, futures):
            await q.put((req, fut))
        return list(await asyncio.gather(*futures))

    def _empty_output_map(self):
        return {
            "videomae_scores": np.zeros((1, 2), dtype=np.float32),
            "dfine_scores": np.empty((0,), dtype=np.float32),
            "dfine_labels": np.empty((0,), dtype=np.uint8),
            "dfine_boxes": np.empty((0, 4), dtype=np.float32),
            "dfine_num_detections": np.array([0], dtype=np.int32),
            "yolo_scores": np.empty((0,), dtype=np.float32),
            "yolo_labels": np.empty((0,), dtype=np.uint8),
            "yolo_boxes": np.empty((0, 4), dtype=np.float32),
            "yolo_num_detections": np.array([0], dtype=np.int32),
            "person_boxes": np.empty((0, 4), dtype=np.int32),
            "cropped_frame": np.empty((0, 0, 3), dtype=np.uint8),
            "combined_bbox": np.empty((0, 4), dtype=np.int32),
            "megatron_bboxes": np.empty((0, 4), dtype=np.int32),
            "megatron_det_scores": np.empty((0,), dtype=np.float32),
            "megatron_embeddings": np.empty((0, 512), dtype=np.float32),
            "megatron_yaw": np.empty((0,), dtype=np.float32),
            "megatron_pitch": np.empty((0,), dtype=np.float32),
            "megatron_roll": np.empty((0,), dtype=np.float32),
            "megatron_quality": np.empty((0,), dtype=np.float32),
            "megatron_age_bracket": np.empty((0,), dtype=np.int32),
            "megatron_gender": np.empty((0,), dtype=np.int32),
            "megatron_race": np.empty((0,), dtype=np.int32),
            "siglip_output": np.zeros((1, 1152), dtype=np.float32),
            "PLATE_NUMBER": np.empty((0,), dtype=object),
            "PLATE_CODE": np.empty((0,), dtype=object),
            "PLATE_BBOX": np.empty((0, 4), dtype=np.int32),
            "NUMBER_SCORE": np.empty((0,), dtype=np.float32),
            "CODE_SCORE": np.empty((0,), dtype=np.float32),
        }

    def _merge_output_maps(self, per_sample_outputs):
        merged = self._empty_output_map()
        for key in merged.keys():
            tensors = [sample[key] for sample in per_sample_outputs]
            if key in {"siglip_output", "videomae_scores"}:
                merged[key] = np.concatenate(tensors, axis=0).astype(np.float32, copy=False)
            elif key == "cropped_frame":
                non_empty = [arr for arr in tensors if arr.size > 0]
                merged[key] = non_empty[0] if non_empty else merged[key]
            elif key in {"PLATE_NUMBER", "PLATE_CODE"}:
                merged[key] = np.concatenate(tensors, axis=0) if tensors else merged[key]
            else:
                merged[key] = np.concatenate(tensors, axis=0) if tensors else merged[key]
        return merged

    async def _process_single_sample(self, frames_sample, enabled_models, loop):
        out = self._empty_output_map()
        last_frame_np = frames_sample[-1:]  # (1, H, W, C) — batch dim=1 for dfine/yolo/siglip/face
        frames_np = frames_sample[None, ...]

        videomae_task = None
        if enabled_models[VIDEOMAE_MODEL_NAME]:
            req = pb_utils.InferenceRequest(
                model_name=VIDEOMAE_MODEL_NAME,
                requested_output_names=["scores"],
                inputs=[pb_utils.Tensor("frames", frames_np)],
            )
            videomae_task = req.async_exec()

        stage1_tasks = []
        stage1_names = []

        if enabled_models[DFINE_MODEL_NAME]:
            req = pb_utils.InferenceRequest(
                model_name=DFINE_MODEL_NAME,
                requested_output_names=["scores", "labels", "boxes", "num_detections"],
                inputs=[build_frame_tensor("frame", last_frame_np)],
            )
            stage1_tasks.append(req.async_exec())
            stage1_names.append("dfine")

        if enabled_models[YOLO_FD_MODEL_NAME]:
            req = pb_utils.InferenceRequest(
                model_name=YOLO_FD_MODEL_NAME,
                requested_output_names=["scores", "labels", "boxes", "num_detections"],
                inputs=[build_frame_tensor("frame", last_frame_np)],
            )
            stage1_tasks.append(req.async_exec())
            stage1_names.append("yolo")

        stage1_results = {}
        if stage1_tasks:
            responses = await asyncio.gather(*stage1_tasks)
            for name, res in zip(stage1_names, responses):
                if res.has_error():
                    raise RuntimeError(res.error().message())
                stage1_results[name] = res

        dfine_res = stage1_results.get("dfine")
        yolo_res = stage1_results.get("yolo")

        if dfine_res:
            dfine_scores_np = _to_numpy(pb_utils.get_output_tensor_by_name(dfine_res, "scores"))
            dfine_labels_np = _to_numpy(pb_utils.get_output_tensor_by_name(dfine_res, "labels"))
            dfine_boxes_np = _to_numpy(pb_utils.get_output_tensor_by_name(dfine_res, "boxes"))
            dfine_num_dets_np = _to_numpy(pb_utils.get_output_tensor_by_name(dfine_res, "num_detections"))
            dfine_labels_decoded = dfine_labels_np.tobytes().decode("utf-8").split(",")
            out["dfine_scores"] = dfine_scores_np
            out["dfine_labels"] = dfine_labels_np
            out["dfine_boxes"] = dfine_boxes_np
            out["dfine_num_detections"] = dfine_num_dets_np.astype(np.int32, copy=False)
        else:
            dfine_scores_np = out["dfine_scores"]
            dfine_labels_np = out["dfine_labels"]
            dfine_boxes_np = out["dfine_boxes"]
            dfine_num_dets_np = out["dfine_num_detections"]
            dfine_labels_decoded = []

        if yolo_res:
            out["yolo_scores"] = _to_numpy(pb_utils.get_output_tensor_by_name(yolo_res, "scores")).astype(np.float32, copy=False)
            out["yolo_labels"] = _to_numpy(pb_utils.get_output_tensor_by_name(yolo_res, "labels")).astype(np.uint8, copy=False)
            out["yolo_boxes"] = _to_numpy(pb_utils.get_output_tensor_by_name(yolo_res, "boxes")).astype(np.float32, copy=False)
            out["yolo_num_detections"] = _to_numpy(pb_utils.get_output_tensor_by_name(yolo_res, "num_detections")).astype(np.int32, copy=False)

        vehicle_future = loop.run_in_executor(
            self.thread_pool,
            partial(_run_extract_vehicle_boxes, labels_decoded=dfine_labels_decoded),
            dfine_boxes_np, dfine_labels_np, dfine_scores_np, dfine_num_dets_np,
        )
        person_future = loop.run_in_executor(
            self.thread_pool,
            partial(_run_extract_persons, labels_decoded=dfine_labels_decoded),
            last_frame_np[0], dfine_boxes_np, dfine_labels_np, dfine_scores_np, dfine_num_dets_np,
        )
        car_boxes_np, person_result = await asyncio.gather(vehicle_future, person_future)
        person_boxes, cropped_frame, combined_bbox = person_result

        # ANPR OCR is sensitive to tight vehicle crops; pad car boxes a bit.
        frame_h, frame_w = last_frame_np[0].shape[:2]
        car_boxes_np = _pad_boxes_xyxy(car_boxes_np, frame_h, frame_w, ratio=0.15, min_pad_px=8)

        anpr_task = None
        if enabled_models[ANPR_MODEL_NAME] and car_boxes_np.size > 0:
            req = pb_utils.InferenceRequest(
                model_name=ANPR_MODEL_NAME,
                requested_output_names=["PLATE_NUMBER", "PLATE_CODE", "PLATE_BBOX", "NUMBER_SCORE", "CODE_SCORE"],
                inputs=[
                    build_frame_tensor("IMAGE", last_frame_np[0]),  # anpr max_batch_size=0 — no batch dim
                    pb_utils.Tensor("CAR_BBOXES", car_boxes_np.astype(np.int32)),
                ],
            )
            anpr_task = req.async_exec()

        if cropped_frame is None:
            if videomae_task:
                videomae_res = await videomae_task
                if not videomae_res.has_error():
                    out["videomae_scores"] = _to_numpy(pb_utils.get_output_tensor_by_name(videomae_res, "scores")).astype(np.float32, copy=False)
            if anpr_task:
                anpr_res = await anpr_task
                if not anpr_res.has_error():
                    out["PLATE_NUMBER"] = _to_numpy(pb_utils.get_output_tensor_by_name(anpr_res, "PLATE_NUMBER"))
                    out["PLATE_CODE"] = _to_numpy(pb_utils.get_output_tensor_by_name(anpr_res, "PLATE_CODE"))
                    out["PLATE_BBOX"] = _to_numpy(pb_utils.get_output_tensor_by_name(anpr_res, "PLATE_BBOX"))
                    out["NUMBER_SCORE"] = _to_numpy(pb_utils.get_output_tensor_by_name(anpr_res, "NUMBER_SCORE"))
                    out["CODE_SCORE"] = _to_numpy(pb_utils.get_output_tensor_by_name(anpr_res, "CODE_SCORE"))
            return out

        cropped_frame_np = cropped_frame[None, ...]
        out["person_boxes"] = person_boxes.astype(np.int32, copy=False)
        out["cropped_frame"] = np.ascontiguousarray(cropped_frame_np)
        out["combined_bbox"] = np.asarray([combined_bbox], dtype=np.int32)

        stage2_tasks = []
        stage2_names = []
        
        if enabled_models[MEGATRON_MODEL_NAME]:
            req = pb_utils.InferenceRequest(
                model_name=MEGATRON_MODEL_NAME,
                requested_output_names=["bboxes", "det_scores"],
                inputs=[build_frame_tensor("frame", cropped_frame_np)],
            )
            stage2_tasks.append(req.async_exec())
            stage2_names.append("megatron")

        all_tasks = stage2_tasks + ([anpr_task] if anpr_task else []) + ([videomae_task] if videomae_task else [])
        all_names = stage2_names + (["anpr"] if anpr_task else []) + (["videomae"] if videomae_task else [])
        if all_tasks:
            all_results = await asyncio.gather(*all_tasks)
            for name, res in zip(all_names, all_results):
                if res.has_error():
                    raise RuntimeError(res.error().message())
                if name == "siglip":
                    pass  # siglip is run on the whole frame, so its outputs are handled in the main stage1 loop above
                    out["siglip_output"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "pooler_output")).astype(np.float32, copy=False)
                elif name == "megatron":
                    out["megatron_bboxes"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "bboxes")).astype(np.int32, copy=False)
                    out["megatron_det_scores"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "det_scores")).astype(np.float32, copy=False)
                elif name == "anpr":
                    out["PLATE_NUMBER"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "PLATE_NUMBER"))
                    out["PLATE_CODE"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "PLATE_CODE"))
                    out["PLATE_BBOX"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "PLATE_BBOX"))
                    out["NUMBER_SCORE"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "NUMBER_SCORE"))
                    out["CODE_SCORE"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "CODE_SCORE"))
                elif name == "videomae":
                    out["videomae_scores"] = _to_numpy(pb_utils.get_output_tensor_by_name(res, "scores")).astype(np.float32, copy=False)

        return out

    async def process_request(self, request):
        try:
            loop = asyncio.get_running_loop()

            # ----------------------------------------------------------------
            # Parse inputs
            # ----------------------------------------------------------------
            required_models = (
                _to_numpy(pb_utils.get_input_tensor_by_name(request, "required_models"))
                .tobytes()
                .decode("utf-8")
                .split(",")
            )

            enabled_models = ensure_models_loaded(required_models)

            frames = _to_numpy(pb_utils.get_input_tensor_by_name(request, "frames"))
            if frames.ndim == 4:
                frames_batch = frames[None, ...]
            elif frames.ndim == 5:
                frames_batch = frames
            else:
                return pb_utils.InferenceResponse(
                    error=pb_utils.TritonError(f"Unsupported frames rank: {frames.ndim}, expected 4 or 5")
                )

            # Process all frames concurrently — Triton dynamic batching will group
            # the parallel dfine/yolo/siglip/videomae calls into efficient GPU batches.
            per_sample_outputs = list(
                await asyncio.gather(*[
                    self._process_single_sample(frames_batch[i], enabled_models, loop)
                    for i in range(frames_batch.shape[0])
                ])
            )
            merged = self._merge_output_maps(per_sample_outputs)

            out_tensors = [
                pb_utils.Tensor("videomae_scores", merged["videomae_scores"]),
                pb_utils.Tensor("dfine_scores", merged["dfine_scores"]),
                pb_utils.Tensor("dfine_labels", merged["dfine_labels"]),
                pb_utils.Tensor("dfine_boxes", merged["dfine_boxes"]),
                pb_utils.Tensor("dfine_num_detections", merged["dfine_num_detections"]),
                pb_utils.Tensor("yolo_scores", merged["yolo_scores"]),
                pb_utils.Tensor("yolo_labels", merged["yolo_labels"]),
                pb_utils.Tensor("yolo_boxes", merged["yolo_boxes"]),
                pb_utils.Tensor("yolo_num_detections", merged["yolo_num_detections"]),
                pb_utils.Tensor("PLATE_NUMBER", merged["PLATE_NUMBER"]),
                pb_utils.Tensor("PLATE_CODE", merged["PLATE_CODE"]),
                pb_utils.Tensor("PLATE_BBOX", merged["PLATE_BBOX"]),
                pb_utils.Tensor("NUMBER_SCORE", merged["NUMBER_SCORE"]),
                pb_utils.Tensor("CODE_SCORE", merged["CODE_SCORE"]),
                pb_utils.Tensor("megatron_bboxes", merged["megatron_bboxes"]),
                pb_utils.Tensor("megatron_det_scores", merged["megatron_det_scores"]),
                pb_utils.Tensor("megatron_embeddings", merged["megatron_embeddings"]),
                pb_utils.Tensor("megatron_yaw", merged["megatron_yaw"]),
                pb_utils.Tensor("megatron_pitch", merged["megatron_pitch"]),
                pb_utils.Tensor("megatron_roll", merged["megatron_roll"]),
                pb_utils.Tensor("megatron_quality", merged["megatron_quality"]),
                pb_utils.Tensor("megatron_age_bracket", merged["megatron_age_bracket"]),
                pb_utils.Tensor("megatron_gender", merged["megatron_gender"]),
                pb_utils.Tensor("megatron_race", merged["megatron_race"]),
                pb_utils.Tensor("siglip_output", merged["siglip_output"]),
                pb_utils.Tensor("person_boxes", merged["person_boxes"]),
                pb_utils.Tensor("cropped_frame", merged["cropped_frame"]),
                pb_utils.Tensor("combined_bbox", merged["combined_bbox"]),
            ]
            return pb_utils.InferenceResponse(output_tensors=out_tensors)

        except Exception as e:
            logger.exception("Error in process_request")
            return pb_utils.InferenceResponse(
                error=pb_utils.TritonError(str(e))
            )

    def finalize(self):
        self._shutting_down = True
        if self._drain_task is not None:
            self._drain_task.cancel()
        # Drain in-flight CPU extract jobs before the process exits.
        self.thread_pool.shutdown(wait=True)
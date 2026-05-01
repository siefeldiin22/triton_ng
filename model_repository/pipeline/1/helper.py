import triton_python_backend_utils as pb_utils  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
from typing import Tuple, Optional, List, Dict, Iterable


VIDEOMAE_MODEL_NAME = "videomae"
DFINE_MODEL_NAME    = "dfine"
YOLO_FD_MODEL_NAME  = "yolofd"
MEGATRON_MODEL_NAME = "face_analysis_inspireface"
SIGLIP_MODEL_NAME   = "siglip"
OWLV2_MODEL_NAME    = "owl"
ANPR_MODEL_NAME     = "anpr_pipeline"

VEHICLE_LABELS = {
    "car",
    "bus",
    "truck",
    "van",
    "pickup truck",
    "pickup",
    "suv",
    "jeep",
    "taxi",
}

# Pre-built numpy arrays for GIL-free label matching via np.isin.
# np.char.lower and np.isin are C-level ops that release the GIL,
# enabling true thread parallelism in the ThreadPoolExecutor.
_VEHICLE_LABELS_NP = np.array(sorted(VEHICLE_LABELS), dtype="U64")
_PERSON_LABELS_NP  = np.array(["person"], dtype="U64")



MODEL_NAMES = (
    VIDEOMAE_MODEL_NAME,
    DFINE_MODEL_NAME,
    YOLO_FD_MODEL_NAME,
    MEGATRON_MODEL_NAME,
    SIGLIP_MODEL_NAME,
    OWLV2_MODEL_NAME,
    ANPR_MODEL_NAME,
)

# Keep SigLIP wired in output schema, but disable execution/loading to drop
# its GPU memory footprint from this deployment.
DISABLED_MODEL_NAMES = {
    SIGLIP_MODEL_NAME,
}


def normalize_required_models(required_models: Iterable[str]) -> set[str]:
    return {model.strip() for model in required_models if model and model.strip()}


def ensure_models_loaded(required_models: Iterable[str]) -> Dict[str, bool]:
    requested = normalize_required_models(required_models)
    enabled_models = {
        model_name: (model_name in requested and model_name not in DISABLED_MODEL_NAMES)
        for model_name in MODEL_NAMES
    }

    for model_name, is_enabled in enabled_models.items():
        if is_enabled and not pb_utils.is_model_ready(model_name):
            pb_utils.load_model(model_name)

    return enabled_models


def _get_detection_count(num_detections) -> int:
    num_detections = np.asarray(num_detections)
    if num_detections.ndim > 0:
        return int(num_detections.reshape(-1)[0])
    return int(num_detections)


def _extract_labeled_boxes(boxes, labels_raw, num_detections, target_np: np.ndarray, labels_decoded: Optional[List[str]] = None) -> np.ndarray:
    """
    Extract boxes whose label is in *target_np*.

    Uses np.char.lower + np.isin — both are C-level numpy operations that
    release the GIL, so two calls dispatched to the ThreadPoolExecutor
    (extract_vehicle_boxes and extract_persons) run truly in parallel.
    
    Args:
        boxes: Detection boxes
        labels_raw: Raw encoded labels (only used if labels_decoded is None)
        num_detections: Number of detections
        target_np: Target labels numpy array to filter
        labels_decoded: Pre-decoded label list (if provided, skips decoding overhead)
    """
    boxes = np.asarray(boxes, dtype=np.int32)
    n = _get_detection_count(num_detections)

    if n <= 0:
        return np.empty((0, 4), dtype=np.int32)

    boxes = boxes[:n]

    # Use pre-decoded labels if provided; otherwise decode from bytes
    if labels_decoded is not None:
        label_list = labels_decoded
    else:
        # Decode comma-separated label bytes (fast C string ops)
        label_list = labels_raw.tobytes().decode("utf-8").split(",")

    # np.array() from list + np.char.lower + np.isin are all GIL-free C calls
    labels_arr   = np.array(label_list[:n], dtype="U64")
    labels_clean = np.char.strip(np.char.lower(labels_arr))
    label_mask   = np.isin(labels_clean, target_np)

    selected_boxes = boxes[label_mask]
    if len(selected_boxes) == 0:
        return np.empty((0, 4), dtype=np.int32)

    return selected_boxes.astype(np.int32, copy=False)


def extract_person_boxes(boxes, labels, scores, num_detections, labels_decoded: Optional[List[str]] = None):
    return _extract_labeled_boxes(boxes, labels, num_detections, _PERSON_LABELS_NP, labels_decoded=labels_decoded)


def extract_vehicle_boxes(boxes, labels, scores, num_detections, labels_decoded: Optional[List[str]] = None):
    return _extract_labeled_boxes(boxes, labels, num_detections, _VEHICLE_LABELS_NP, labels_decoded=labels_decoded)

MIN_DETECTION_AREA_RATIO = 0
def filter_boxes_by_area(
    boxes,
    frame_shape: Tuple[int, int],
    area: float = MIN_DETECTION_AREA_RATIO
) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.int32)
    frame_height, frame_width = frame_shape
    frame_area = frame_height * frame_width

    if len(boxes) > 0:
        areas = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) / frame_area
        boxes = boxes[areas > area]

    return boxes.astype(np.int32, copy=False)


def combine_and_crop(
    frame: np.ndarray,
    boxes: np.ndarray,
    padding: int = 0
) -> Tuple[Optional[np.ndarray], Optional[List[int]]]:
    if len(boxes) == 0:
        return None, None

    frame_height, frame_width, _ = frame.shape

    x_top, y_top = (boxes[:, (0, 1)].min(axis=0) - padding).clip(min=0)
    x_btm, y_btm = boxes[:, (2, 3)].max(axis=0) + padding

    x_btm = min(x_btm, frame_width - 1)
    y_btm = min(y_btm, frame_height - 1)

    bbox = [int(x_top), int(y_top), int(x_btm), int(y_btm)]
    cropped_frame = frame[bbox[1]:bbox[3], bbox[0]:bbox[2]]

    return cropped_frame, bbox


def extract_persons(
    frame: np.ndarray,
    boxes,
    labels,
    scores,
    num_detections,
    min_area: float = MIN_DETECTION_AREA_RATIO,
    padding: int = 0,
    labels_decoded: Optional[List[str]] = None):
    h, w = frame.shape[:2]

    person_boxes = extract_person_boxes(
        boxes=boxes,
        labels=labels,
        scores=scores,
        num_detections=num_detections,
        labels_decoded=labels_decoded
    )

    person_boxes = filter_boxes_by_area(
        boxes=person_boxes,
        frame_shape=(h, w),
        area=min_area
    )

    cropped_frame, combined_bbox = combine_and_crop(
        frame=frame,
        boxes=person_boxes,
        padding=padding
    )

    return person_boxes, cropped_frame, combined_bbox


def build_frame_tensor(name, frame_np):
    return pb_utils.Tensor(name, np.ascontiguousarray(frame_np))


def pack_str_list(strs: List[str]) -> np.ndarray:
    if not strs:
        return np.empty((0,), dtype=object)

    arr = np.empty((len(strs),), dtype=object)
    for i, s in enumerate(strs):
        arr[i] = ("" if s is None else str(s)).encode("utf-8")
    return arr


def append_empty_anpr_outputs(out_tensors):
    out_tensors.append(pb_utils.Tensor("PLATE_NUMBER", pack_str_list([])))
    out_tensors.append(pb_utils.Tensor("PLATE_CODE", pack_str_list([])))
    out_tensors.append(pb_utils.Tensor("PLATE_BBOX", np.empty((0, 4), dtype=np.int32)))
    out_tensors.append(pb_utils.Tensor("NUMBER_SCORE", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("CODE_SCORE", np.empty((0,), dtype=np.float32)))
    return out_tensors


def ret_empty_stage_2_resp(out_tensors, videomae_scores: Optional[np.ndarray] = None):
    out_tensors.append(pb_utils.Tensor("person_boxes", np.empty((0, 4), dtype=np.int32)))
    out_tensors.append(pb_utils.Tensor("cropped_frame", np.empty((0, 0, 3), dtype=np.uint8)))
    out_tensors.append(pb_utils.Tensor("combined_bbox", np.empty((0, 4), dtype=np.int32)))

    if videomae_scores is None:
        videomae_scores = np.zeros((1, 2), dtype=np.float32)
    out_tensors.append(pb_utils.Tensor("videomae_scores", videomae_scores.astype(np.float32, copy=False)))
    
    out_tensors.append(pb_utils.Tensor("megatron_bboxes", np.empty((0, 4), dtype=np.int32)))
    out_tensors.append(pb_utils.Tensor("megatron_det_scores", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_embeddings", np.empty((0, 512), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_yaw", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_pitch", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_roll", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_quality", np.empty((0,), dtype=np.float32)))
    out_tensors.append(pb_utils.Tensor("megatron_age_bracket", np.empty((0,), dtype=np.int32)))
    out_tensors.append(pb_utils.Tensor("megatron_gender", np.empty((0,), dtype=np.int32)))
    out_tensors.append(pb_utils.Tensor("megatron_race", np.empty((0,), dtype=np.int32)))
    
    out_tensors.append(pb_utils.Tensor("siglip_output", np.zeros((1, 1152), dtype=np.float32)))

    return out_tensors
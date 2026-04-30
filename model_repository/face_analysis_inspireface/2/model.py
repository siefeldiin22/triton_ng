import os
from concurrent.futures import ThreadPoolExecutor
from threading import local as _thread_local

import inspireface as isf
import numpy as np
import triton_python_backend_utils as pb_utils

opts = isf.HF_ENABLE_FACE_RECOGNITION | isf.HF_ENABLE_FACE_POSE | isf.HF_ENABLE_QUALITY | isf.HF_ENABLE_FACE_ATTRIBUTE
_tls = _thread_local()


def _extract_one(args):
    image, face = args
    # Thread-local session: created once per thread, reused thereafter.
    # ctypes calls release the GIL, so threads run the C backend in parallel
    # without the IPC / serialization overhead of multiprocessing.
    if not hasattr(_tls, "session"):
        _tls.session = isf.InspireFaceSession(opts, isf.HF_DETECT_MODE_ALWAYS_DETECT)
    return _tls.session.face_feature_extract(image, face)


class FaceAnalysis:
    def __init__(self):
        isf.launch("Megatron")
        self.session = isf.InspireFaceSession(opts, isf.HF_DETECT_MODE_ALWAYS_DETECT)
        det_thr = 0.2
        self.session.set_detection_confidence_threshold(det_thr)
        self.pool = ThreadPoolExecutor(max_workers=os.cpu_count())

    def predict(self, image):
        faces = self.session.face_detection(image)

        if len(faces) == 0:
            return [], [], []

        extends = self.session.face_pipeline(image, faces, isf.HF_ENABLE_QUALITY | isf.HF_ENABLE_FACE_ATTRIBUTE)

        # Threads share memory — no image copy / token reconstruction needed
        args = [(image, face) for face in faces]
        features = list(self.pool.map(_extract_one, args))

        return faces, extends, features

    def __del__(self):
        self.session.release()
        self.pool.shutdown()


class TritonPythonModel:
    def initialize(self, args):
        self.model = FaceAnalysis()

    def execute(self, requests):
        responses = []
        for request in requests:
            image = pb_utils.get_input_tensor_by_name(request, "frame").as_numpy()
            frame = image[0] if image.ndim == 4 else image
            frame = np.ascontiguousarray(frame, dtype=np.uint8)

            faces, extends, embeddings = self.model.predict(frame)

            bboxes = np.array([face.location for face in faces], dtype=np.int32)
            det_scores = np.array([face.detection_confidence for face in faces], dtype=np.float32)
            embeddings = np.array(embeddings, dtype=np.float32)

            yaw = np.array([face.yaw for face in faces], dtype=np.float32)
            pitch = np.array([face.pitch for face in faces], dtype=np.float32)
            roll = np.array([face.roll for face in faces], dtype=np.float32)

            quality = np.array([ext.quality_confidence for ext in extends], dtype=np.float32)
            age_bracket = np.array([ext.age_bracket for ext in extends], dtype=np.int32)
            gender = np.array([ext.gender for ext in extends], dtype=np.int32)
            race = np.array([ext.race for ext in extends], dtype=np.int32)

            out_tensors = [
                pb_utils.Tensor("bboxes", bboxes),
                pb_utils.Tensor("det_scores", det_scores),
                pb_utils.Tensor("embeddings", embeddings),
                pb_utils.Tensor("yaw", yaw),
                pb_utils.Tensor("pitch", pitch),
                pb_utils.Tensor("roll", roll),
                pb_utils.Tensor("quality", quality),
                pb_utils.Tensor("age_bracket", age_bracket),
                pb_utils.Tensor("gender", gender),
                pb_utils.Tensor("race", race),
            ]

            responses.append(pb_utils.InferenceResponse(output_tensors=out_tensors))

        return responses

    def finalize(self):
        del self.model

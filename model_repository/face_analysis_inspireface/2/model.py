import os

from insightface.app import FaceAnalysis as InsightFaceAnalysis
import numpy as np
import triton_python_backend_utils as pb_utils


class FaceAnalysisModel:
    def __init__(self):
        # Use CUDA provider first; CPU provider is fallback only.
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        det_size = (
            int(os.getenv("FACE_DET_SIZE_W", "640")),
            int(os.getenv("FACE_DET_SIZE_H", "640")),
        )
        self.det_thr = float(os.getenv("FACE_DET_THR", "0.2"))
        self.app = InsightFaceAnalysis(name="buffalo_l", providers=providers)
        self.app.prepare(ctx_id=0, det_size=det_size)

    def predict(self, image):
        faces = self.app.get(image)
        if not faces:
            return []

        kept = []
        for face in faces:
            det = float(getattr(face, "det_score", 0.0))
            if det >= self.det_thr:
                kept.append(face)
        return kept


class TritonPythonModel:
    def initialize(self, args):
        self.model = FaceAnalysisModel()

    def execute(self, requests):
        responses = []
        for request in requests:
            image = pb_utils.get_input_tensor_by_name(request, "frame").as_numpy()
            frame = image[0] if image.ndim == 4 else image
            frame = np.ascontiguousarray(frame, dtype=np.uint8)

            faces = self.model.predict(frame)

            bboxes = []
            det_scores = []
            embeddings = []
            yaw = []
            pitch = []
            roll = []
            quality = []
            age_bracket = []
            gender = []
            race = []

            for face in faces:
                bbox = np.asarray(getattr(face, "bbox", []), dtype=np.float32).reshape(-1)
                if bbox.size < 4:
                    continue
                emb = np.asarray(getattr(face, "embedding", []), dtype=np.float32).reshape(-1)
                if emb.size != 512:
                    continue

                bboxes.append(bbox[:4].astype(np.int32).tolist())
                det_scores.append(float(getattr(face, "det_score", 0.0)))
                embeddings.append(emb.tolist())

                pose = np.asarray(getattr(face, "pose", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(-1)
                if pose.size >= 3:
                    yaw.append(float(pose[0]))
                    pitch.append(float(pose[1]))
                    roll.append(float(pose[2]))
                else:
                    yaw.append(0.0)
                    pitch.append(0.0)
                    roll.append(0.0)

                quality.append(0.0)
                age = int(getattr(face, "age", -1))
                age_bracket.append(age)
                gender.append(int(getattr(face, "gender", -1)))
                race.append(-1)

            bboxes = np.asarray(bboxes, dtype=np.int32).reshape(-1, 4)
            det_scores = np.asarray(det_scores, dtype=np.float32).reshape(-1)
            embeddings = np.asarray(embeddings, dtype=np.float32).reshape(-1, 512)
            yaw = np.asarray(yaw, dtype=np.float32).reshape(-1)
            pitch = np.asarray(pitch, dtype=np.float32).reshape(-1)
            roll = np.asarray(roll, dtype=np.float32).reshape(-1)
            quality = np.asarray(quality, dtype=np.float32).reshape(-1)
            age_bracket = np.asarray(age_bracket, dtype=np.int32).reshape(-1)
            gender = np.asarray(gender, dtype=np.int32).reshape(-1)
            race = np.asarray(race, dtype=np.int32).reshape(-1)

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

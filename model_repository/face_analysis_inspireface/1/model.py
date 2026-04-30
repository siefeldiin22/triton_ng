import os

import inspireface as isf
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        # IMPORTANT: Copy Megatron from /home/ai-team/microspot-ai/triton-server/models to models/ before launching the server.
        # OR: download the Megatron pack from https://github.com/HyperInspire/InspireFace/releases/download/v1.x/Megatron and place it under models/Megatron.

        if not isf.launch("/models/Megatron"):
            raise RuntimeError(f"Failed to launch InspireFace with pack: /models/Megatron")

        opts = (
            isf.HF_ENABLE_FACE_RECOGNITION
            | isf.HF_ENABLE_FACE_POSE
            | isf.HF_ENABLE_QUALITY
            | isf.HF_ENABLE_FACE_ATTRIBUTE
        )
        self.session = isf.InspireFaceSession(opts, isf.HF_DETECT_MODE_ALWAYS_DETECT)
        self.det_thr = float(os.getenv("FACE_DET_THR", "0.2"))
        self.session.set_detection_confidence_threshold(self.det_thr)

    def execute(self, requests):
        responses = []
        for request in requests:
            image = pb_utils.get_input_tensor_by_name(request, "frame").as_numpy()
            frame = image[0] if image.ndim == 4 else image
            frame = np.ascontiguousarray(frame, dtype=np.uint8)

            faces = self.session.face_detection(frame) or []
            extends = (
                self.session.face_pipeline(frame, faces, isf.HF_ENABLE_QUALITY | isf.HF_ENABLE_FACE_ATTRIBUTE)
                if faces
                else []
            )

            if len(extends) != len(faces):
                extends = [None] * len(faces)

            bboxes, det_scores, embeddings = [], [], []
            yaw, pitch, roll = [], [], []
            quality, age_bracket, gender, race = [], [], [], []

            for f, ext in zip(faces, extends):
                try:
                    x1, y1, x2, y2 = map(int, f.location)
                except Exception:
                    continue

                feat_obj = self.session.face_feature_extract(frame, f)
                if feat_obj is None:
                    continue

                emb = np.asarray(feat_obj, dtype=np.float32).reshape(-1)
                if emb.shape[0] != 512:
                    continue

                bboxes.append([x1, y1, x2, y2])
                det_scores.append(float(getattr(f, "detection_confidence", 0.0)))
                embeddings.append(emb.tolist())

                yaw.append(float(getattr(f, "yaw", 0.0)))
                pitch.append(float(getattr(f, "pitch", 0.0)))
                roll.append(float(getattr(f, "roll", 0.0)))

                if ext is not None:
                    quality.append(float(getattr(ext, "quality_confidence", 0.0)))
                    age_bracket.append(int(getattr(ext, "age_bracket", -1)))
                    gender.append(int(getattr(ext, "gender", -1)))
                    race.append(int(getattr(ext, "race", -1)))
                else:
                    quality.append(0.0)
                    age_bracket.append(-1)
                    gender.append(-1)
                    race.append(-1)

            bboxes_arr = np.asarray(bboxes, dtype=np.int32).reshape(-1, 4)
            det_scores_arr = np.asarray(det_scores, dtype=np.float32).reshape(-1)
            embeddings_arr = np.asarray(embeddings, dtype=np.float32).reshape(-1, 512)

            yaw_arr = np.asarray(yaw, dtype=np.float32).reshape(-1)
            pitch_arr = np.asarray(pitch, dtype=np.float32).reshape(-1)
            roll_arr = np.asarray(roll, dtype=np.float32).reshape(-1)
            quality_arr = np.asarray(quality, dtype=np.float32).reshape(-1)

            age_arr = np.asarray(age_bracket, dtype=np.int32).reshape(-1)
            gender_arr = np.asarray(gender, dtype=np.int32).reshape(-1)
            race_arr = np.asarray(race, dtype=np.int32).reshape(-1)

            out_tensors = [
                pb_utils.Tensor("bboxes", bboxes_arr),
                pb_utils.Tensor("det_scores", det_scores_arr),
                pb_utils.Tensor("embeddings", embeddings_arr),
                pb_utils.Tensor("yaw", yaw_arr),
                pb_utils.Tensor("pitch", pitch_arr),
                pb_utils.Tensor("roll", roll_arr),
                pb_utils.Tensor("quality", quality_arr),
                pb_utils.Tensor("age_bracket", age_arr),
                pb_utils.Tensor("gender", gender_arr),
                pb_utils.Tensor("race", race_arr),
            ]

            responses.append(pb_utils.InferenceResponse(output_tensors=out_tensors))

        return responses

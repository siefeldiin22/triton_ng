"""
anpr_lib/stages/postprocess_stage.py

Post-processing stage:
- Calls your hand-crafted post-processing pipeline (UAE/KSA).
- Converts its output into final (plate_number, plate_code) strings.

Expected inputs:
- texts:  List[List[str]]   (per poly -> beams texts)
- scores: List[List[float]] (per poly -> beams scores)
- polys:  list[list[list[int]]]  (plate coords)

Output:
- (plate_number, plate_code)
"""

from typing import Any, Dict, List, Sequence, Tuple

PlateOut = Tuple[str, str, float, float]


class PostProcessStage:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.region = str(cfg["app"]["region"]).upper()
        self.frame_w, self.frame_h = cfg["iwpod"]["ppdet_input_size"]

        if self.region == "KSA":
            from anpr_lib.post_processing.pipeline import KSAPlatePostProcessor

            self.proc = KSAPlatePostProcessor()
        else:
            from anpr_lib.post_processing.pipeline import UAEPlatePostProcessor

            self.proc = UAEPlatePostProcessor()

    def run_one(
        self,
        texts: List[List[str]],
        scores: List[List[float]],
        polys: Sequence[Sequence[Sequence[int]]],
    ) -> PlateOut:
        """
        Returns:
          plate_number, plate_code, number_score, code_score
        """
        if not polys:
            return "", "", 0.0, 0.0

        out = self.proc.process(
            texts=texts,
            polys=list(polys),
            scores=scores,
            frame_h=self.frame_h,
            frame_w=self.frame_w,
        )

        plate_number = ""
        number_score = 0.0
        plate_code = ""
        code_score = 0.0

        if self.region == "KSA":

            number = out.get("number")
            code = out.get("code")
            if isinstance(number, list) and number:
                plate_number = str(number[0][0])
                try:
                    number_score = float(number[0][2])
                except Exception:
                    number_score = 0.0

            if isinstance(code, list) and code:
                plate_code = str(code[0][0])
                try:
                    code_score = float(code[0][2])
                except Exception:
                    code_score = 0.0

        else:
            number = out.get("number")
            code = out.get("code")
            if isinstance(number, list) and number:
                plate_number = str(number[0][0])
                try:
                    number_score = float(number[0][2])
                except Exception:
                    number_score = 0.0

            if isinstance(code, list) and code:
                plate_code = str(code[0][0])
                try:
                    code_score = float(code[0][2])
                except Exception:
                    code_score = 0.0

        return plate_number, plate_code, float(number_score), float(code_score)

    # Keep backward compatibility (single plate API)
    def run(
        self,
        texts: List[List[str]],
        scores: List[List[float]],
        polys: Sequence[Sequence[Sequence[int]]],
    ) -> PlateOut:
        return self.run_one(texts, scores, polys)

    def run_batch_plates(
        self,
        texts_pp: List[List[List[str]]],
        scores_pp: List[List[List[float]]],
        polys_pp: List[Sequence[Sequence[Sequence[int]]]],
    ) -> List[PlateOut]:
        """
        Batched postprocess across plates.

        Inputs are aligned by plate index:
          texts_pp[i], scores_pp[i], polys_pp[i] correspond to the same plate.

        Returns list aligned with plate index (len == num_plates).
        """
        P = len(polys_pp)
        if len(texts_pp) != P or len(scores_pp) != P:
            raise ValueError(
                f"Batch mismatch: len(texts_pp)={len(texts_pp)}, len(scores_pp)={len(scores_pp)}, len(polys_pp)={P}"
            )

        outs: List[PlateOut] = []
        for t, s, p in zip(texts_pp, scores_pp, polys_pp):
            outs.append(self.run_one(t, s, p))
        return outs

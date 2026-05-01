"""
anpr_lib.stages

Pipeline stages used by the Triton ANPR orchestrator.
"""

from .iwpod_stage_batch import IwpodStage
from .ppdet_stage_batch import PPDetStage
from .trocr_stage_batch import TrOCRStage
from .fast_plate_ocr_stage_batch import FastPlateOCRStage
from .postprocess_stage_batch import PostProcessStage

__all__ = ["IwpodStage", "PPDetStage", "TrOCRStage", "FastPlateOCRStage", "PostProcessStage"]

"""
model.py

Triton Python backend entrypoint for ANPR orchestrator.
Loads YAML, builds ANPRPipeline, delegates execute().
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List
import triton_python_backend_utils as pb_utils
import yaml


class TritonPythonModel:
    def initialize(self, args: Dict[str, str]) -> None:
        repo = args["model_repository"]
        name = args["model_name"]
        ver = args["model_version"]
        device_id = int(args["model_instance_device_id"])
        ver_dir = os.path.join(repo, name, ver)

        # make anpr_lib importable
        if ver_dir not in sys.path:
            sys.path.insert(0, ver_dir)

        model_dir = Path(__file__).resolve().parent  # /model_repository/anpr_pipeline/1
        cfg_path = model_dir / "anpr.yaml"

        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config: {cfg_path}")

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        from anpr_lib.pipeline_batch import ANPRPipeline

        # Keep device propagation for optional TrOCR backend.
        if "trocr" in cfg and isinstance(cfg["trocr"], dict):
            cfg["trocr"]["device_id"] = device_id
        self.pipeline = ANPRPipeline(cfg)

    def execute(
        self, requests: List[pb_utils.InferenceRequest]
    ) -> List[pb_utils.InferenceResponse]:
        return self.pipeline.execute(requests)

    def finalize(self) -> None:
        self.pipeline = None

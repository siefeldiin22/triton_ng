import argparse
import os
import subprocess
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, SiglipTextModel, SiglipVisionModel


ROOT = Path(__file__).resolve().parents[2]
TMP_DIR = ROOT / "model_export_scripts" / "exported_models"
DEVICE_INDEX = 0

_PRECISION_FLAGS: dict[str, list[str]] = {
    "fp32":  [],
    "fp16":  ["--fp16"],
    "fp8":   ["--fp8"],
    "int8":  ["--int8"],
    "int16": ["--int16"],
}

_FAST_TRT_FLAGS = [
    "--builderOptimizationLevel=0",
    "--minTiming=1",
    "--avgTiming=1",
]


def run_cmd(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
    return result


def export_siglip_text(model_id, output_trt_path, precision: str = "fp16"):
    class SigLIPTextEncoder(nn.Module):
        def __init__(self, _model_id):
            super().__init__()
            self.model = SiglipTextModel.from_pretrained(_model_id)

        def forward(self, input_ids):
            text_embeds = self.model(input_ids=input_ids).pooler_output
            return text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = SigLIPTextEncoder(model_id).eval().cpu()

    sample_texts = ["a photo of a person", "a photo of a vehicle"]
    input_ids = tokenizer(text=sample_texts, padding="max_length", max_length=64, return_tensors="pt").input_ids

    onnx_path = TMP_DIR / f"{output_trt_path.stem}.onnx"
    torch.onnx.export(
        model=model,
        args=(input_ids,),
        f=str(onnx_path),
        dynamo=False,
        input_names=["input_ids"],
        output_names=["text_embeds"],
        dynamic_axes={"input_ids": {0: "num_labels"}, "text_embeds": {0: "num_labels"}},
    )

    output_trt_path.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "trtexec",
            f"--onnx={onnx_path}",
            "--minShapes=input_ids:2x64",
            "--optShapes=input_ids:256x64",
            "--maxShapes=input_ids:512x64",
            f"--saveEngine={output_trt_path}",
            f"--device={DEVICE_INDEX}",
            "--skipInference",
            *_PRECISION_FLAGS.get(precision, ["--fp16"]),
            *(_FAST_TRT_FLAGS if os.environ.get("TRT_FAST_MODE") == "1" else []),
        ]
    )


def export_siglip_vision(model_id, output_trt_path, precision: str = "fp16"):
    class SigLIPVisionEncoder(nn.Module):
        def __init__(self, _model_id):
            super().__init__()
            self.model = SiglipVisionModel.from_pretrained(_model_id).vision_model

        def forward(self, pixel_values):
            image_embeds = self.model(pixel_values=pixel_values).pooler_output
            return image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)

    processor = AutoProcessor.from_pretrained(model_id)
    model = SigLIPVisionEncoder(model_id).eval().cpu()

    image = Image.new("RGB", (384, 384), color=(127, 127, 127))
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    onnx_path = TMP_DIR / f"{output_trt_path.stem}.onnx"
    torch.onnx.export(
        model=model,
        args=(pixel_values,),
        f=str(onnx_path),
        dynamo=False,
        input_names=["pixel_values"],
        output_names=["pooler_output"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "pooler_output": {0: "batch_size"}},
    )

    output_trt_path.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "trtexec",
            f"--onnx={onnx_path}",
            "--minShapes=pixel_values:1x3x384x384",
            "--optShapes=pixel_values:4x3x384x384",
            "--maxShapes=pixel_values:16x3x384x384",
            f"--saveEngine={output_trt_path}",
            f"--device={DEVICE_INDEX}",
            "--skipInference",
            *_PRECISION_FLAGS.get(precision, ["--fp16"]),
            *(_FAST_TRT_FLAGS if os.environ.get("TRT_FAST_MODE") == "1" else []),
        ]
    )


def main():
    parser = argparse.ArgumentParser(description="Export SigLIP TensorRT engines.")
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "fp8", "int8", "int16"],
        default="fp16",
        help="TensorRT engine precision (default: fp16).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast TensorRT build mode (lower optimization/timing iterations).",
    )
    args = parser.parse_args()
    if args.fast:
        os.environ["TRT_FAST_MODE"] = "1"
    precision = args.precision

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    text_v1 = ROOT / "model_repository" / "siglip_text" / "1" / "hf_siglip_text_encoder.trt"
    text_v2 = ROOT / "model_repository" / "siglip_text_v2" / "1" / "siglip_text_v2.trt"
    vision_v1 = ROOT / "model_repository" / "siglip_vision_v1" / "1" / "siglip_vision_v1.trt"
    vision_v2 = ROOT / "model_repository" / "siglip_vision_v2" / "1" / "siglip_vision_v2.trt"

    # export_siglip_text("google/siglip-so400m-patch14-384", text_v1, precision)
    # export_siglip_text("google/siglip2-large-patch16-384", text_v2, precision)
    
    # export_siglip_vision("google/siglip2-large-patch16-384", vision_v2, precision)
    export_siglip_vision("google/siglip-so400m-patch14-384", vision_v1, precision)

    # Reuse v1 vision engine for pipeline aliases expected by config files.
    # siglip_vision_alias = ROOT / "model_repository" / "siglip_vision" / "1" / "hf_siglip_vision_encoder_fp16.trt"
    siglip_step2_alias = ROOT / "model_repository" / "siglip_step=2_embeddings" / "1" / "siglip_vision_v1.trt"

    # siglip_vision_alias.parent.mkdir(parents=True, exist_ok=True)
    siglip_step2_alias.parent.mkdir(parents=True, exist_ok=True)

    # siglip_vision_alias.write_bytes(vision_v1.read_bytes())
    siglip_step2_alias.write_bytes(vision_v1.read_bytes())

    print("SigLIP exports complete.")


if __name__ == "__main__":
    main()

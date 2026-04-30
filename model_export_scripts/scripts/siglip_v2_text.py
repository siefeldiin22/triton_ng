import subprocess

import torch
import torch.nn as nn
from transformers import SiglipTextModel, AutoTokenizer, SiglipTextModel
MODEL_NAME = "siglip2-large-patch16-384"
MODEL_ID = f"google/{MODEL_NAME}"
class SigLIPTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SiglipTextModel.from_pretrained(MODEL_ID)

    def forward(self, input_ids):
        text_embeds = self.model(input_ids=input_ids).pooler_output
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
        return text_embeds


device = torch.device("cuda", 1)

print("Loading Pytorch models...")
pt_text_enc = SigLIPTextEncoder().eval().to(device)

processor = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

texts = ["a photo of 2 cats", "a photo of 2 dogs"]
input_ids = processor(text=texts, padding="max_length", return_tensors="pt", max_length=64).to(device).input_ids
print("input_ids: ", input_ids)

print("Exporting text model to ONNX...")
torch.onnx.export(
    model=pt_text_enc,
    args=(input_ids,),
    f=f"./exported_models/text_{MODEL_NAME}.onnx",
    input_names=["input_ids"],
    output_names=["text_embeds"],
    dynamic_axes={"input_ids": {0: "num_labels"}, "text_embeds": {0: "num_labels"}},
)
torch.cuda.empty_cache()

text_results = subprocess.run(
    [
        "trtexec",
        f"--onnx=./exported_models/text_{MODEL_NAME}.onnx",
        "--minShapes=input_ids:2x64",
        "--optShapes=input_ids:256x64",
        "--maxShapes=input_ids:512x64",
        "--saveEngine=./exported_models/text_{MODEL_ID}.trt",
        f"--device={device.index}",
        "--skipInference",
    ],
    capture_output=True,
    text=True,
    check=True,
)
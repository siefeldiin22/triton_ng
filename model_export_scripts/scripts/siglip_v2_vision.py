import subprocess

import requests
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, SiglipVisionModel
device = torch.device("cuda", 1)
MODEL_ID = "siglip2-large-patch16-384"
MODEL_NAME = "google/"+MODEL_ID
class SigLIP2VisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SiglipVisionModel.from_pretrained(MODEL_NAME)
    @torch.inference_mode()
    def forward(self, pixel_values):

        image_embeds = self.model(pixel_values).pooler_output
        # print(image_embeds.shape)
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        return image_embeds

print("Loading Pytorch models...")
# pt_vision_enc = SigLIP2VisionEncoder().eval().to(device)
pt_vision_enc = SigLIP2VisionEncoder().eval().to(device)
processor = AutoProcessor.from_pretrained("google/siglip2-large-patch16-384")

image = Image.open(requests.get("http://images.cocodataset.org/val2017/000000039769.jpg", stream=True).raw)
pixel_values = processor(images=image,return_tensors="pt").to(device).pixel_values
# pv  = batch.get("pixel_values")
# pam = batch.get("pixel_attention_mask")
# ss  = batch.get("spatial_shapes")

pt_vision_enc.forward(pixel_values)

print("Exporting vision model to ONNX...")
torch.onnx.export(
    model=pt_vision_enc,
    args=(pixel_values),
    f=f"./exported_models/vision_{MODEL_ID}.onnx",
    input_names=["pixel_values"],
    output_names=["pooler_output"],
    dynamic_axes={"pixel_values": {0: "batch_size"}}
)
torch.cuda.empty_cache()
print("Converting vision model to TensorRT...")

vision_result = subprocess.run(
    [
        "trtexec",
        f"--onnx=./exported_models/vision_{MODEL_ID}.onnx",
        "--minShapes=pixel_values:1x3x384x384",
        "--optShapes=pixel_values:1x3x384x384",
        "--maxShapes=pixel_values:8x3x384x384",
        f"--saveEngine=./exported_models/vision_{MODEL_ID}.trt",
        f"--device={device.index}",
        "--skipInference",
    ],
    capture_output=True,
    text=True,
    check=True,
)
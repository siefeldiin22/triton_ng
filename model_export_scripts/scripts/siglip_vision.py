import logging
import subprocess

import torch
import torch.nn as nn
from environment_info import log_environment_info
from transformers import SiglipProcessor, SiglipVisionModel
from transformers.image_utils import load_image

logging.basicConfig(
    filename="siglip_vision_export_agx_r364.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

log_environment_info(0, logger)


class SigLIPVisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SiglipVisionModel.from_pretrained("google/siglip-so400m-patch14-384").vision_model

    def forward(self, pixel_values):
        # pixel_values: (B, 3, 384, 384)
        image_embeds = self.model(pixel_values=pixel_values).pooler_output
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        return image_embeds


device = torch.device("cuda", 0)

logger.info("Loading PyTorch model...")
pt_vision_enc = SigLIPVisionEncoder().eval().to(device)

logger.info("Loading processor...")
processor = SiglipProcessor.from_pretrained("google/siglip-so400m-patch14-384", use_fast=True)

image = load_image("http://images.cocodataset.org/val2017/000000039769.jpg")
pixel_values = processor(images=image, return_tensors="pt").to(device).pixel_values

onnx_path = "./exported_models/siglip_vision_v1.onnx"
trt_path = "./exported_models/siglip_vision_v1.trt"

logger.info("Exporting vision model to ONNX...")
torch.onnx.export(
    model=pt_vision_enc,
    args=(pixel_values,),
    f=onnx_path,
    dynamo=False,
    input_names=["pixel_values"],
    output_names=["pooler_output"],
    dynamic_axes={"pixel_values": {0: "batch_size"}, "pooler_output": {0: "batch_size"}},
)
torch.cuda.empty_cache()

logger.info("Converting vision model to TensorRT...")
vision_result = subprocess.run(
    [
        "trtexec",
        f"--onnx={onnx_path}",
        "--minShapes=pixel_values:1x3x384x384",
        "--optShapes=pixel_values:4x3x384x384",
        "--maxShapes=pixel_values:16x3x384x384",
        f"--saveEngine={trt_path}",
        "--fp16",
        "--noDataTransfers",
        "--useCudaGraph",
        "--useSpinWait",
        f"--device={device.index}",
    ],
    capture_output=True,
    text=True,
    check=True,
)
logger.info(vision_result.stdout)
logger.info(vision_result.stderr)

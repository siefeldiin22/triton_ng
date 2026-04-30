import logging
import subprocess

import torch
import torch.nn as nn
from environment_info import log_environment_info
from transformers import SiglipProcessor, SiglipTextModel
from trt_inf import TRTInference

logging.basicConfig(
    filename="siglip_text_export_agx_r364.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

log_environment_info(0, logger)


class SigLIPTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SiglipTextModel.from_pretrained("google/siglip-so400m-patch14-384").text_model

    def forward(self, input_ids):
        text_embeds = self.model(input_ids=input_ids).pooler_output
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
        return text_embeds


device = torch.device("cuda", 0)

logger.info("Loading Pytorch models...")
pt_text_enc = SigLIPTextEncoder().eval().to(device)

processor = SiglipProcessor.from_pretrained("google/siglip-so400m-patch14-384", use_fast=True)

texts = ["a photo of 2 cats", "a photo of 2 dogs"]
input_ids = processor(text=texts, padding="max_length", return_tensors="pt").to(device).input_ids

logger.info("Exporting text model to ONNX...")
torch.onnx.export(
    model=pt_text_enc,
    args=(input_ids,),
    f="./exported_models/hf_siglip_text_encoder.onnx",
    dynamo=False,
    input_names=["input_ids"],
    output_names=["text_embeds"],
    dynamic_axes={"input_ids": {0: "num_labels"}, "text_embeds": {0: "num_labels"}},
)
torch.cuda.empty_cache()

logger.info("Converting text model to TensorRT...")

try:
    text_result = subprocess.run(
        [
            "trtexec",
            "--onnx=./exported_models/hf_siglip_text_encoder.onnx",
            "--minShapes=input_ids:2x64",
            "--optShapes=input_ids:256x64",
            "--maxShapes=input_ids:512x64",
            "--saveEngine=./exported_models/hf_siglip_text_encoder.trt",
            f"--device={device.index}",
            "--skipInference",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
except subprocess.CalledProcessError as e:
    logger.info(e.stdout)
    logger.info(e.stderr)
    exit(1)

logger.info(text_result.stdout)
logger.info(text_result.stderr)

logger.info("=" * 40)

logger.info("Benchmarking TensorRT text model...")

try:
    benchmark_result = subprocess.run(
        [
            "trtexec",
            "--loadEngine=./exported_models/hf_siglip_text_encoder.trt",
            f"--device={device.index}",
            "--shapes=input_ids:256x64",
            "--noDataTransfers",
            "--useCudaGraph",
            "--useSpinWait",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
except subprocess.CalledProcessError as e:
    logger.info(e.stdout)
    logger.info(e.stderr)
    exit(1)

logger.info(benchmark_result.stdout)
logger.info(benchmark_result.stderr)

logger.info("=" * 40)

logger.info("Random input evaluation...")
input_ids = {"input_ids": torch.randint(0, processor.tokenizer.vocab_size, (512, 64), dtype=torch.long).to(device)}

trt_model = TRTInference("./exported_models/hf_siglip_text_encoder.trt")

with torch.inference_mode():
    pt_output = pt_text_enc(**input_ids)

trt_output = trt_model(input_ids).text_embeds

sim = nn.functional.cosine_similarity(pt_output, trt_output, dim=-1)
logger.info(f"mean cosine similarity: {sim.mean():g}")
logger.info(f"std  cosine similarity: {sim.std():g}")
logger.info(f"min  cosine similarity: {sim.min():g}")

import argparse
import logging
import os
import pprint
import subprocess
from pathlib import Path

try:
    import av
except ImportError:
    av = None
import torch
import torchvision.transforms.v2 as v2
from environment_info import log_environment_info
from safetensors.torch import load_model
from torch.utils.data import DataLoader, Dataset
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryConfusionMatrix,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
)
from transformers import AutoConfig, AutoModel
from trt_inf import TRTInference

logging.basicConfig(
    filename="videomaev2_distill_export_agx_r364.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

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


def get_export_device():
    """Use CUDA when supported by the current PyTorch build; otherwise fall back to CPU."""
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available for PyTorch; falling back to CPU for ONNX export.")
        return torch.device("cpu")

    major, _ = torch.cuda.get_device_capability(0)
    if major >= 10:
        logger.warning(
            "Detected a GPU architecture newer than this PyTorch build supports; "
            "falling back to CPU for ONNX export."
        )
        return torch.device("cpu")

    return torch.device("cuda", 0)

# get weights from:
# scp mohammed.salti@10.20.0.30:/home/ai-team/microspot-ai/police-deployment/triton_server/notebooks/scene-analysis-finetuning/models/VideoMAEv2-Base_torchdistill_run_2_epoch-25.safetensors .
# scp mohammed.salti@10.20.0.30:/home/ai-team/microspot-ai/police-deployment/triton_server/notebooks/scene-analysis-finetuning/models/VideoMAEv2-Base_torchdistill_epoch-23.safetensors .
# scp mohammed.salti@10.20.0.30:/home/ai-team/microspot-ai/police-deployment/triton_server/notebooks/scene-analysis-finetuning/models/VideoMAEv2-Base_torchdistill_epoch-13.safetensors .

# evaluation data:
# /home/ai-team/microspot-ai/police-deployment/triton_server/notebooks/data/dataset_1/dt4/val/
# mkdir -p videomaev2_dt4/fight/ videomaev2_dt4/idle/
# scp mohammed.salti@10.20.0.30:/home/ai-team/microspot-ai/police-deployment/triton_server/notebooks/data/dataset_1/dt4/val/fight/* ./videomaev2_dt4/fight/
# scp mohammed.salti@10.20.0.30:/home/ai-team/microspot-ai/police-deployment/triton_server/notebooks/data/dataset_1/dt4/val/idle/* ./videomaev2_dt4/idle/


class VideoMAEv2Transform(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.resize = v2.Resize((224, 224), interpolation=v2.InterpolationMode.BILINEAR)
        self.to_dtype = v2.ToDtype(torch.float32, scale=True)
        self.normalize = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def forward(self, frames):
        x = self.resize(frames)
        x = self.to_dtype(x)
        x = self.normalize(x)
        return x


class VideoDataset(Dataset):
    def __init__(self, path, transform=None):
        self.transform = transform
        self.videos = sorted(Path(path).glob("**/*.mp4"))

        if self.transform:
            _ = self.transform(torch.randn(16, 3, 224, 224))

    def load_video(self, video_path):
        if av is None:
            raise RuntimeError("Evaluation requires PyAV. Install package 'av' first.")
        container = av.open(video_path)
        frames = []
        for frame in container.decode(video=0):
            frames.append(torch.from_numpy(frame.to_rgb().to_ndarray()))
        video = torch.stack(frames)  # (T, H, W, C)
        video = video.permute(0, 3, 1, 2)  # (T, C, H, W)

        if len(video) < 16:
            padding = video[[-1]].repeat(16 - len(video), 1, 1, 1)
            video = torch.cat([video, padding], dim=0)
        elif len(video) > 16:
            video = video[:16]

        container.close()
        return video

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        video_path = self.videos[idx]
        video = self.load_video(video_path)  # (T, C, H, W)
        if self.transform:
            video = self.transform(video).permute(1, 0, 2, 3)  # (C, T, H, W) for VideoMAEv2

        label = 0 if video_path.parent.name == "fight" else 1

        return video, label


class VideoMAEv2Distill(torch.nn.Module):
    def __init__(self):
        super().__init__()
        config = AutoConfig.from_pretrained("OpenGVLab/VideoMAEv2-Base", trust_remote_code=True)
        self.backbone = AutoModel.from_pretrained("OpenGVLab/VideoMAEv2-Base", config=config, trust_remote_code=True)
        self.classifier = torch.nn.Linear(768, 2)

    def forward(self, pixel_values):
        return self.classifier(self.backbone(pixel_values))


def run_export(device_index, export_dir, model_name, precision: str = "fp16", batch_size: int = 16):
    """Export the model to ONNX and then to TensorRT."""
    device = get_export_device()
    logger.info(f"Using device for ONNX export: {device}")
    logger.info("Loading VideoMAEv2 model...")
    pt_model = VideoMAEv2Distill().to(device).eval()
    inputs = torch.randn(batch_size, 3, 16, 224, 224).to(device)
    logger.info("Model loaded.")

    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    base_model_path = export_path / Path(model_name).stem
    onnx_path = base_model_path.with_suffix(".onnx")
    trt_path = base_model_path.with_suffix(".trt")

    logger.info(f"Exporting model to ONNX: {onnx_path}")
    torch.onnx.export(
        pt_model.cpu(),
        args=(inputs.cpu(),),
        f=str(onnx_path),
        dynamo=False,
        verbose=False,
        input_names=["pixel_values"],
        output_names=["scores"],
        dynamic_axes={"pixel_values": {0: "batch_size"}, "scores": {0: "batch_size"}},
    )
    logger.info("ONNX export complete.")
    logger.info("=" * 100)

    torch.cuda.empty_cache()

    logger.info(f"Building TensorRT engine: {trt_path}")
    export_result = subprocess.run(
        [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={trt_path}",
            "--minShapes=pixel_values:1x3x16x224x224",
            f"--optShapes=pixel_values:{batch_size}x3x16x224x224",
            f"--maxShapes=pixel_values:{batch_size}x3x16x224x224",
            f"--device={device_index}",
            "--skipInference",
            *_PRECISION_FLAGS.get(precision, ["--fp16"]),
            *(_FAST_TRT_FLAGS if os.environ.get("TRT_FAST_MODE") == "1" else []),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(export_result.stdout)
    print(export_result.stderr)
    logger.info("TensorRT engine build complete.")
    logger.info("=" * 100)
    return pt_model, trt_path


def run_benchmark(trt_path, device_index):
    """Run performance benchmark on the TensorRT model."""
    logger.info("Running performance benchmark...")
    performance_benchmark = subprocess.run(
        [
            "trtexec",
            "--noDataTransfers",
            "--useCudaGraph",
            "--useSpinWait",
            f"--device={device_index}",
            f"--loadEngine={trt_path}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    logger.info(performance_benchmark.stdout)
    logger.info(performance_benchmark.stderr)
    logger.info("Performance benchmark complete.")
    logger.info("=" * 100)


def run_evaluation(trt_path, pt_model, device_index):
    """Evaluate the TensorRT model accuracy against the PyTorch model on random data."""
    from tqdm.auto import tqdm

    logger.info("Evaluating TensorRT model accuracy against PyTorch model...")
    device = torch.device("cuda", device_index)

    trt_model = TRTInference(trt_path, device=device)

    videomaev2_transform = VideoMAEv2Transform()
    videomaev2_transform_compiled = torch.compile(
        videomaev2_transform, fullgraph=True, dynamic=False, mode="reduce-overhead"
    )

    dataset = VideoDataset("./videomaev2_dt4/", transform=videomaev2_transform_compiled)
    dataloader = DataLoader(
        dataset, batch_size=1, shuffle=False, pin_memory=True, num_workers=4, multiprocessing_context="spawn"
    )

    pt_metrics = MetricCollection(
        [
            BinaryAccuracy(),
            BinaryPrecision(),
            BinaryRecall(),
            BinaryF1Score(),
            BinaryAUROC(),
            BinaryConfusionMatrix(),
        ]
    )

    trt_metrics = MetricCollection(
        [
            BinaryAccuracy(),
            BinaryPrecision(),
            BinaryRecall(),
            BinaryF1Score(),
            BinaryAUROC(),
            BinaryConfusionMatrix(),
        ]
    )

    pt_results = []
    for x, y in tqdm(dataloader):
        x = x.to(device)
        with torch.inference_mode():
            pt_out = pt_model(x).cpu()
        pt_results.append(pt_out)
        pt_metrics.update(preds=pt_out.softmax(-1)[:, 1], target=y)

    trt_results = []
    for x, y in tqdm(dataloader):
        x = x.to(device)
        trt_out = trt_model({"pixel_values": x}).scores.cpu()
        trt_results.append(trt_out)
        trt_metrics.update(preds=trt_out.softmax(-1)[:, 1], target=y)

    pt_results = torch.cat(pt_results)
    trt_results = torch.cat(trt_results)

    torch.save(pt_results, "./exported_models/videomaev2_distill_videomaev2_dt4_pt_results.pt")
    torch.save(trt_results, "./exported_models/videomaev2_distill_videomaev2_dt4_trt_results.pt")

    pt_metrics = pt_metrics.compute()
    trt_metrics = trt_metrics.compute()

    logger.info("PyTorch Model Metrics:")
    logger.info(pprint.pformat(pt_metrics))

    logger.info("=" * 50)

    logger.info("TensorRT Model Metrics:")
    logger.info(pprint.pformat(trt_metrics))

    logger.info("=" * 50)

    logger.info("Comparing TensorRT results to PyTorch results...")
    accuracy = (trt_results.softmax(-1).argmax(-1) == pt_results.softmax(-1).argmax(-1)).float().mean()
    logger.info(f"Predictions are identical: {accuracy.item() * 100:.2f}%")
    difference = (trt_results.softmax(-1)[:, 1] - pt_results.softmax(-1)[:, 1]).abs()
    logger.info(f"Average probability difference: {difference.mean().item():.6f}")
    logger.info(f"With standard deviation: {difference.std().item():.6f}")
    logger.info(f"Maximum probability difference: {difference.max().item():.6f}")
    logger.info("Evaluation complete.")


def main(device_index, export_dir, model_name, actions, precision: str = "fp16", batch_size: int = 16):
    log_environment_info(device_index, logger)

    pt_model = None
    trt_path = None

    if "export" in actions:
        pt_model, trt_path = run_export(device_index, export_dir, model_name, precision, batch_size=batch_size)
        print(trt_path)
    if "benchmark" in actions:
        if trt_path is None:
            trt_path = Path(export_dir) / Path(model_name).with_suffix(".trt")
        run_benchmark(trt_path, device_index)

    if "evaluation" in actions:
        device = torch.device("cuda", device_index)
        if pt_model is None:
            logger.info("Loading VideoMAEv2 model for evaluation...")
            pt_model = VideoMAEv2Distill().to(device).eval()
            load_model(pt_model, "./VideoMAEv2-Base_torchdistill_run_2_epoch-25.safetensors", device=device.index)
            logger.info("Model loaded.")
        if trt_path is None:
            trt_path = Path(export_dir) / Path(model_name).with_suffix(".trt")
        run_evaluation(trt_path, pt_model.to(device), device_index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0, help="CUDA device index to use for export and benchmarking")
    parser.add_argument("--export_dir", type=str, default="./exported_models/", help="Directory to save exported models")
    parser.add_argument(
        "--model_name", type=str, default="videomaev2_distill_amp", help="Name for the exported ONNX and TRT models"
    )
    parser.add_argument(
        "--actions",
        nargs="*",
        choices=["export", "benchmark", "evaluation"],
        default=["export", "benchmark", "evaluation"],
        help="Actions to perform. If not specified, all actions are run.",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "fp8", "int8", "int16"],
        default="fp16",
        help="TensorRT engine precision (default: fp16).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="TensorRT optimization/profile batch size for export (default: 16).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Enable fast TensorRT build mode (lower optimization/timing iterations).",
    )
    args = parser.parse_args()

    if args.fast:
        os.environ["TRT_FAST_MODE"] = "1"

    actions = args.actions
    if not actions:
        actions = ["export", "benchmark", "evaluation"]

    main(args.device, args.export_dir, args.model_name, actions, precision=args.precision, batch_size=args.batch_size)

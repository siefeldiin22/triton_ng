import argparse
import logging
import os
import pprint
import shutil
import subprocess
from pathlib import Path

import torch
from attr_dict import AttrDict
from environment_info import log_environment_info
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, DFineForObjectDetection
from trt_inf import TRTInference

logging.basicConfig(
    filename="dfine_export_agx_r364.log",
    filemode="w",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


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


def get_trtexec_binary():
    """Resolve trtexec path from env var or PATH."""
    trtexec_path = os.environ.get("TRTEXEC_PATH") or shutil.which("trtexec")
    if trtexec_path is None:
        raise FileNotFoundError(
            "trtexec not found. Install TensorRT and add trtexec to PATH, "
            "or set TRTEXEC_PATH to the trtexec executable path."
        )
    return trtexec_path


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


class DFINE_Model(torch.nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.model = DFineForObjectDetection.from_pretrained(model_name)

    def forward(self, pixel_values):
        results = self.model(pixel_values=pixel_values)
        return AttrDict({"logits": results.logits, "pred_boxes": results.pred_boxes})


def run_export(device_index, export_dir, model_name, precision: str = "fp16"):
    """Export the model to ONNX and then to TensorRT."""
    device = get_export_device()
    logger.info(f"Using device for ONNX export: {device}")
    logger.info("Loading DFINE model...")
    pt_model = DFINE_Model("ustc-community/dfine-xlarge-obj365").eval().to(device)
    inputs = torch.randn(1, 3, 640, 640).to(device)
    logger.info("Model loaded.")

    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    base_model_path = export_path / Path(model_name).stem
    onnx_path = base_model_path.with_suffix(".onnx")
    trt_path = base_model_path.with_suffix(".trt")

    logger.info(f"Exporting model to ONNX: {onnx_path}")
    torch.onnx.export(
        pt_model,
        args=(inputs,),
        f=str(onnx_path),
        dynamo=False,
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "pred_boxes": {0: "batch_size"},
        },
    )
    logger.info("ONNX export complete.")
    logger.info("=" * 100)

    logger.info(f"Building TensorRT engine: {trt_path}")
    trtexec_bin = get_trtexec_binary()
    export_result = subprocess.run(
        [
            trtexec_bin,
            f"--onnx={onnx_path}",
            f"--saveEngine={trt_path}",
            "--minShapes=pixel_values:1x3x640x640",
            "--optShapes=pixel_values:4x3x640x640",
            "--maxShapes=pixel_values:16x3x640x640",
            f"--device={device_index}",
            "--skipInference",
            *_PRECISION_FLAGS.get(precision, ["--fp16"]),
            *(_FAST_TRT_FLAGS if os.environ.get("TRT_FAST_MODE") == "1" else []),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    logger.info(export_result.stdout)
    logger.info(export_result.stderr)
    logger.info("TensorRT engine build complete.")
    logger.info("=" * 100)
    return pt_model, trt_path


def run_benchmark(trt_path, device_index):
    """Run performance benchmark on the TensorRT model."""
    logger.info("Running performance benchmark...")
    trtexec_bin = get_trtexec_binary()
    performance_benchmark = subprocess.run(
        [
            trtexec_bin,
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
    """Evaluate the TensorRT model accuracy against the PyTorch model."""
    logger.info("Evaluating TensorRT model accuracy against PyTorch model...")

    try:
        from torchmetrics.detection import MeanAveragePrecision
    except ImportError as exc:
        raise RuntimeError(
            "Evaluation requires torchmetrics. Install it with: pip install torchmetrics"
        ) from exc

    device = torch.device("cuda", device_index)

    processor = AutoImageProcessor.from_pretrained("ustc-community/dfine-xlarge-obj365", use_fast=True)

    class EvalDataset(Dataset):
        def __init__(self, images_path):
            super().__init__()
            self.images = sorted(Path(images_path).glob("*.jpg"))

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            image = Image.open(self.images[idx]).convert("RGB")
            target_size = torch.tensor([image.size[::-1]])
            inputs = processor(images=image, return_tensors="pt")
            return inputs, target_size

    cwd = Path(__file__).parent.resolve()
    dataset = EvalDataset(cwd / "dfine_eval_images")
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, pin_memory=True, num_workers=4)

    pt_predictions = []
    for inputs, target_size in tqdm(dataloader, desc="Processing images for PT outputs"):
        inputs = {k: v.squeeze(0).to(device) for k, v in inputs.items()}
        target_size = target_size.to(device).squeeze(0)

        with torch.inference_mode():
            pt_predictions.append(
                processor.post_process_object_detection(
                    AttrDict(pt_model(**inputs)), target_sizes=target_size, threshold=0.5
                )
            )

    del pt_model
    torch.cuda.empty_cache()

    trt_model = TRTInference(trt_path, device=device)
    trt_predictions = []
    for inputs, target_size in tqdm(dataloader, desc="Processing images"):
        inputs = {k: v.squeeze(0).to(device) for k, v in inputs.items()}
        target_size = target_size.to(device).squeeze(0)

        trt_predictions.append(
            processor.post_process_object_detection(
                AttrDict(trt_model(inputs)), target_sizes=target_size, threshold=0.5
            )
        )
        torch.cuda.empty_cache()

    del trt_model
    torch.cuda.empty_cache()

    metric = MeanAveragePrecision(
        iou_type="bbox", box_format="xyxy", class_metrics=True, max_detection_thresholds=[1, 100, 300]
    )
    for trt_pred, pt_pred in zip(trt_predictions, pt_predictions):
        metric.update(preds=trt_pred, target=pt_pred)
    evaluation_result = metric.compute()

    logger.info(pprint.pformat(evaluation_result, sort_dicts=False, indent=4))

    logger.info("Evaluation complete.")


def main(device_index, export_dir, model_name, actions, precision: str = "fp16"):
    log_environment_info(device_index, logger)

    pt_model = None
    trt_path = None

    if "export" in actions:
        pt_model, trt_path = run_export(device_index, export_dir, model_name, precision)

    if "benchmark" in actions:
        if trt_path is None:
            trt_path = Path(export_dir) / Path(model_name).with_suffix(".trt")
        run_benchmark(trt_path, device_index)

    if "evaluation" in actions:
        if pt_model is None:
            logger.info("Loading DFINE model for evaluation...")
            device = torch.device("cuda", device_index)
            pt_model = DFINE_Model("ustc-community/dfine-xlarge-obj365").eval().to(device)
            logger.info("Model loaded.")
        if trt_path is None:
            trt_path = Path(export_dir) / Path(model_name).with_suffix(".trt")
        run_evaluation(trt_path, pt_model, device_index)


if __name__ == "__main__":
    cwd = Path(__file__).parent.resolve()
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0, help="CUDA device index to use for export and benchmarking")
    parser.add_argument(
        "--export_dir", type=str, default=str(cwd / "exported_models"), help="Directory to save exported models"
    )
    parser.add_argument(
        "--model_name", type=str, default="dfine-xlarge-obj365", help="Name for the exported ONNX and TRT models"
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

    main(args.device, args.export_dir, args.model_name, actions, precision=args.precision)

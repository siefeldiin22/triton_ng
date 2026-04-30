"""
Utility module for collecting GPU and deep learning environment information.
Used for logging TensorRT model compatibility requirements.
"""

import subprocess
import sys
from typing import Dict


def get_environment_info(device_index: int = 0) -> Dict[str, str]:
    """
    Collect comprehensive GPU and deep learning environment information.

    This information is critical for TensorRT model portability - engines built
    on one machine can only run on another if key requirements match:
    - GPU Architecture (compute capability)
    - TensorRT version (same major version)
    - CUDA version (compatible versions)
    - cuDNN version

    Args:
        device_index: CUDA device index to query (default: 0)

    Returns:
        Dictionary containing environment information with keys:
        - gpu_name: GPU model name
        - gpu_architecture: GPU architecture name (e.g., Ampere, Turing)
        - compute_capability: GPU compute capability (e.g., 8.6)
        - cuda_runtime_version: CUDA runtime version
        - cuda_driver_version: CUDA driver version
        - driver_version: NVIDIA driver version
        - cudnn_version: cuDNN version
        - tensorrt_version: TensorRT version
        - python_version: Python version
        - platform: Operating system information
    """
    import platform

    info = {}

    # Python version
    info["python_version"] = sys.version.split()[0]

    # Platform/OS
    info["platform"] = f"{platform.system()} {platform.release()}"

    # Try to get GPU info via PyTorch (if available)
    try:
        import torch

        if torch.cuda.is_available():
            # GPU name
            info["gpu_name"] = torch.cuda.get_device_name(device_index)

            # Compute capability
            capability = torch.cuda.get_device_capability(device_index)
            info["compute_capability"] = f"{capability[0]}.{capability[1]}"

            # GPU architecture based on compute capability
            major, minor = capability
            if major == 9:
                info["gpu_architecture"] = "Hopper"
            elif major == 8:
                if minor == 9:
                    info["gpu_architecture"] = "Ada Lovelace"
                elif minor == 6:
                    info["gpu_architecture"] = "Ampere"
                else:
                    info["gpu_architecture"] = "Ampere"
            elif major == 7:
                if minor == 5:
                    info["gpu_architecture"] = "Turing"
                else:
                    info["gpu_architecture"] = "Volta"
            elif major == 6:
                info["gpu_architecture"] = "Pascal"
            elif major == 5:
                info["gpu_architecture"] = "Maxwell"
            else:
                info["gpu_architecture"] = f"Unknown (SM {major}.{minor})"

        else:
            info["gpu_name"] = "CUDA not available"
            info["compute_capability"] = "N/A"
            info["gpu_architecture"] = "N/A"
    except ImportError:
        info["gpu_name"] = "PyTorch not available"
        info["compute_capability"] = "N/A"
        info["gpu_architecture"] = "N/A"

    # Get NVIDIA driver version using nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", f"--id={device_index}"],
            capture_output=True,
            text=True,
            check=True,
        )
        info["driver_version"] = result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        info["driver_version"] = "N/A"

    # Get CUDA driver version from nvidia-smi (separate query)
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            check=True,
        )
        # Parse CUDA Version from nvidia-smi output header
        # Format: "CUDA Version: 12.4"
        for line in result.stdout.split("\n"):
            if "CUDA Version:" in line:
                cuda_ver = line.split("CUDA Version:")[1].strip().split()[0]
                info["cuda_driver_version"] = cuda_ver
                break
        else:
            info["cuda_driver_version"] = "N/A"
    except (subprocess.CalledProcessError, FileNotFoundError):
        info["cuda_driver_version"] = "N/A"

    # Get system CUDA runtime version from nvcc
    try:
        result = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        # Parse version from output like "release 12.4, V12.4.131"
        for line in result.stdout.split("\n"):
            if "release" in line.lower():
                parts = line.split("release")
                if len(parts) > 1:
                    version = parts[1].strip().split(",")[0].strip()
                    info["cuda_runtime_version"] = version
                    break
        else:
            info["cuda_runtime_version"] = "N/A"
    except (subprocess.CalledProcessError, FileNotFoundError):
        info["cuda_runtime_version"] = "N/A"

    # Get system cuDNN version from header file
    cudnn_paths = [
        "/usr/include/cudnn_version.h",
        "/usr/local/cuda/include/cudnn_version.h",
        "/usr/include/x86_64-linux-gnu/cudnn_version.h",
    ]

    info["cudnn_version"] = "N/A"
    for cudnn_path in cudnn_paths:
        try:
            with open(cudnn_path, "r") as f:
                content = f.read()
                major = minor = patch = None

                for line in content.split("\n"):
                    if "#define CUDNN_MAJOR" in line:
                        major = line.split()[-1]
                    elif "#define CUDNN_MINOR" in line:
                        minor = line.split()[-1]
                    elif "#define CUDNN_PATCHLEVEL" in line:
                        patch = line.split()[-1]

                if major and minor and patch:
                    info["cudnn_version"] = f"{major}.{minor}.{patch}"
                    break
        except (FileNotFoundError, PermissionError, IOError):
            continue

    # Get TensorRT version
    try:
        import tensorrt as trt

        info["tensorrt_version"] = trt.__version__
    except ImportError:
        info["tensorrt_version"] = "Not installed"

    return info


def log_environment_info(device_index: int = 0, logger=None) -> None:
    """
    Log comprehensive environment information.

    Args:
        device_index: CUDA device index to query (default: 0)
        logger: Logger instance (if None, prints to stdout)
    """
    info = get_environment_info(device_index)

    log_func = logger.info if logger else print

    log_func("=" * 80)
    log_func("ENVIRONMENT INFORMATION (for TensorRT model portability)")
    log_func("=" * 80)
    log_func(f"Platform:              {info.get('platform', 'N/A')}")
    log_func(f"Python Version:        {info.get('python_version', 'N/A')}")
    log_func("-" * 80)
    log_func(f"GPU Name:              {info.get('gpu_name', 'N/A')}")
    log_func(f"GPU Architecture:      {info.get('gpu_architecture', 'N/A')}")
    log_func(f"Compute Capability:    {info.get('compute_capability', 'N/A')}")
    log_func("-" * 80)
    log_func(f"NVIDIA Driver:         {info.get('driver_version', 'N/A')}")
    log_func(f"CUDA Driver Version:   {info.get('cuda_driver_version', 'N/A')}")
    log_func(f"CUDA Runtime Version:  {info.get('cuda_runtime_version', 'N/A')}")
    log_func(f"cuDNN Version:         {info.get('cudnn_version', 'N/A')}")
    log_func(f"TensorRT Version:      {info.get('tensorrt_version', 'N/A')}")
    log_func("=" * 80)

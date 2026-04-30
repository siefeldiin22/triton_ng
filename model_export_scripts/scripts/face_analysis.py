# to download models
# from insightface.app import FaceAnalysis
# FaceAnalysis("buffalo_l")


import subprocess

# detection model
try:
    det_export_result = subprocess.run(
        [
            "trtexec",
            "--onnx=/root/.insightface/models/buffalo_l/det_10g.onnx",
            "--saveEngine=./exported_models/det_10g_fp16.trt",
            "--minShapes=input.1:1x3x640x640",
            "--optShapes=input.1:1x3x640x640",
            "--maxShapes=input.1:1x3x640x640",
            "--fp16",
            "--device=0",
            "--noDataTransfers",
            "--useCudaGraph",
            "--useSpinWait",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(det_export_result.stdout)
    print(det_export_result.stderr)
except subprocess.CalledProcessError as e:
    print("Error during detection model export:")
    print(e.stdout)
    print(e.stderr)

# recognition model
try:
    rec_export_result = subprocess.run(
        [
            "trtexec",
            "--onnx=/root/.insightface/models/buffalo_l/w600k_r50.onnx",
            "--saveEngine=./exported_models/w600k_r50_fp16.trt",
            "--minShapes=input.1:1x3x112x112",
            "--optShapes=input.1:8x3x112x112",
            "--maxShapes=input.1:64x3x112x112",
            "--fp16",
            "--device=0",
            "--noDataTransfers",
            "--useCudaGraph",
            "--useSpinWait",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    print(rec_export_result.stdout)
    print(rec_export_result.stderr)
except subprocess.CalledProcessError as e:
    print("Error during recognition model export:")
    print(e.stdout)
    print(e.stderr)

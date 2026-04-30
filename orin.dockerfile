# How to build jetson-infer:r36.4.tegra-aarch64-cu126-22.04
# INDEX_HOST=jetson-ai-lab.io jetson-containers build l4t-pytorch
# INDEX_HOST=jetson-ai-lab.io jetson-containers build --skip-test=all --base=l4t-pytorch:r36.4.tegra-aarch64-cu126-22.04 --skip-packages pytorch --name=jetson-infer jupyterlab onnxruntime triton tritonserver
FROM 10.20.0.30:8889/ai-team/jetson-infer:r36.4.tegra-aarch64-cu126-22.04

# The default index URL (https://pypi.jetson-ai-lab.dev/jp6/cu126) is currently down.
# Use the alternative index URL (https://pypi.jetson-ai-lab.io/jp6/cu126) instead.
# https://forums.developer.nvidia.com/t/https-pypi-jetson-ai-lab-dev-jp6-cu126-has-been-inaccessible-for-over-72-hours/338615/11
ENV PIP_INDEX_URL=https://pypi.jetson-ai-lab.io/jp6/cu126

RUN pip install --upgrade --no-cache-dir --root-user-action=ignore pip setuptools

RUN pip install --upgrade --no-cache-dir --root-user-action=ignore jetson-stats

RUN pip install --upgrade --no-cache-dir --root-user-action=ignore --quiet \
    transformers[sentencepiece,accelerate,timm]==5.4.0 \
    open_clip_torch==3.3.0 \
    insightface==0.7.3 \
    inspireface==1.2.3.post5 \
    ultralytics==8.4.19 \
    onnxscript \
    onnxconverter-common \
    av==16.0.0 \
    torchmetrics[detection] \
    numpy==1.26.4

# Add `trtexec` to PATH
RUN echo 'export PATH="/usr/src/tensorrt/bin/:$PATH"' >> /root/.bashrc

# docker build --progress=plain -f orin.dockerfile -t trtis-dev-orin:r36.4 .

FROM nvcr.io/nvidia/tritonserver:25.02-py3

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1 libglx-mesa0 libglib2.0-0 libsm6 libxrender1 libxext6 && \
    rm -rf /var/lib/apt/lists/

#RUN python3 -m pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir  \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
#    --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/ \
    torch==2.7.1 \
    torchvision==0.22.1 \
    torchaudio==2.7.1 \
    onnxruntime-gpu==1.18.0

RUN pip install --no-cache-dir \
    open_clip_torch \
    transformers==4.53.1 \
    insightface \
    opencv-python \
    sentencepiece \
    ultralytics \
    inspireface

RUN apt update && \
    apt install -y libcurl4-openssl-dev rapidjson-dev && \
    rm -rf /var/lib/apt/lists/

RUN pip install --upgrade --no-cache-dir triton-model-analyzer

RUN pip install --upgrade --no-cache-dir \
    jupyterlab \
    ipywidgets \
    jupyterlab_execute_time \
    ipyexperiments \
    ptflops \
    plotly \
    polars[plot] \
    fastai

RUN pip install --no-cache-dir \
    Pillow \
    accelerate \
    bitsandbytes \
    av \
    soundfile \
    librosa \
    decord \
    vocos \
    vector-quantize-pytorch \
    moviepy

RUN pip install --upgrade --no-cache-dir timm

RUN pip install --no-cache-dir numpy==1.26.4

RUN pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.2/flash_attn-2.8.2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

RUN pip install --no-cache-dir --root-user-action=ignore \
    torchmetrics[detection] \
    tensorrt==10.8.0.43

ENV PATH="/usr/src/tensorrt/bin:${PATH}"

COPY model_repository /model_repository

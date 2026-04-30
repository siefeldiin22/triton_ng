To measure peroformance of a single model:

run triton server using the docker-compose file

run triton sdk docker image

```bash
docker run --rm -it --name model_analyzer --network triton_network \
-v /var/run/docker.sock:/var/run/docker.sock \
-v ./model_analyzer_output:/workspace/model_analyzer_output \
nvcr.io/nvidia/tritonserver:24.06-py3-sdk bash
```

1. person detection model:
    ```bash
    perf_analyzer --service-kind triton -u trtis:8001 -i grpc -m person_detection --shape image:1000,1000,3 --input-data random --latency-threshold 300 --concurrency-range 45
    ```

2. SigLIP vision:
    ```bash
    perf_analyzer --service-kind triton -u trtis:8001 -i grpc -m siglip_vision_model --shape image:1000,1000,3 --shape text_embeddings:10,1152 --input-data random --latency-threshold 300 --concurrency-range 45
    ```


```bash
docker run --rm -it --name model_analyzer \
--gpus all \
--shm-size=8gb \
--net=host \
-v /var/run/docker.sock:/var/run/docker.sock \
-v $(pwd):/workspace \
-v ./hf_models_cache:/root/.cache/huggingface/hub \
tritonserver_24.06_extended \
bash
```

perf_analyzer --service-kind triton -u trtis:8001 -i grpc -m person_detection --shape image:1000,1000,3 --input-data random --latency-threshold 300 --concurrency-range 45 & perf_analyzer --service-kind triton -u trtis:8001 -i grpc -m siglip_vision_model --shape image:1000,1000,3 --shape text_embeddings:10,1152 --input-data random --latency-threshold 300 --concurrency-range 45


tritonserver \
--log-info=true --log-warning=true --log-error=true \
--allow-metrics=true --allow-gpu-metrics=true --allow-cpu-metrics=true \
--model-load-thread-count=16 \
--model-repository=/model_repository \
--model-control-mode=explicit \
--load-model=siglip_vision_model \
--load-model=person_detection \
--load-model=siglip_text_model


docker run --rm -it --name model_analyzer \
--gpus all \
--shm-size=8gb \
--net=host \
-v /var/run/docker.sock:/var/run/docker.sock \
-v $(pwd):/workspace \
-v ./hf_models_cache:/root/.cache/huggingface/hub \
tritonserver_24.06_extended \
bash

model-analyzer profile --config-file /workspace/model_analyzer_config.yaml


### Installation
Download [OpenVINO Model Server](https://docs.openvino.ai/2026/model-server/ovms_docs_deploying_server_baremetal.html)
```
pip install "optimum-intel[openvino] @ git+https://github.com/huggingface/optimum-intel.git@refs/pull/2109/head" --extra-index-url https://download.pytorch.org/whl/cpu
pip install openai ddgs
```

### Model Compression
```
optimum-cli export openvino --model google/medgemma-2-E4B-it --weight-format int8 --ratio 1.0 --group-size 128 --task image-text-to-text models/medgemma-2-e4b-it-ov-int8
```
### Model Serving with OVMS
```
ovms --model_path models/medgemma-2-e4b-it-ov-int8 --model_name medgemma-2-e4b-it-ov-int8 --rest_port 8000 --task text_generation --cache_dir models\medgemma-2-e4b-it-ov-int8\model_cache --target_device GPU.0
```

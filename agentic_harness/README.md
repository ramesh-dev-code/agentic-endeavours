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
Open the Windows Command-Line, navigate to the directory containing ovms, and set the environment variables  
```
.\setupvars.bat
```
Navigate to the directory containing the optimized model and run the command below
```
ovms --model_path medgemma-2-e4b-it-ov-int8 --model_name medgemma-2-e4b-it-ov-int8 --rest_port 8000 --task text_generation --cache_dir medgemma-2-e4b-it-ov-int8\model_cache --target_device GPU.0
```
### Test Model Output
Open a new Windows Command-Line and run the command below to generate the response from the model served by OVMS
```
curl -s http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"medgemma-2-e4b-it-ov-int8\", \"max_tokens\": 512, \"temperature\": 0.2, \"stream\": false, \"messages\": [{\"role\": \"system\", \"content\": \"You are a helpful medical imaging assistant.\"}, {\"role\": \"user\", \"content\": \"What are the treatment options for Parkinson's disease?\"}]}"
```

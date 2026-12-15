# Runs inference with the optimized VLM model using openvino-genai on Intel platform
# Install dependencies: pip install optimum[openvino] openvino-genai
# optimum-cli export openvino --model google/medgemma-2-E4B-it --weight-format int8 --ratio 1.0 --group-size 128 --task image-text-to-text --trust-remote-code models/medgemma-2-e4b-it-ov-int8
# optimum-cli export openvino --model google/medgemma-2-26B-A4B-it --weight-format int4 --ratio 1.0 --group-size 64 --task image-text-to-text --trust-remote-code models/medgemma-2-26b-a4b-it-ov-int4

import openvino_genai as ov_genai
import requests
from PIL import Image
from io import BytesIO
import numpy as np
import openvino as ov
from pathlib import Path

def load_image(image_file):
    if isinstance(image_file, str) and (image_file.startswith("http") or image_file.startswith("https")):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_file).convert("RGB")
        image_data = np.array(image.getdata()).reshape(1,
        image.size[1], image.size[0], 3).astype(np.uint8)
    return ov.Tensor(image_data)

device = "GPU"
model_path = "models\\medgemma-2-26b-a4b-it-ov-int4-64"
model_cache = str((Path(model_path) / "model_cache").resolve())
#ov_properties = {"CACHE_DIR": model_cache, "PERFORMANCE_HINT": "LATENCY"}
prompt = "Explain major findings in the input image and create a brief medical report within 300 words. If there are any abnormalities, specify the root cause, clinical interpretations, and next steps."
url = "https://github.com/openvinotoolkit/openvino_notebooks/assets/29454499/d5fbbd1a-d484-415c-88cb-9986625b7b11"
image_tensor = load_image(url)
#image_path = "images\\TB\\1.jpg"
#image_tensor = load_image(image_path)
#pipe = ov_genai.VLMPipeline(model_path, device, **ov_properties)
pipe = ov_genai.VLMPipeline(model_path, device)
output = pipe.generate(prompt, image=image_tensor, max_new_tokens=1024)
print("Insights: ", output)

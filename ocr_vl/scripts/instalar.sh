set -ex
python3.12 -m venv envs/paddle && ./envs/paddle/bin/pip install -q -U pip
./envs/paddle/bin/pip install -q "paddlepaddle-gpu==3.3.1" -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
./envs/paddle/bin/pip install -q "paddleocr[doc-parser]>=3.4.0" pillow
python3.12 -m venv envs/vllm && ./envs/vllm/bin/pip install -q -U pip
./envs/vllm/bin/pip install -q "vllm==0.29.0+cu129" --extra-index-url https://wheels.vllm.ai/0.29.0/cu129 --extra-index-url https://download.pytorch.org/whl/cu129
echo INSTALACION_OK

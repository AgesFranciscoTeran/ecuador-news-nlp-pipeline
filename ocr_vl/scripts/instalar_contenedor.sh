#!/usr/bin/env bash
# instalar_contenedor.sh — Crea los venvs del OCR de prensa DENTRO de un
# contenedor de datahub-ocr:latest (para heredar su GLIBC), igual que
# Proyecto_DataHub/venvs/surya2. Las versiones son las validadas en instalar.sh.
#
# Se ejecuta desde el host:
#   docker run -d --rm --name ocr_prensa_instalar --user "$(id -u):$(id -g)" \
#     --gpus '"device=2"' -e HOME=/tmp \
#     -v "$OCR_VENVS":/venvs \
#     -v "$PWD/scripts/instalar_contenedor.sh":/tmp/instalar.sh:ro \
#     --entrypoint bash datahub-ocr:latest /tmp/instalar.sh
set -euxo pipefail

PY=/usr/bin/python3.12
P=/venvs/ocr_prensa_paddle
V=/venvs/ocr_prensa_vllm

$PY --version

$PY -m venv "$P" && "$P/bin/pip" install -q -U pip
"$P/bin/pip" install -q "paddlepaddle-gpu==3.3.1" -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
"$P/bin/pip" install -q "paddleocr[doc-parser]>=3.4.0" pillow

$PY -m venv "$V" && "$V/bin/pip" install -q -U pip
"$V/bin/pip" install -q "vllm==0.29.0+cu129" \
  --extra-index-url https://wheels.vllm.ai/0.29.0/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cu129

echo "── Verificación ──"
"$P/bin/python" -c "import paddle; print('paddle', paddle.__version__, '| CUDA:', paddle.device.is_compiled_with_cuda(), '| GPUs:', paddle.device.cuda.device_count())"
"$P/bin/python" -c "import paddleocr; print('paddleocr', paddleocr.__version__)"
"$V/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo INSTALACION_OK

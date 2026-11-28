# Entorno: instalación, servidor y trampas

## Requisitos

GPU NVIDIA con 16 GB o más, Python 3.12, y salida a internet la primera vez (para
descargar los dos modelos, ~1 GB en total).

Comprobar primero la versión del driver, porque determina qué vLLM se instala:

```bash
nvidia-smi --query-gpu=name,driver_version --format=csv
```

## Instalación

Dos entornos separados evitan conflictos entre PaddlePaddle y PyTorch.

```bash
# 1) pipeline: detector de layout y orquestación
python -m venv envs/paddle && ./envs/paddle/bin/pip install -U pip
./envs/paddle/bin/pip install "paddlepaddle-gpu==3.3.1" \
  -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
./envs/paddle/bin/pip install "paddleocr[doc-parser]>=3.4.0" pillow

# 2) servidor del lector
python -m venv envs/vllm && ./envs/vllm/bin/pip install -U pip
./envs/vllm/bin/pip install vllm
```

**Si el driver soporta como máximo CUDA 12.8** (versiones 570 y anteriores), el vLLM
de PyPI falla con *«The NVIDIA driver on your system is too old»* porque trae PyTorch
para CUDA 13. En ese caso:

```bash
./envs/vllm/bin/pip install "vllm==0.29.0+cu129" \
  --extra-index-url https://wheels.vllm.ai/0.29.0/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cu129
```

Comprobación:

```bash
./envs/paddle/bin/python -c "import paddle; print(paddle.device.cuda.device_count())"
./envs/vllm/bin/python -c "import torch; print(torch.cuda.is_available())"
```

## Servidor del lector

`scripts/serve.sh` ya exporta las variables necesarias. Lo esencial:

```bash
vllm serve PaddlePaddle/PaddleOCR-VL-1.6 \
  --host 127.0.0.1 --port 18090 \
  --served-model-name PaddleOCR-VL-1.6-0.9B \
  --trust-remote-code --gpu-memory-utilization 0.30 --max-model-len 32768
```

**El nombre servido debe ser exactamente `PaddleOCR-VL-1.6-0.9B`**: el pipeline pide
el modelo por ese nombre y cualquier otro alias devuelve un 404.

## La configuración validada

```python
PARAMS = dict(
    layout_threshold=0.2,           # acepta cajas de confianza baja
    layout_unclip_ratio=[1.1, 1.1], # agranda un 10% cada caja antes de recortar
    use_ocr_for_image_block=True,   # lee también el texto dentro de anuncios
    temperature=0.0,                # reproducible
    top_p=1.0,
    repetition_penalty=1.0,         # sin penalización
)
```

Qué aporta cada uno, medido sobre la muestra de validación:

- **`layout_unclip_ratio` = 1,1** es el que más pesa: bajó el error por carácter de
  1,21% a 0,42%. Con 1,0 el recorte corta caracteres en los extremos de línea.
- **`repetition_penalty` = 1,0**: con 1,05 el error sube a 0,71% y con 1,1 a 0,81%.
  En prensa la repetición es legítima (los clasificados repiten la misma palabra
  decenas de veces) y penalizarla degrada la transcripción.
- **`temperature` = 0** no mejora la precisión de forma apreciable, pero hace el
  proceso reproducible.
- **`use_doc_unwarping` debe quedar desactivado.** Mejora el cuerpo del texto pero
  destruye la franja superior: las fechas caen de 13/15 a 5/15.

## Por qué hay dos pasadas por página

El detector redimensiona la página a **800 × 800 px sin conservar la proporción**.
Una página de 3.268 × 5.541 px se comprime 4,1 veces a lo ancho y 6,9 a lo alto, de
modo que la franja del folio, de unos 20 px, llega con 3 px y no se detecta.

La segunda pasada procesa solo el **20% superior** recortado, donde esa misma franja
llega prácticamente sin comprimir. Medido sobre 15 páginas:

| Franja superior | Fechas exactas |
|---|---|
| 6% | 13 / 15 |
| 10% | 14 / 15 |
| 15% – 30% | **15 / 15** |
| página completa | 13 / 15 |

El mínimo lo fija la portada, donde la fecha va bajo el logotipo, al 11% de la altura.
Se usa 20% por margen. Regla necesaria: tomar la fecha del **bloque situado más
arriba**, porque la franja superior de las páginas de avisos judiciales contiene
fechas propias de cada aviso.

## Trampas conocidas

1. **Concurrencia.** El pipeline abre una petición por bloque y una página de
   clasificados tiene ~280. Sin `vl_rec_max_concurrency` el servidor cierra conexiones
   y el cliente espera 10 minutos por página. Usar 10 y no subir sin medir.
2. **Nombre del modelo servido**, como se indicó arriba.
3. **Agentes de monitorización.** Si la máquina tiene Datadog inyectado en Python,
   rompe los imports de vLLM: `export DD_TRACE_ENABLED=false`.
4. **Compilación de kernels.** Si el `nvcc` del sistema es viejo, FlashInfer falla al
   compilar: `export VLLM_USE_FLASHINFER_SAMPLER=0`.
5. **Procesos en segundo plano.** Lanzar con
   `setsid nohup ... > log 2>&1 < /dev/null &`, o la sesión SSH se queda colgada.
6. **Modelos ya descargados.** Después de la primera vez, `export HF_HUB_OFFLINE=1`
   evita esperas de red innecesarias.
7. **Servidor compartido.** Comprobar con `nvidia-smi` qué GPU está libre antes de
   lanzar, y limitar la memoria con `--gpu-memory-utilization`.

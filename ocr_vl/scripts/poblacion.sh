#!/usr/bin/env bash
# poblacion.sh — Corrida de la población completa. Corre DENTRO del contenedor
# que lanza poblacion_ctl.sh (datahub-ocr:latest, GPU físicas 2,3 -> lógicas 0,1).
#
# Configuración elegida con el grid search: 4 procesos por GPU, CONC=10.
# Levanta un servidor vLLM por GPU, reparte datos/poblacion_rutas.txt entre los
# procesos (SHARD) y los vigila: relanza el que se caiga y, si un servidor deja
# de responder, sale con error para que Docker reinicie el contenedor entero.
# Reanudable: las páginas con meta.json se saltan. Sale con 0 al terminar.
set -u
# Rutas: por defecto, las del servidor del laboratorio; se cambian por entorno.
OCR_RAIZ="${OCR_RAIZ:-/home/fteran/ocr_prensa}"        # carpeta de trabajo (este directorio)
cd "$OCR_RAIZ"

V=/venvs/ocr_prensa_vllm/bin
P=/venvs/ocr_prensa_paddle/bin/python
PROCS_GPU="${PROCS_GPU:-4}"
CONC="${CONC:-10}"
GPU_MEM="${GPU_MEM:-0.25}"
ORIGEN="${OCR_ORIGEN:-/home/fteran/dhub}"   # raíz del archivo de imágenes (solo lectura)
LISTA=datos/poblacion_rutas.txt
SALIDA=salida_poblacion
LOGS=logs/poblacion
MAX_RELANZAR="${MAX_RELANZAR:-20}"     # por proceso
mkdir -p "$SALIDA" "$LOGS"
exec >> "$LOGS/supervisor.log" 2>&1
export DD_TRACE_ENABLED=false VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN

log() { echo "[$(date '+%F %T')][poblacion] $*"; }
responde() { "$P" -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$1/v1/models', timeout=5)" 2>/dev/null; }
trap 'log "parando procesos y servidores"; kill $(jobs -p) 2>/dev/null; wait' EXIT

log "inicio | $PROCS_GPU procesos por GPU | CONC=$CONC | $(wc -l < "$LISTA") páginas en la lista"
for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g "$V/vllm" serve PaddlePaddle/PaddleOCR-VL-1.6 \
    --host 127.0.0.1 --port $((18091 + g)) --served-model-name PaddleOCR-VL-1.6-0.9B \
    --trust-remote-code --gpu-memory-utilization "$GPU_MEM" --max-model-len 32768 \
    >> "$LOGS/vllm_gpu$g.log" 2>&1 &
done
for g in 0 1; do
  for _ in $(seq 120); do responde $((18091 + g)) && break; sleep 5; done
  responde $((18091 + g)) || { log "el servidor de la GPU $g no respondió en 10 min"; exit 1; }
  log "servidor GPU $g listo"
done

n=$(( PROCS_GPU * 2 ))
declare -A PID RELANZADO
lanzar() {
  local i=$1 g=$(( $1 % 2 ))
  echo "===== $(date '+%F %T') (re)lanzando proceso $i en GPU $g =====" >> "$LOGS/proceso_$i.log"
  CUDA_VISIBLE_DEVICES=$g CONC=$CONC SHARD=$i/$n LISTA=$LISTA "$P" scripts/procesar.py \
    "$ORIGEN" "$SALIDA" "http://127.0.0.1:$((18091 + g))/v1" >> "$LOGS/proceso_$i.log" 2>&1 &
  PID[$i]=$!
}
for i in $(seq 0 $(( n - 1 ))); do
  RELANZADO[$i]=0
  lanzar "$i"
  sleep 10                                  # escalonado: no cargar 8 modelos a la vez
done
log "$n procesos lanzados"

caidas=0
while :; do
  vivos=0
  for i in $(seq 0 $(( n - 1 ))); do
    p=${PID[$i]}
    [ -z "$p" ] && continue
    if kill -0 "$p" 2>/dev/null; then vivos=1; continue; fi
    wait "$p"; rc=$?
    if [ "$rc" -eq 0 ]; then
      log "proceso $i terminó su parte"; PID[$i]=""
    elif [ "${RELANZADO[$i]}" -ge "$MAX_RELANZAR" ]; then
      log "proceso $i cayó $MAX_RELANZAR veces (rc=$rc); lo doy por perdido"; PID[$i]=""
    else
      RELANZADO[$i]=$(( RELANZADO[$i] + 1 ))
      log "proceso $i cayó (rc=$rc); relanzo (#${RELANZADO[$i]})"
      sleep 15; lanzar "$i"; vivos=1
    fi
  done
  [ "$vivos" -eq 0 ] && break

  # si un servidor no responde 3 veces seguidas, se reinicia todo el contenedor
  if responde 18091 && responde 18092; then caidas=0; else caidas=$(( caidas + 1 )); fi
  [ "$caidas" -ge 3 ] && { log "un servidor vLLM no responde; salgo para que Docker reinicie"; exit 1; }
  sleep 30
done
log "población completa"
exit 0

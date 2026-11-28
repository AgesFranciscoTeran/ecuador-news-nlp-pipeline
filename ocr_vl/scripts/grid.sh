#!/usr/bin/env bash
# grid.sh — Grid search de rendimiento. Corre DENTRO del contenedor que lanza
# grid_lanzar.sh (datahub-ocr:latest, GPU físicas 2,3 -> lógicas 0,1).
#
# Levanta un servidor vLLM por GPU y, para cada combinación de procesos por GPU
# × CONC, procesa desde cero las mismas imágenes de grid/entrada. Cada
# combinación queda en grid/resultados/p<procesos>_c<conc>/ y una línea en
# grid/resultados/resumen.csv. Reanudable: salta las combinaciones con FIN.
set -u
# Rutas: por defecto, las del servidor del laboratorio; se cambian por entorno.
OCR_RAIZ="${OCR_RAIZ:-/home/fteran/ocr_prensa}"        # carpeta de trabajo (este directorio)
cd "$OCR_RAIZ"

V=/venvs/ocr_prensa_vllm/bin
P=/venvs/ocr_prensa_paddle/bin/python
PROCS="${PROCS:-2 3 4}"          # procesos por GPU
CONCS="${CONCS:-10 15 20}"       # peticiones simultáneas por proceso
REPS="${REPS:-1}"                # repeticiones de cada combinación
GPU_MEM="${GPU_MEM:-0.25}"
ENTRADA=grid/entrada
OUT="${OUT:-grid/resultados}"
mkdir -p "$OUT"
export DD_TRACE_ENABLED=false VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN

log() { echo "[$(date '+%F %T')][grid] $*"; }
responde() { "$P" -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$1/v1/models', timeout=2)" 2>/dev/null; }
trap 'log "parando servidores"; kill $(jobs -p) 2>/dev/null' EXIT

for g in 0 1; do
  CUDA_VISIBLE_DEVICES=$g "$V/vllm" serve PaddlePaddle/PaddleOCR-VL-1.6 \
    --host 127.0.0.1 --port $((18091 + g)) --served-model-name PaddleOCR-VL-1.6-0.9B \
    --trust-remote-code --gpu-memory-utilization "$GPU_MEM" --max-model-len 32768 \
    > "$OUT/vllm_gpu$g.log" 2>&1 &
done
for g in 0 1; do
  for _ in $(seq 120); do responde $((18091 + g)) && break; sleep 5; done
  responde $((18091 + g)) || { log "el servidor de la GPU $g no respondió en 10 min"; tail -20 "$OUT/vllm_gpu$g.log"; exit 1; }
  log "servidor GPU $g listo"
done

N_IMG=$(find "$ENTRADA" -type f | wc -l)
[ -f "$OUT/resumen.csv" ] || echo "procesos_por_gpu,conc,imagenes,ok,errores,segundos_pared,inicio,tag" > "$OUT/resumen.csv"

for r in $(seq "$REPS"); do
for np in $PROCS; do
  for c in $CONCS; do
    tag="p${np}_c${c}"; [ "$REPS" -gt 1 ] && tag="${tag}_r${r}"; d="$OUT/$tag"
    [ -f "$d/FIN" ] && { log "$tag ya hecho, salto"; continue; }
    rm -rf "$d"; mkdir -p "$d/salida"
    n=$(( np * 2 )); pids=(); t0=$(date +%s); ini=$(date '+%F %T')
    log "$tag: $n procesos ($np por GPU), CONC=$c, $N_IMG imágenes"
    for i in $(seq 0 $(( n - 1 ))); do
      g=$(( i % 2 ))
      CUDA_VISIBLE_DEVICES=$g CONC=$c SHARD=$i/$n "$P" scripts/procesar.py "$ENTRADA" "$d/salida" \
        "http://127.0.0.1:$((18091 + g))/v1" > "$d/proceso_$i.log" 2>&1 &
      pids+=($!)
    done
    wait "${pids[@]}"
    seg=$(( $(date +%s) - t0 ))
    ok=$(find "$d/salida" -name meta.json | wc -l)
    err=$(find "$d/salida" -name error.txt | wc -l)
    echo "$np,$c,$N_IMG,$ok,$err,$seg,$ini,$tag" >> "$OUT/resumen.csv"
    log "$tag: ok=$ok errores=$err en ${seg}s"
    touch "$d/FIN"
  done
done
done
log "grid completo"

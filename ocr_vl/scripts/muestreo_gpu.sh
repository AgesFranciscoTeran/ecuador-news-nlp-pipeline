#!/usr/bin/env bash
# muestreo_gpu.sh — Registra el uso real de todas las GPU del H200 cada INTERVALO
# segundos durante DIAS días, para saber a qué horas quedan libres las GPU 2 y 3.
# Solo lee nvidia-smi y ps: no toca procesos ni GPU.
#
#   setsid nohup bash scripts/muestreo_gpu.sh > logs/muestreo_gpu.log 2>&1 < /dev/null &
#   parar:  pkill -u $USER -f muestreo_gpu.sh
#
# Salida: logs/gpu_uso/AAAA-MM-DD.csv, una fila por GPU y muestra.
set -u
INTERVALO="${INTERVALO:-60}"
DIAS="${DIAS:-7}"
DIR="${DIR:-$(cd "$(dirname "$0")/.." && pwd)/logs/gpu_uso}"
mkdir -p "$DIR"
fin=$(( $(date +%s) + DIAS * 86400 ))
echo "muestreo cada ${INTERVALO}s hasta $(date -d "@$fin" '+%F %T') -> $DIR"

while [ "$(date +%s)" -lt "$fin" ]; do
  ts=$(date '+%F %T')
  f="$DIR/$(date +%F).csv"
  [ -f "$f" ] || echo "fecha_hora,gpu,mem_usada_mib,mem_total_mib,util_pct,procesos,usuarios" > "$f"

  # procesos y usuarios por GPU
  declare -A IDX=() N=() U=()
  while IFS=', ' read -r i uuid; do IDX[$uuid]=$i; done \
    < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  while IFS=', ' read -r uuid pid; do
    i=${IDX[$uuid]:-?}
    N[$i]=$(( ${N[$i]:-0} + 1 ))
    u=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' '); u=${u:-?}
    case " ${U[$i]:-} " in *" $u "*) ;; *) U[$i]="${U[$i]:-} $u" ;; esac
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null)

  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
  while IFS=', ' read -r i mu mt ut; do
    us=$(echo ${U[$i]:-} | tr ' ' ';')
    echo "$ts,$i,$mu,$mt,$ut,${N[$i]:-0},$us"
  done >> "$f"
  unset IDX N U

  sleep "$INTERVALO"
done
echo "fin del muestreo $(date '+%F %T')"

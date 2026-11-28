#!/usr/bin/env bash
# Levanta un servidor vLLM propio en segundo plano (solo localhost) y vuelve de inmediato.
#   bash scripts/serve.sh <modelo_hf> <puerto> <nombre_servido> <gpu> [args extra de vllm...]
# Log: logs/vllm_<nombre>.log · Parar: pkill -u $USER -f "[v]llm serve <modelo_hf>"
set -u
cd "$(dirname "$0")/.."
MODEL=$1 PORT=$2 NAME=$3 GPU=$4; shift 4

export DD_TRACE_ENABLED=false            # el agente Datadog del servidor rompe imports de vLLM
export VLLM_USE_FLASHINFER_SAMPLER=0     # evita JIT con el nvcc 12.0 del sistema
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}
export CUDA_VISIBLE_DEVICES=$GPU

if ss -tln | grep -q ":$PORT "; then echo "puerto $PORT ocupado"; exit 1; fi

setsid nohup envs/vllm/bin/vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --served-model-name "$NAME" --trust-remote-code \
  --gpu-memory-utilization "${GPU_MEM:-0.30}" "$@" \
  > "logs/vllm_${NAME}.log" 2>&1 < /dev/null &
echo "lanzado pid $! → logs/vllm_${NAME}.log"

#!/bin/bash
# Run one inference configuration (server + benchmark) for the PSP-KV vs baseline study.
#
# Usage: run_case.sh MODEL OUTDIR MODE [TP] [MAXLEN] [GPUS] [EAGER]
#   MODE: base | base_fp8 | pspkv_e4m3 | pspkv_adaptive | pspkv_basic
#   TP: tensor parallel size (default 1)
#   MAXLEN: max model len (default 8192)
#   GPUS: CUDA_VISIBLE_DEVICES (default 0)
#   EAGER: 1 -> --enforce-eager (default 0)
set -euo pipefail

MODEL=${1:?MODEL}
OUT=${2:?OUTDIR}
MODE=${3:?MODE}
TP=${4:-1}
MAXLEN=${5:-8192}
GPUS=${6:-0}
EAGER=${7:-0}

VLLM=${VLLM:-$HOME/pspkv-env/bin/vllm}
CONF=${PSPKV_CONFIG:-$HOME/pspkv-src/conf/pspkv.toml}
mkdir -p "$OUT"

PORT=$(python3 - <<'PY'
import socket
s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()
PY
)
export CUDA_VISIBLE_DEVICES="$GPUS"
KV_ARGS=()
EAGER_ARGS=()
if [ "$EAGER" = "1" ]; then EAGER_ARGS=(--enforce-eager); fi

case "$MODE" in
  base)
    export VLLM_ATTENTION_BACKEND=FLASH_ATTN ;;
  base_fp8)
    export VLLM_ATTENTION_BACKEND=FLASH_ATTN
    KV_ARGS=(--kv-cache-dtype fp8) ;;
  pspkv_e4m3)
    export VLLM_ATTENTION_BACKEND=PSP_KV
    export PSPKV_CONFIG="$CONF"
    export PSPKV_PRECISION=e4m3
    export PSPKV_AVG_BYTES=1.0 ;;
  pspkv_adaptive)
    export VLLM_ATTENTION_BACKEND=PSP_KV
    export PSPKV_CONFIG="$CONF"
    export PSPKV_ADAPTIVE_PRECISION=1
    export PSPKV_ADAPTIVE_E=0.5
    export PSPKV_PRECISION=e4m3 ;;
  pspkv_basic)
    export VLLM_ATTENTION_BACKEND=PSP_KV
    export PSPKV_CONFIG="$CONF"
    export PSPKV_FORMAT=0
    export PSPKV_PRECISION=e4m3
    export PSPKV_AVG_BYTES=1.0 ;;
  *)
    echo "unknown MODE: $MODE" >&2; exit 2 ;;
esac

echo "=== start $(date -u) mode=$MODE model=$MODEL tp=$TP gpus=$GPUS port=$PORT ===" | tee "$OUT/meta.txt"
"$VLLM" serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" --served-model-name "$MODEL" \
  --tensor-parallel-size "$TP" --gpu-memory-utilization 0.85 \
  --max-model-len "$MAXLEN" --dtype bfloat16 --trust-remote-code \
  --disable-log-requests "${EAGER_ARGS[@]}" "${KV_ARGS[@]}" \
  > "$OUT/server.log" 2>&1 &
PID=$!
echo "$PID" > "$OUT/server.pid"

for i in $(seq 1 600); do
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/health"; then break; fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "SERVER_DIED"; tail -80 "$OUT/server.log"; exit 1
  fi
  sleep 2
done

grep -aE "GPU KV cache size|Available KV cache memory|model weights take|KV cache memory" "$OUT/server.log" > "$OUT/memory.txt" || true

"$VLLM" bench serve \
  --backend vllm --base-url "http://127.0.0.1:$PORT" --endpoint /v1/completions \
  --model "$MODEL" --tokenizer "$MODEL" --trust-remote-code \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 64 --max-concurrency 8 --request-rate inf \
  --save-result --result-dir "$OUT" --result-filename bench.json \
  > "$OUT/bench.log" 2>&1 || true

kill "$PID" 2>/dev/null || true
for i in $(seq 1 30); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
kill -9 "$PID" 2>/dev/null || true
echo "=== done $(date -u) ===" | tee -a "$OUT/meta.txt"

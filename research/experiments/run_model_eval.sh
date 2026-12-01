#!/bin/bash
# Evaluate one model: baseline vs PSP-KV (capacity + serve benchmark + chunk-prefill PPL).
# Usage: eval_model.sh NAME MODEL_PATH GPUS TP UTIL MAXLEN [ADAPTIVE]
set -uo pipefail
NAME=${1:?}; MODEL=${2:?}; GPUS=${3:?}; TP=${4:-1}; UTIL=${5:-0.40}; MAXLEN=${6:-4096}; ADAPTIVE=${7:-0}
export PATH=/tmp/pspkv/env/bin:$PATH
export VLLM_CACHE_ROOT=/tmp/vllm_cache
export TRITON_CACHE_DIR=/tmp/triton_cache
export TORCHINDUCTOR_CACHE_DIR=/tmp/torch_inductor
export TORCH_EXTENSIONS_DIR=/tmp/torch_ext
export XDG_CACHE_HOME=/tmp/xdg
export TMPDIR=/tmp
export HF_HOME=/tmp/hf
export CUDA_DEVICE_ORDER=PCI_BUS_ID
VLLM=/tmp/pspkv/env/bin/vllm
PY=/tmp/pspkv/env/bin/python
SRC=/tmp/pspkv/src
RES=/tmp/pspkv-results/model-$NAME
mkdir -p "$RES"
log() { echo "$@" | tee -a "$RES/eval.log"; }

launch() { # $1 mode dir, $2 port, rest: extra args
  local out=$1 port=$2; shift 2
  mkdir -p "$out"
  "$VLLM" serve "$MODEL" --host 127.0.0.1 --port "$port" --served-model-name "$NAME" \
    --tensor-parallel-size "$TP" --max-model-len "$MAXLEN" --gpu-memory-utilization "$UTIL" \
    --dtype bfloat16 --trust-remote-code --enforce-eager "$@" > "$out/server.log" 2>&1 &
  echo $! > "$out/server.pid"
}

wait_health() { # $1 dir, $2 pid, $3 port
  local out=$1 pid=$2 port=$3
  for _ in $(seq 1 400); do
    curl -s -o /dev/null "http://127.0.0.1:$port/health" && return 0
    kill -0 "$pid" 2>/dev/null || return 1
    sleep 2
  done
  return 1
}

stop_srv() { local out=$1; local pid; pid=$(cat "$out/server.pid" 2>/dev/null || true); [ -n "${pid:-}" ] || return 0; kill "$pid" 2>/dev/null || true; for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done; kill -9 "$pid" 2>/dev/null || true; }

collect() { local out=$1; grep -aE "GPU KV cache size|Available KV cache memory|Using AttentionBackendEnum" "$out/server.log" > "$out/backend.txt" 2>/dev/null || true; log "--- $(basename "$out")"; cat "$out/backend.txt" | tee -a "$RES/eval.log"; }

bench() { local out=$1 port=$2
  "$VLLM" bench serve --backend vllm --base-url "http://127.0.0.1:$port" --endpoint /v1/completions \
    --model "$MODEL" --tokenizer "$MODEL" --served-model-name "$NAME" --trust-remote-code \
    --dataset-name random --random-input-len 1024 --random-output-len 128 \
    --num-prompts 32 --max-concurrency 8 --request-rate inf \
    --save-result --result-dir "$out" --result-filename bench.json > "$out/bench.log" 2>&1
  log "bench_rc=$?"
}

run_serve_case() { # $1 tag, $2 extra_flags_as_string, $3 env assignments string
  local tag=$1 flags=$2 envs=$3
  local out=$RES/$tag port=$((19200 + RANDOM % 700))
  log "=== $tag $(date -u) port=$port gpus=$GPUS tp=$TP util=$UTIL envs=[$envs] ==="
  mkdir -p "$out"
  # shellcheck disable=SC2086
  env CUDA_VISIBLE_DEVICES="$GPUS" $envs "$VLLM" serve "$MODEL" --host 127.0.0.1 --port "$port" \
    --served-model-name "$NAME" --tensor-parallel-size "$TP" --max-model-len "$MAXLEN" \
    --gpu-memory-utilization "$UTIL" --dtype bfloat16 --trust-remote-code --enforce-eager \
    $flags > "$out/server.log" 2>&1 &
  local pid=$!
  if ! wait_health "$out" "$pid" "$port"; then log "SERVER_FAILED $tag"; tail -25 "$out/server.log" | tee -a "$RES/eval.log"; kill -9 "$pid" 2>/dev/null; return 1; fi
  echo "$pid" > "$out/server.pid"
  collect "$out"
  bench "$out" "$port"
  stop_srv "$out"
}

run_quality() { # $1 tag, $2 extra args string, $3 env string
  local tag=$1 extra=$2 envs=$3
  local out=$RES/$tag; mkdir -p "$out"
  log "=== quality $tag $(date -u) ==="
  # shellcheck disable=SC2086
  env CUDA_VISIBLE_DEVICES="$GPUS" $envs "$PY" "$HOME/eval_quality.py" \
    --model "$MODEL" --out "$out/quality.json" --text-file "$SRC/benchmarks/sonnet.txt" \
    --segments 8 --seg-len 1024 --gpu-memory-utilization "$UTIL" --max-model-len "$MAXLEN" \
    --tensor-parallel-size "$TP" --max-num-batched-tokens 128 $extra > "$out/run.log" 2>&1
  log "quality_rc=$?"
}

PSPKV_ENV="PSPKV_CONFIG=$SRC/conf/pspkv.toml PSPKV_PRECISION=e4m3 PSPKV_AVG_BYTES=1.0"
ADAPT_ENV="PSPKV_CONFIG=$SRC/conf/pspkv.toml PSPKV_PRECISION=e4m3 PSPKV_ADAPTIVE_PRECISION=1 PSPKV_ADAPTIVE_E=0.5"

log "=== eval $NAME start $(date -u) gpus=$GPUS tp=$TP util=$UTIL maxlen=$MAXLEN ==="

run_serve_case base "--attention-backend FLASH_ATTN" ""
run_serve_case pspkv_e4m3 "--attention-backend PSP_KV --kv-cache-dtype fp8" "$PSPKV_ENV"

if [ "$ADAPTIVE" = "1" ]; then
  run_serve_case pspkv_adaptive "--attention-backend PSP_KV --kv-cache-dtype fp8" "$ADAPT_ENV"
fi

run_quality base "" ""
run_quality pspkv_e4m3 "--attention-backend PSP_KV --kv-cache-dtype fp8" "$PSPKV_ENV"

log "=== eval $NAME done $(date -u) ==="

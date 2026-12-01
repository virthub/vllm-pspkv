#!/usr/bin/env bash
# Compare Cube baseline vs fused-prefill on the four requested scenarios.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUN=/root/zhang/pspkv-cube-graph-20261123
CARD=1
SHAPES=(1x512 1x32768 8x512 8x32768)
ROUNDS=3
FIXTURE=/root/zhang/pspkv-cube-graph-20261123/assets/pspkv_int8_patch.py
for shape in "${SHAPES[@]}"; do
  BATCH=${shape%x*}; INPUT=${shape#*x}
  KV_BYTES=$((4 * 1024**3)); SPLITS=8
  if (( INPUT >= 32768 )); then KV_BYTES=$((8 * 1024**3)); if (( BATCH > 1 )); then KV_BYTES=$((36 * 1024**3)); fi; fi
  for FUSED in 0 1; do
    NAME="cube-graph"; EXTRA=()
    if (( FUSED )); then NAME="cube-graph-fused"; EXTRA+=(--fused-prefill); fi
    OUT="model-${NAME}-b${BATCH}-${INPUT}.json"
    LOG="$RUN/results/$OUT.console.log"
    echo "=== $NAME B=$BATCH input=$INPUT kv=$KV_BYTES splits=$SPLITS ==="
    bash "$HERE/run_pspkv_cube_graph.sh" --card "$CARD" --run-dir "$RUN" \
      --activation-fixture "$FIXTURE" --writer-lib libpspkv-write-nz.so \
      model --model /models/Qwen3-1.7B --engine cube --graph "${EXTRA[@]}" \
      --input "$INPUT" --batch "$BATCH" --output-tokens 32 --rounds "$ROUNDS" \
      --splits "$SPLITS" --kv-bytes "$KV_BYTES" --output "/results/$OUT" > "$LOG" 2>&1
    tail -2 "$LOG"
  done
done
echo ALL_DONE

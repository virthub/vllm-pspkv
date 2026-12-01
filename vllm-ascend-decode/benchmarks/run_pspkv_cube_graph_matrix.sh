#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CARD=4
RUN=/root/zhang/pspkv-cube-graph-20261123
MODES=native-graph,stockc8-graph,vector-graph,cube-graph
SHAPES=1x512,1x32768,8x512,8x32768
LIBRARY=libpspkv-mmad.so
ROUNDS=3
SHORT_SPLITS=8
LONG_SPLITS=8
FIXTURE=/root/zhang/pspkv-decode-20261113/assets/pspkv_int8_patch.py
while [[ $# -gt 0 ]]; do
  case "$1" in
    --card) CARD=$2; shift 2 ;;
    --run-dir) RUN=$2; shift 2 ;;
    --modes) MODES=$2; shift 2 ;;
    --shapes) SHAPES=$2; shift 2 ;;
    --library) LIBRARY=$2; shift 2 ;;
    --rounds) ROUNDS=$2; shift 2 ;;
    --short-splits) SHORT_SPLITS=$2; shift 2 ;;
    --long-splits) LONG_SPLITS=$2; shift 2 ;;
    --activation-fixture) FIXTURE=$2; shift 2 ;;
    *) echo "Unknown option $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$RUN/results"
IFS=, read -ra CASES <<< "$SHAPES"
IFS=, read -ra METHODS <<< "$MODES"
for shape in "${CASES[@]}"; do
  BATCH=${shape%x*}
  INPUT=${shape#*x}
  [[ $BATCH =~ ^[1-9][0-9]*$ && $INPUT =~ ^[1-9][0-9]*$ ]] || exit 2
  KV_BYTES=$((4 * 1024**3))
  SPLITS=$SHORT_SPLITS
  if (( INPUT >= 32768 )); then
    SPLITS=$LONG_SPLITS
    KV_BYTES=$((8 * 1024**3))
    if (( BATCH > 1 )); then KV_BYTES=$((36 * 1024**3)); fi
  fi
  for mode in "${METHODS[@]}"; do
    RESULT="model-$mode-b$BATCH-$INPUT.json"
    if [[ -s $RUN/results/$RESULT ]]; then
      echo "Existing result: $RESULT (use a new run directory to rerun)"
      continue
    fi
    ENGINE=${mode%-*}
    EXECUTION=${mode##*-}
    [[ $ENGINE == native || $ENGINE == stockc8 || $ENGINE == vector || $ENGINE == cube ]] || exit 2
    [[ $EXECUTION == graph || $EXECUTION == eager ]] || exit 2
    OPTIONS=()
    MODE_ARGS=()
    if [[ $ENGINE != native ]]; then OPTIONS+=(--activation-fixture "$FIXTURE"); fi
    if [[ $ENGINE == stockc8 ]]; then ENGINE=native; fi
    if [[ $EXECUTION == graph ]]; then MODE_ARGS+=(--graph); fi
    echo "Running $mode: B=$BATCH input=$INPUT output=32 splits=$SPLITS"
    bash "$HERE/run_pspkv_cube_graph.sh" --card "$CARD" --run-dir "$RUN" --library "$LIBRARY" \
      "${OPTIONS[@]}" model --engine "$ENGINE" "${MODE_ARGS[@]}" \
      --input "$INPUT" --batch "$BATCH" --output-tokens 32 --rounds "$ROUNDS" \
      --splits "$SPLITS" \
      --kv-bytes "$KV_BYTES" --output "/results/$RESULT" \
      > "$RUN/results/$RESULT.console.log" 2>&1
    tail -2 "$RUN/results/$RESULT.console.log"
  done
done
echo "Completed results: $RUN/results"
BUILD=/root/zhang/pspkv-native-build
IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1
SOURCE=$(cd "$HERE/.." && pwd)
docker run --rm -v "$SOURCE:/plugin:ro" -v "$RUN/results:/results" \
  -v "$BUILD:/workspace/pspkv-native-build:ro" \
  --entrypoint /workspace/pspkv-native-build/.venv/bin/python "$IMAGE" \
  /plugin/benchmarks/summarize_pspkv_cube_graph.py /results --csv /results/model-comparison.csv

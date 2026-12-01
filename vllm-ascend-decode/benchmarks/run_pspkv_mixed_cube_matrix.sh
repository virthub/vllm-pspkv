#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Four workload quadrants; independent native and matched custom controls.
set -euo pipefail
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CARD=2
RUN=/root/zhang/pspkv-mixed-matrix-$(date +%Y%m%d-%H%M%S)
SHAPES=1x512,1x32768,8x512,8x32768
ROUNDS=3
OUT=32
BUILD=true
PV=false
PAIR=false
MODEL=/models/Qwen3-1.7B
while [[ $# -gt 0 ]]; do
  case "$1" in
    --card) CARD=$2; shift 2 ;;
    --run-dir) RUN=$2; shift 2 ;;
    --shapes) SHAPES=$2; shift 2 ;;
    --rounds) ROUNDS=$2; shift 2 ;;
    --output-tokens) OUT=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --skip-build) BUILD=false; shift ;;
    --int8-pv) PV=true; shift ;;
    --int8-pair) PAIR=true; shift ;;
    *) echo "Usage: $0 [--card N] [--run-dir DIR] [--shapes BxInput,...] [--rounds N] [--output-tokens N] [--int8-pv] [--int8-pair] [--skip-build]" >&2; exit 2 ;;
  esac
done
[[ $CARD =~ ^[0-9]+$ && $ROUNDS =~ ^[1-9][0-9]*$ && $OUT =~ ^[1-9][0-9]*$ ]] || exit 2
if compgen -G "$RUN/results/final-model-*.json" > /dev/null; then
  echo "Existing model results preserved. Choose a new --run-dir: $RUN" >&2
  exit 2
fi
RUNNER=(bash "$SOURCE/run_pspkv_mixed_cube.sh" --card "$CARD" --run-dir "$RUN")
if $BUILD; then "${RUNNER[@]}" build; fi
VERIFY_ARGS=()
if $PAIR; then VERIFY_ARGS+=(--int8-pair); fi
"${RUNNER[@]}" verify "${VERIFY_ARGS[@]}"
MODES=(native cube_plain_fp16 cube_fp16 cube_int8)
if $PV; then MODES+=(cube_int8_pv); fi
if $PAIR; then
  MODES+=(cube_int8_pair)
  if $PV; then MODES+=(cube_int8_pair_pv); fi
fi
IFS=, read -r -a CASES <<< "$SHAPES"
for shape in "${CASES[@]}"; do
  [[ $shape =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]] || exit 2
  batch=${BASH_REMATCH[1]}; input=${BASH_REMATCH[2]}
  splits=8; bytes=4294967296
  if (( input >= 32768 )); then bytes=8589934592; fi
  if (( batch > 1 && input >= 32768 )); then bytes=34359738368; fi
  if (( batch > 1 && input < 32768 )); then splits=1; fi
  for mode in "${MODES[@]}"; do
    engine=$mode; policy=adaptive
    if [[ $mode == cube_plain_fp16 ]]; then engine=cube_fp16; policy=fp16; fi
    echo "Running $mode: batch=$batch, input=$input, output=$OUT; card=$CARD"
    "${RUNNER[@]}" model --model "$MODEL" --engine "$engine" --kv-policy "$policy" \
      --graph --input "$input" --batch "$batch" --output-tokens "$OUT" --rounds "$ROUNDS" \
      --kv-bytes "$bytes" --splits "$splits" --kv-nmse 0.00005 --q-nmse 0.0001 --p-nmse 0.0001 \
      --output "/results/final-model-$mode-$shape.json" \
      > "$RUN/results/final-model-$mode-$shape.log" 2>&1
  done
done
"${RUNNER[@]}" summary
echo "Results and comparison tables: $RUN/results"

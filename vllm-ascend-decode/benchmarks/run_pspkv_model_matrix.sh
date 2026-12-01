#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CARD=${1:-4}
RESULTS=${2:-/root/zhang/pspkv-decode-models-$(date +%Y%m%d-%H%M%S)}
FIXTURE=${3:-/root/zhang/pspkv-decode-20261113/assets/pspkv_int8_patch.py}
IMPLEMENTATION=${4:-original}
[[ $IMPLEMENTATION == original || $IMPLEMENTATION == optimized ]] || exit 2
CACHE=/root/.cache/modelscope/hub/models/Qwen
mkdir -p "$RESULTS"
printf 'Physical card: %s; implementation: %s; results: %s\n' "$CARD" "$IMPLEMENTATION" "$RESULTS"
# Existing models first, so an independent download can finish meanwhile.
NAMES=(qwen3-06b qwen3-17b qwen3-4b qwen25-15b)
MODELS=("$CACHE/Qwen3-0___6B" /models/Qwen3-1.7B "$CACHE/Qwen3-4B" /models/Qwen2.5-1.5B)
for index in "${!NAMES[@]}"; do
  name=${NAMES[$index]}
  model=${MODELS[$index]}
  for precision in fp16 int8; do
    destination="$RESULTS/$name/$precision"
    if [[ -f $destination/models.json ]]; then
      echo "Existing completed result: $destination/models.json"
      continue
    fi
    fixture_args=()
    if [[ $precision == int8 ]]; then
      fixture_args=(--activation-fixture "$FIXTURE")
      if [[ $IMPLEMENTATION == optimized ]]; then
        fixture_args+=(--writer-assets /root/zhang/pspkv-decode-opt-20261113/assets)
      fi
    fi
    custom_args=()
    if [[ $precision == int8 && $IMPLEMENTATION == optimized ]]; then
      custom_args=(--custom-implementation optimized --writer-library /writer-assets/libpspkv-write.so)
    fi
    echo "Running $name / $precision on card $CARD"
    bash "$HERE/run_pspkv_decode.sh" --card "$CARD" --results "$destination" \
      "${fixture_args[@]}" model --precision "$precision" --model "$model" \
      --input 512 --output-tokens 64 --batch 1 --rounds 4 --warmups 2 "${custom_args[@]}"
  done
done
bash "$HERE/run_pspkv_decode.sh" --card "$CARD" --results "$RESULTS" summary --implementation "$IMPLEMENTATION"

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail
START_NS=$(date +%s%N)
SOURCE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CP_ROOT=${PSPKV_CP_ROOT:-/root/zhang/pspkv-cp-profile-20261105}
BUILD_ROOT=${PSPKV_BUILD_ROOT:-/root/zhang/pspkv-native-build}
IMAGE=${PSPKV_IMAGE:-quay.io/ascend/vllm-ascend:v0.20.2rc1}
FP32_CARDS=${PSPKV_CP_FP32_CARDS:-1,4}
FP16_CARDS=${PSPKV_CP_FP16_CARDS:-6,7}
RESULTS=${PSPKV_CP_RESULTS:-$CP_ROOT/dual-$(date +%Y%m%d-%H%M%S)}
if [[ ! "$FP32_CARDS" =~ ^[0-9]+(,[0-9]+)*$ || ! "$FP16_CARDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo 'CP card groups must be comma-separated card IDs' >&2; exit 2
fi
IFS=, read -r -a GROUP32 <<< "$FP32_CARDS"
IFS=, read -r -a GROUP16 <<< "$FP16_CARDS"
ALL=("${GROUP32[@]}" "${GROUP16[@]}")
if [[ ${#GROUP32[@]} != "${#GROUP16[@]}" || $(printf '%s\n' "${ALL[@]}" | sort -u | wc -l) != "${#ALL[@]}" ]]; then
  echo 'Use equally sized, disjoint physical card groups' >&2; exit 2
fi
if [[ -e "$RESULTS" ]]; then echo 'Select a new PSPKV_CP_RESULTS' >&2; exit 2; fi
for card in "${ALL[@]}"; do
  state=$(npu-smi info -t proc-mem -i "$card" -c 0)
  if [[ "$state" != *'No process in device.'* ]]; then
    echo "NPU $card is occupied; no process was stopped" >&2; exit 1
  fi
done
mkdir -p "$RESULTS"
printf '{"fp32_cards":[%s],"fp16_cards":[%s]}\n' "$FP32_CARDS" "$FP16_CARDS" > "$RESULTS/groups.json"
RUN32=pspkv-cp32-$(date +%Y%m%d-%H%M%S)-$$
RUN16=pspkv-cp16-$(date +%Y%m%d-%H%M%S)-$$
cleanup() { docker stop --time 15 "$RUN32" "$RUN16" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
PSPKV_CP_CARDS=$FP32_CARDS PSPKV_CP_RESULTS=$RESULTS/fp32 PSPKV_CP_RUN_NAME=$RUN32 \
  bash "$SOURCE_ROOT/run.sh" "$@" --modes fp32 > "$RESULTS/fp32-console.log" 2>&1 &
PID32=$!
PSPKV_CP_CARDS=$FP16_CARDS PSPKV_CP_RESULTS=$RESULTS/fp16 PSPKV_CP_RUN_NAME=$RUN16 \
  bash "$SOURCE_ROOT/run.sh" "$@" --modes fp16 > "$RESULTS/fp16-console.log" 2>&1 &
PID16=$!
printf 'Concurrent CP groups: FP32=%s FP16=%s; logs=%s\n' "$FP32_CARDS" "$FP16_CARDS" "$RESULTS"
STATUS32=0
STATUS16=0
wait "$PID32" || STATUS32=$?
wait "$PID16" || STATUS16=$?
if (( STATUS32 != 0 || STATUS16 != 0 )); then
  echo 'CP group failed; inspect per-group logs. No complete comparison produced.' >&2
  exit 1
fi
docker run --rm --entrypoint /workspace/pspkv-native-build/.venv/bin/python \
  -v "$BUILD_ROOT:/workspace/pspkv-native-build:ro" -v "$SOURCE_ROOT:/cp:ro" \
  -v "$RESULTS:/results" "$IMAGE" /cp/summarize.py --output-dir /results \
  --group-dirs fp32,fp16 --launch-start-ns "$START_NS" 2>&1 | tee -p "$RESULTS/terminal.log"
printf 'Host results: %s\n' "$RESULTS"

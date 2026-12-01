#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail
SOURCE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FP32_CARD=${PSPKV_FP32_CARD:-1}
FP16_CARD=${PSPKV_FP16_CARD:-4}
ASSET_ROOT=${PSPKV_ASSET_ROOT:-/root/zhang/pspkv-fp32-run-20261029}
BUILD_ROOT=${PSPKV_BUILD_ROOT:-/root/zhang/pspkv-native-build}
IMAGE=${PSPKV_IMAGE:-quay.io/ascend/vllm-ascend:v0.20.2rc1}
OUTPUT_ROOT=${PSPKV_TTFT_OUTPUT_DIR:-$ASSET_ROOT/ttft-dual-$(date +%Y%m%d-%H%M%S)}
if [[ ! "$FP32_CARD" =~ ^[0-9]+$ || ! "$FP16_CARD" =~ ^[0-9]+$ || "$FP32_CARD" == "$FP16_CARD" ]]; then
  echo "Set PSPKV_FP32_CARD and PSPKV_FP16_CARD to two distinct physical card IDs" >&2
  exit 2
fi
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo "Select a new PSPKV_TTFT_OUTPUT_DIR; existing results will not be overwritten" >&2
  exit 2
fi
for card in "$FP32_CARD" "$FP16_CARD"; do
  state=$(npu-smi info -t proc-mem -i "$card" -c 0)
  if [[ "$state" != *"No process in device."* ]]; then
    echo "NPU $card occupied; no process was stopped: $state" >&2
    exit 1
  fi
done
mkdir -p "$OUTPUT_ROOT"
printf 'FP32 card=%s; FP16 KV card=%s; host results=%s\n' "$FP32_CARD" "$FP16_CARD" "$OUTPUT_ROOT"
printf '{"fp32_card":%s,"fp16_card":%s,"execution":"simultaneous, fixed card assignment"}\n' \
  "$FP32_CARD" "$FP16_CARD" > "$OUTPUT_ROOT/dual-manifest.json"
RUN32=pspkv-ttft-dual32-$(date +%Y%m%d-%H%M%S)-$$
RUN16=pspkv-ttft-dual16-$(date +%Y%m%d-%H%M%S)-$$
cleanup() {
  docker stop --time 15 "$RUN32" "$RUN16" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
PSPKV_NPU_CARD=$FP32_CARD PSPKV_RUN_NAME=$RUN32 PSPKV_TTFT_OUTPUT_DIR=$OUTPUT_ROOT/fp32 \
  bash "$SOURCE_ROOT/ascend/run_fp32_ttft_benchmark.sh" "$@" --worker-mode fp32 \
  > "$OUTPUT_ROOT/fp32-console.log" 2>&1 &
PID32=$!
PSPKV_NPU_CARD=$FP16_CARD PSPKV_RUN_NAME=$RUN16 PSPKV_TTFT_OUTPUT_DIR=$OUTPUT_ROOT/fp16 \
  bash "$SOURCE_ROOT/ascend/run_fp32_ttft_benchmark.sh" "$@" --worker-mode fp16 \
  > "$OUTPUT_ROOT/fp16-console.log" 2>&1 &
PID16=$!
printf 'Both workers launched. Progress logs: %s/{fp32,fp16}-console.log\n' "$OUTPUT_ROOT"
STATUS32=0
STATUS16=0
wait "$PID32" || STATUS32=$?
wait "$PID16" || STATUS16=$?
if (( STATUS32 != 0 || STATUS16 != 0 )); then
  printf '{"status":"failed","fp32_exit":%s,"fp16_exit":%s}\n' \
    "$STATUS32" "$STATUS16" > "$OUTPUT_ROOT/summary.json"
  echo "A worker failed; inspect fp32-console.log and fp16-console.log. No final comparison produced." >&2
  exit 1
fi
# The merger uses only the standard library, in the same uv-managed environment.
docker run --rm --entrypoint /workspace/pspkv-native-build/.venv/bin/python \
  -v "$BUILD_ROOT:/workspace/pspkv-native-build:ro" \
  -v "$SOURCE_ROOT:/benchmark:ro" -v "$OUTPUT_ROOT:/results" \
  "$IMAGE" /benchmark/ascend/merge_fp32_ttft_workers.py --output-dir /results \
  2>&1 | tee -p "$OUTPUT_ROOT/terminal.log"
printf '\nHost results: %s\n' "$OUTPUT_ROOT"

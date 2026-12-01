#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

SOURCE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ASSET_ROOT=${PSPKV_ASSET_ROOT:-/root/zhang/pspkv-fp32-run-20261029}
MODEL_CACHE=${PSPKV_MODEL_CACHE:-/root/vllm-ascend-smoke-cache}
NPU_CARD=${PSPKV_NPU_CARD:-4}
IMAGE=${PSPKV_IMAGE:-quay.io/ascend/vllm-ascend:v0.20.2rc1}
BUILD_ROOT=${PSPKV_BUILD_ROOT:-/root/zhang/pspkv-native-build}
OUTPUT_ROOT=${PSPKV_TTFT_OUTPUT_DIR:-$ASSET_ROOT/ttft-$(date +%Y%m%d-%H%M%S)}
RUN_NAME=${PSPKV_RUN_NAME:-pspkv-ttft-$(date +%Y%m%d-%H%M%S)-$$}

if [[ ! "$NPU_CARD" =~ ^[0-9]+$ ]]; then
  echo "PSPKV_NPU_CARD must be a physical card number" >&2
  exit 2
fi
if [[ ! -d "$ASSET_ROOT" || ! -d "$MODEL_CACHE" ]]; then
  echo "Set PSPKV_ASSET_ROOT and PSPKV_MODEL_CACHE to the existing server directories" >&2
  exit 2
fi
if [[ ! -e /dev/davinci$NPU_CARD ]]; then
  echo "Run this wrapper on the Ascend server; /dev/davinci$NPU_CARD is absent" >&2
  exit 2
fi

# Do not run alongside another workload on the selected card.
CARD_STATE=$(npu-smi info -t proc-mem -i "$NPU_CARD" -c 0)
if [[ "$CARD_STATE" != *"No process in device."* ]]; then
  echo "$CARD_STATE" >&2
  echo "Selected NPU is occupied; no process was stopped" >&2
  exit 1
fi
test -d "$BUILD_ROOT/.venv"
mkdir -p "$OUTPUT_ROOT"
printf '%s\n' "$CARD_STATE" >"$OUTPUT_ROOT/preflight-npu.txt"
printf 'Physical NPU: %s\nHost output directory: %s\n' "$NPU_CARD" "$OUTPUT_ROOT"

stop_own_run() {
  docker stop --time 15 "$RUN_NAME" >/dev/null 2>&1 || true
}
trap 'stop_own_run; exit 130' INT
trap 'stop_own_run; exit 143' TERM

docker run --rm --name "$RUN_NAME" --shm-size=1g \
  -e "ASCEND_VISIBLE_DEVICES=$NPU_CARD" \
  -v "$BUILD_ROOT:/workspace/pspkv-native-build:ro" \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  --device "/dev/davinci$NPU_CARD" --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v "$SOURCE_ROOT:/benchmark:ro" \
  -v "$ASSET_ROOT:/run32:ro" \
  -v "$MODEL_CACHE:/root/.cache" \
  -v "$OUTPUT_ROOT:/results" \
  --entrypoint bash "$IMAGE" -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
P=/workspace/pspkv-native-build/.venv/bin/python
test -x "$P"
if ! timeout 90 "$P" -u -c "import torch, torch_npu; print(\"NPU initialization probe\", flush=True); torch.npu.set_device(0); print(torch.ones(1, device=\"npu\").cpu(), flush=True)"; then
  mkdir -p /results/runtime-diagnostics
  cp -a /root/ascend/log/debug /results/runtime-diagnostics/ 2>/dev/null || true
  echo "NPU initialization failed or timed out; benchmark was not started" >&2
  exit 1
fi
exec "$P" /benchmark/ascend/benchmark_fp32_ttft_npu.py --output-dir /results "$@"
' bash "$@" 2>&1 | tee "$OUTPUT_ROOT/terminal.log"

printf '\nHost results: %s\n' "$OUTPUT_ROOT"

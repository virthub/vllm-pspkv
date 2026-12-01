#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail
LAUNCH_START_NS=$(date +%s%N)
SOURCE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CP_ROOT=${PSPKV_CP_ROOT:-/root/zhang/pspkv-cp-profile-20261105}
BUILD_ROOT=${PSPKV_BUILD_ROOT:-/root/zhang/pspkv-native-build}
MODEL_CACHE=${PSPKV_MODEL_CACHE:-/root/vllm-ascend-smoke-cache}
ASSET_ROOT=${PSPKV_ASSET_ROOT:-/root/zhang/pspkv-fp32-run-20261029}
IMAGE=${PSPKV_IMAGE:-quay.io/ascend/vllm-ascend:v0.20.2rc1}
CARD_LIST=${PSPKV_CP_CARDS:-1,4}
OUTPUT_ROOT=${PSPKV_CP_RESULTS:-$CP_ROOT/results-$(date +%Y%m%d-%H%M%S)}
if [[ ! "$CARD_LIST" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo 'PSPKV_CP_CARDS must contain comma-separated physical card IDs' >&2
  exit 2
fi
IFS=, read -r -a CARDS <<< "$CARD_LIST"
if [[ $(printf '%s\n' "${CARDS[@]}" | sort -u | wc -l) != "${#CARDS[@]}" ]]; then
  echo 'Duplicated CP card IDs' >&2
  exit 2
fi
if [[ -e "$OUTPUT_ROOT" ]]; then
  echo 'Choose a new PSPKV_CP_RESULTS directory' >&2
  exit 2
fi
test -s "$CP_ROOT/assets/libcp-fp32-cube-v2.so"
DEVICES=()
for card in "${CARDS[@]}"; do
  state=$(npu-smi info -t proc-mem -i "$card" -c 0)
  if [[ "$state" != *'No process in device.'* ]]; then
    echo "NPU $card is occupied. No process was stopped: $state" >&2
    exit 1
  fi
  DEVICES+=(--device "/dev/davinci$card")
done
mkdir -p "$OUTPUT_ROOT"
printf '{"physical_cards":[%s],"launch_start_ns":%s}\n' "$CARD_LIST" "$LAUNCH_START_NS" > "$OUTPUT_ROOT/launch.json"
sha256sum "$SOURCE_ROOT"/*.py "$SOURCE_ROOT"/*.sh "$SOURCE_ROOT"/native/*.asc "$CP_ROOT/assets/libcp-fp32-cube-v2.so" > "$OUTPUT_ROOT/source-assets.sha256"
if [[ -f "$CP_ROOT/assets/libcp-cast.so" ]]; then
  sha256sum "$CP_ROOT/assets/libcp-cast.so" >> "$OUTPUT_ROOT/source-assets.sha256"
fi
if [[ -f "$CP_ROOT/assets/libcp-writer.so" ]]; then
  sha256sum "$CP_ROOT/assets/libcp-writer.so" >> "$OUTPUT_ROOT/source-assets.sha256"
fi
RUN_NAME=${PSPKV_CP_RUN_NAME:-pspkv-cp-$(date +%Y%m%d-%H%M%S)-$$}
cleanup() { docker stop --time 15 "$RUN_NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
WORKER=experiment.py
if [[ ${PSPKV_CP_VERIFY:-0} == 1 ]]; then WORKER=verify.py; fi
printf 'New isolated CP test: cards=%s worker=%s output=%s\n' "$CARD_LIST" "$WORKER" "$OUTPUT_ROOT"
timeout --signal=TERM --kill-after=30s "${PSPKV_CP_TIMEOUT_SECONDS:-1800}s" \
  docker run --rm --name "$RUN_NAME" --network host --ipc host \
  -e "ASCEND_VISIBLE_DEVICES=$CARD_LIST" -e "CP_SIZE=${#CARDS[@]}" -e "CP_WORKER=$WORKER" \
  -e "CP_LAUNCH_START_NS=$LAUNCH_START_NS" -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=300 \
  -v "$BUILD_ROOT:/workspace/pspkv-native-build:ro" \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  "${DEVICES[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v "$SOURCE_ROOT:/cp:ro" -v "$CP_ROOT/assets:/cpassets:ro" \
  -v "$ASSET_ROOT:/run32:ro" -v "$MODEL_CACHE:/root/.cache:ro" -v "$OUTPUT_ROOT:/results" \
  --entrypoint bash "$IMAGE" -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
exec /workspace/pspkv-native-build/.venv/bin/python -u /cp/launch.py "$@"
' bash "$@" 2>&1 | tee -p "$OUTPUT_ROOT/worker-console.log"
printf 'Host results: %s\n' "$OUTPUT_ROOT"

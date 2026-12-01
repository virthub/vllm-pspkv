#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
ROOT=${PSPKV_INT8_ROOT:-/root/zhang/pspkv-int8-opt-20261112}
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CARD=${PSPKV_INT8_CARD:-4}
RESULTS=${PSPKV_INT8_RESULTS:-$ROOT/run-$(date +%Y%m%d-%H%M%S)}
WORKER=${PSPKV_INT8_WORKER:-benchmark.py}
[[ "$CARD" =~ ^[0-9]+$ ]] || exit 2
[[ ! -e "$RESULTS" ]] || { echo 'Use a new results directory'; exit 2; }
state=$(npu-smi info -t proc-mem -i "$CARD" -c 0)
[[ "$state" == *'No process in device.'* ]] || { echo "NPU $CARD occupied: $state"; exit 1; }
mkdir -p "$RESULTS" "$ROOT/assets"
sha256sum "$SOURCE"/*.py "$SOURCE"/*.sh > "$RESULTS/source.sha256"
sha256sum "$SOURCE"/native/*.asc "$SOURCE"/native/*.py >> "$RESULTS/source.sha256"
if [[ -f "$ROOT/assets/libint8-writer.so" ]]; then
  sha256sum "$ROOT/assets/libint8-writer.so" >> "$RESULTS/source.sha256"
fi
if [[ -f "$ROOT/assets/libint8-ops.so" ]]; then
  sha256sum "$ROOT/assets/libint8-ops.so" >> "$RESULTS/source.sha256"
fi
if [[ -f "$ROOT/assets/libint8-prefill.so" ]]; then
  sha256sum "$ROOT/assets/libint8-prefill.so" >> "$RESULTS/source.sha256"
fi
if [[ -f "$ROOT/assets/libint8-dispatch.so" ]]; then
  sha256sum "$ROOT/assets/libint8-dispatch.so" >> "$RESULTS/source.sha256"
fi
for lib in libint8-folded.so libint8-prefill64.so libint8-graph.so; do
  if [[ -f "$ROOT/assets/$lib" ]]; then
    sha256sum "$ROOT/assets/$lib" >> "$RESULTS/source.sha256"
  fi
done
printf '%s\n' "PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}" \
  > "$RESULTS/allocator.txt"
printf 'Physical card=%s results=%s worker=%s\n' "$CARD" "$RESULTS" "$WORKER"
NAME=${PSPKV_INT8_RUN_NAME:-pspkv-i8opt-$(date +%Y%m%d-%H%M%S)-$$}
cleanup() { docker stop --time 15 "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker run --rm --name "$NAME" --network host --ipc host \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e "INT8_WORKER=$WORKER" -e PYTHONUNBUFFERED=1 \
  -e "PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:False}" \
  -v /root/zhang/pspkv-native-build:/workspace/pspkv-native-build:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /root/vllm-ascend-smoke-cache:/root/.cache:ro \
  -v /root/zhang/pspkv-fp32-run-20261029:/run32:ro \
  -v "$SOURCE:/int8:ro" -v "$RESULTS:/results" -v "$ROOT/assets:/assets" \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
exec /workspace/pspkv-native-build/.venv/bin/python -u "/int8/$INT8_WORKER" "$@"
' bash "$@" 2>&1 | tee -p "$RESULTS/console.log"
echo "Saved: $RESULTS"

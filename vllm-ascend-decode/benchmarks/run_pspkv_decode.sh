#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CARD=1
ASSETS=/root/zhang/pspkv-decode-20261113/assets
RESULTS=/root/zhang/pspkv-decode-20261113/results
BUILD=/root/zhang/pspkv-native-build
MODEL_CACHE=/root/vllm-ascend-smoke-cache
IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1
FIXTURE=
MODELS_DIR=/root/zhang/models
WRITER_ASSETS=/root/zhang/pspkv-decode-opt-20261113/assets
while [[ $# -gt 0 ]]; do
  case "$1" in
    --card) CARD=$2; shift 2 ;;
    --assets) ASSETS=$2; shift 2 ;;
    --results) RESULTS=$2; shift 2 ;;
    --build-root) BUILD=$2; shift 2 ;;
    --model-cache) MODEL_CACHE=$2; shift 2 ;;
    --activation-fixture) FIXTURE=$2; shift 2 ;;
    --models-dir) MODELS_DIR=$2; shift 2 ;;
    --writer-assets) WRITER_ASSETS=$2; shift 2 ;;
    build|kernel|vllm|model|profile|summary|opt-summary) TASK=$1; shift; break ;;
    *) echo "Usage: $0 [--card N] [--results DIR] [--activation-fixture FILE] {build|kernel|vllm|model|profile|summary|opt-summary} [arguments]" >&2; exit 2 ;;
  esac
done
[[ ${TASK:-} && $CARD =~ ^[0-9]+$ ]] || { echo 'Task and numeric card required' >&2; exit 2; }
if [[ $TASK == summary || $TASK == opt-summary ]]; then
  mkdir -p "$RESULTS"
  if [[ $TASK == summary ]]; then
    SUMMARY_COMMAND=(/plugin/benchmarks/summarize_pspkv_models.py --root /results --decode-samples)
  else
    SUMMARY_COMMAND=(/plugin/benchmarks/summarize_pspkv_opt.py --root /results)
  fi
  # Summarizing completed files needs no NPU and may run while cards are busy.
  docker run --rm -v "$SOURCE:/plugin:ro" -v "$RESULTS:/results" \
    -v "$BUILD:/workspace/pspkv-native-build:ro" -v "$MODEL_CACHE:/root/.cache:ro" \
    -v "$MODELS_DIR:/models:ro" --entrypoint /workspace/pspkv-native-build/.venv/bin/python \
    "$IMAGE" "${SUMMARY_COMMAND[@]}" "$@" 2>&1 | tee "$RESULTS/$TASK.log"
  exit
fi
[[ -d $BUILD/.venv && -e /dev/davinci$CARD ]] || { echo 'Run on the Ascend host with the existing uv environment' >&2; exit 2; }
STATE=$(npu-smi info -t proc-mem -i "$CARD" -c 0)
[[ $STATE == *"No process in device."* ]] || { echo "$STATE"; echo 'Card occupied; no process stopped'; exit 1; }
mkdir -p "$ASSETS" "$RESULTS"
printf '%s\n' "$STATE" > "$RESULTS/preflight-npu.txt"
EXTRA=()
FIXTURE_ARGS=()
if [[ -d $MODELS_DIR ]]; then
  EXTRA+=(-v "$MODELS_DIR:/models:ro")
fi
if [[ -d $WRITER_ASSETS ]]; then
  EXTRA+=(-v "$WRITER_ASSETS:/writer-assets:ro")
fi
if [[ $FIXTURE ]]; then
  [[ -f $FIXTURE ]] || exit 2
  EXTRA+=(-v "$FIXTURE:/fixture.py:ro" -e PSPKV_INT8_KV=1)
  FIXTURE_ARGS=(--activation-fixture /fixture.py)
fi
case "$TASK" in
  build) COMMAND=(/plugin/csrc/attention/pspkv_decode/build.py /assets/libpspkv-decode.so) ;;
  kernel) COMMAND=(/plugin/benchmarks/bench_pspkv_decode.py --library /assets/libpspkv-decode.so --output /results/kernel.json) ;;
  vllm) COMMAND=(/plugin/benchmarks/bench_pspkv_decode_vllm.py --library /assets/libpspkv-decode.so --output /results/vllm.json "${FIXTURE_ARGS[@]}") ;;
  model) COMMAND=(/plugin/benchmarks/bench_pspkv_models.py --library /assets/libpspkv-decode.so --output /results/models.json "${FIXTURE_ARGS[@]}") ;;
  profile) COMMAND=(/plugin/benchmarks/profile_pspkv_batch_vllm.py --library /assets/libpspkv-decode.so --output /results/profile.json "${FIXTURE_ARGS[@]}") ;;
esac
docker run --rm --name "pspkv-paged-${TASK}-$(date +%s)-$$" --shm-size=2g \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -v "$SOURCE:/plugin:ro" -v "$ASSETS:/assets" -v "$RESULTS:/results" \
  -v "$BUILD:/workspace/pspkv-native-build:ro" -v "$MODEL_CACHE:/root/.cache" \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  "${EXTRA[@]}" --entrypoint bash "$IMAGE" -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export OMP_NUM_THREADS=4
    exec /workspace/pspkv-native-build/.venv/bin/python -u "$@"
  ' bash "${COMMAND[@]}" "$@" 2>&1 | tee "$RESULTS/$TASK.log"

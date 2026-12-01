#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CARD=1
RUN=/root/zhang/pspkv-cube-graph-20261123
BUILD=/root/zhang/pspkv-native-build
MODELS=/root/zhang/models
CACHE=/root/vllm-ascend-smoke-cache
IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1
FIXTURE=
WRITER=/root/zhang/pspkv-decode-opt-20261113/assets
ENGINE_LIBRARY=libpspkv-mmad.so
WRITER_LIB=libpspkv-write-nz.so
while [[ $# -gt 0 ]]; do
  case "$1" in
    --card) CARD=$2; shift 2 ;;
    --run-dir) RUN=$2; shift 2 ;;
    --build-root) BUILD=$2; shift 2 ;;
    --models-dir) MODELS=$2; shift 2 ;;
    --image) IMAGE=$2; shift 2 ;;
    --activation-fixture) FIXTURE=$2; shift 2 ;;
    --library) ENGINE_LIBRARY=$2; shift 2 ;;
    --writer-lib) WRITER_LIB=$2; shift 2 ;;
    --writer-assets) WRITER=$2; shift 2 ;;
    build|build-reference|build-writer|verify|verify-legacy|kernel|model) TASK=$1; shift; break ;;
    *) echo "Usage: $0 [--card N] [--run-dir DIR] [--activation-fixture FILE] {build|build-reference|verify|verify-legacy|kernel|model} [benchmark arguments]" >&2; exit 2 ;;
  esac
done
[[ ${TASK:-} && $CARD =~ ^[0-9]+$ ]] || exit 2
[[ -d $BUILD/.venv && -e /dev/davinci$CARD ]] || exit 2
mkdir -p "$RUN/assets" "$RUN/results"
if [[ $TASK != build && $TASK != build-reference ]]; then
  STATE=$(npu-smi info -t proc-mem -i "$CARD" -c 0)
  [[ $STATE == *"No process in device."* ]] || { echo "$STATE"; echo 'Card occupied; nothing stopped'; exit 1; }
fi
EXTRA=()
FIXTURE_ARGS=()
if [[ $FIXTURE ]]; then
  [[ -f $FIXTURE ]] || exit 2
  EXTRA+=(-v "$FIXTURE:/fixture.py:ro" -e PSPKV_INT8_KV=1)
  FIXTURE_ARGS=(--activation-fixture /fixture.py)
fi
case "$TASK" in
  build) COMMAND=(/plugin/csrc/attention/pspkv_decode/build.py /assets/libpspkv-mmad.so --source paged_decode_mmad256.asc --link-tiling) ;;
  build-reference) COMMAND=(/plugin/csrc/attention/pspkv_decode/build.py /assets/libpspkv-cube.so --source paged_decode_cube.asc --link-tiling) ;;
  build-writer) COMMAND=(/plugin/csrc/attention/pspkv_decode/build.py "/assets/$WRITER_LIB" --source paged_quant_write.asc) ;;
  verify) COMMAND=(/plugin/benchmarks/bench_pspkv_cube_graph.py --library "/assets/$ENGINE_LIBRARY" --writer-library /writer-assets/libpspkv-write.so --verify-only --output /results/verify.json) ;;
  verify-legacy) COMMAND=(/plugin/benchmarks/bench_pspkv_decode.py --library "/assets/$ENGINE_LIBRARY" --skip-benchmark --output /results/verify-legacy.json) ;;
  kernel) COMMAND=(/plugin/benchmarks/bench_pspkv_cube_graph.py --library "/assets/$ENGINE_LIBRARY" --output /results/kernel.json) ;;
  model) COMMAND=(/plugin/benchmarks/bench_pspkv_graph_vllm.py --library "/assets/$ENGINE_LIBRARY" --writer-library "/assets/$WRITER_LIB" --output /results/model.json "${FIXTURE_ARGS[@]}") ;;
esac
docker run --rm --name "pspkv-cube-graph-$TASK-$(date +%s)-$$" --shm-size=4g \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e OMP_NUM_THREADS=4 \
  -e "PSPKV_FUSED_PREFILL_MAX_TOKENS=${PSPKV_FUSED_PREFILL_MAX_TOKENS:-1024}" \
  -v "$SOURCE:/plugin:ro" -v "$RUN/assets:/assets" -v "$RUN/results:/results" \
  -v "$BUILD:/workspace/pspkv-native-build:ro" -v "$MODELS:/models:ro" -v "$CACHE:/root/.cache" \
  -v "$WRITER:/writer-assets:ro" \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  "${EXTRA[@]}" --entrypoint bash "$IMAGE" -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /workspace/pspkv-native-build/.venv/bin/python -u "$@"
  ' bash "${COMMAND[@]}" "$@" 2>&1 | tee "$RUN/results/$TASK-$(date +%Y%m%d-%H%M%S).log"

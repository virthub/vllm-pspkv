#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOURCE=$(cd "$HERE/.." && pwd)
TASK=${1:-verify}
CARD=${2:-4}
RESULTS=${3:-/root/zhang/pspkv-mixed-20261113/results}
shift "$(( $# >= 3 ? 3 : $# ))"
[[ $CARD =~ ^[0-9]+$ ]] || exit 2
STATE=$(npu-smi info -t proc-mem -i "$CARD" -c 0)
[[ $STATE == *"No process in device."* ]] || { echo "$STATE"; echo 'Card occupied; nothing stopped'; exit 1; }
mkdir -p "$RESULTS"
printf '%s\n' "$STATE" > "$RESULTS/preflight-npu.txt"
case "$TASK" in
  verify) COMMAND=(/plugin/benchmarks/verify_pspkv_mixed.py --library /assets/libpspkv-mixed.so --output /results/verify.json) ;;
  model) COMMAND=(/plugin/benchmarks/bench_pspkv_mixed_vllm.py --library /assets/libpspkv-mixed.so --output /results/benchmark.json) ;;
  *) echo "Usage: $0 {verify|model} CARD RESULTS [arguments]" >&2; exit 2 ;;
esac
docker run --rm --name "pspkv-mixed-$TASK-$(date +%s)-$$" --shm-size=2g \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -v "$SOURCE:/plugin:ro" -v /root/zhang/pspkv-mixed-20261113/assets:/assets:ro -v "$RESULTS:/results" \
  -v /root/zhang/pspkv-native-build:/workspace/pspkv-native-build:ro \
  -v /root/vllm-ascend-smoke-cache:/root/.cache -v /root/zhang/models:/models:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export OMP_NUM_THREADS=4
    exec /workspace/pspkv-native-build/.venv/bin/python -u "$@"
  ' bash "${COMMAND[@]}" "$@" 2>&1 | tee "$RESULTS/$TASK.log"

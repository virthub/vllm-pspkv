#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOURCE=$(cd "$HERE/.." && pwd)
CARD=${1:-4}
RESULTS=${2:-/root/zhang/pspkv-decode-opt-20261113/benchmark}
ASSETS=/root/zhang/pspkv-decode-opt-20261113/assets
OLD_ASSETS=/root/zhang/pspkv-decode-20261113/assets
BUILD=/root/zhang/pspkv-native-build
MODEL=/models/Qwen3-1.7B
[[ $CARD =~ ^[0-9]+$ ]] || exit 2
mkdir -p "$RESULTS/ablation"
bash "$HERE/run_pspkv_decode.sh" --card "$CARD" --results "$RESULTS/fp16-before" \
  model --precision fp16 --model "$MODEL" --rounds 4 --warmups 2
STATE=$(npu-smi info -t proc-mem -i "$CARD" -c 0)
[[ $STATE == *"No process in device."* ]] || { echo "$STATE"; exit 1; }
docker run --rm --name "pspkv-decode-opt-$(date +%s)-$$" --shm-size=2g \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e PSPKV_INT8_KV=1 \
  -v "$SOURCE:/plugin:ro" -v "$ASSETS:/assets:ro" -v "$OLD_ASSETS:/old-assets:ro" \
  -v "$RESULTS/ablation:/results" -v "$BUILD:/workspace/pspkv-native-build:ro" \
  -v /root/zhang/models:/models:ro -v /root/vllm-ascend-smoke-cache:/root/.cache \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export OMP_NUM_THREADS=4
    exec /workspace/pspkv-native-build/.venv/bin/python -u \
      /plugin/benchmarks/bench_pspkv_decode_opt.py --model "$1" \
      --library /old-assets/libpspkv-decode.so --writer-library /assets/libpspkv-write.so \
      --activation-fixture /old-assets/pspkv_int8_patch.py --output /results/optimization.json --rounds 4
  ' bash "$MODEL" 2>&1 | tee "$RESULTS/ablation/terminal.log"
bash "$HERE/run_pspkv_decode.sh" --card "$CARD" --results "$RESULTS/fp16-after" \
  model --precision fp16 --model "$MODEL" --rounds 4 --warmups 2
echo "Optimization and bracketing FP16 controls saved: $RESULTS"
bash "$HERE/run_pspkv_decode.sh" --card "$CARD" --results "$RESULTS" opt-summary

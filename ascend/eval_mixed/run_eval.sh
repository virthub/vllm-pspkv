#!/usr/bin/env bash
set -euo pipefail
MODE=${1:?mode}; DATASET=${2:?dataset}; LIMIT=${3:-5}; CARD=${4:-4}
NAME="pspkv-eval-${MODE}-${DATASET}-$$"
docker run --rm --name "$NAME" --shm-size=2g \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -v /root/zhang/vllm-ascend-pspkv-decode:/plugin:ro \
  -v /root/zhang/pspkv-mixed-20261113/assets:/assets:ro \
  -v /root/zhang/pspkv-mixed-eval-20261114:/eval:ro \
  -v /root/zhang/pspkv-mixed-eval-20261114/results:/results \
  -v /root/zhang/pspkv-native-build:/workspace/pspkv-native-build:ro \
  -v /root/zhang/models:/models:ro -v /root/vllm-ascend-smoke-cache:/root/.cache \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
    set -e
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    export OMP_NUM_THREADS=4
    exec /workspace/pspkv-native-build/.venv/bin/python -u /eval/scripts/eval_pspkv_mixed_accuracy.py "$@"
  ' bash --model /models/Qwen3-1.7B --library /assets/libpspkv-mixed.so --plugin-root /plugin \
     --dataset "$DATASET" --data "/eval/datasets/$([ "$DATASET" = mmlupro ] && echo mmlupro_test.jsonl || ([ "$DATASET" = gsm8k ] && echo gsm8k_test.jsonl || echo HumanEval.jsonl.gz))" \
     --mode "$MODE" --limit "$LIMIT" --output "/results/${MODE}-${DATASET}.json" 2>&1 | tee "/root/zhang/pspkv-mixed-eval-20261114/results/${MODE}-${DATASET}.log"

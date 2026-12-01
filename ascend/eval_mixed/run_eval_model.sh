#!/usr/bin/env bash
set -euo pipefail

# Usage: run_eval_model.sh MODEL MODE DATASET LIMIT CARD TAG [SEED]
MODEL=${1:?model}; MODE=${2:?mode}; DATASET=${3:?dataset}; LIMIT=${4:-5}; CARD=${5:?card}; TAG=${6:?tag}; SEED=${7:-0}

case "$DATASET" in
  mmlupro) DATA=mmlupro_test.jsonl ;;
  gsm8k) DATA=gsm8k_test.jsonl ;;
  humaneval) DATA=HumanEval.jsonl.gz ;;
  *) echo "bad dataset $DATASET" >&2; exit 2 ;;
esac

NAME="pspkv-eval-${TAG}"
RESULT_ROOT=/root/zhang/pspkv-mixed-eval-20261114
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run --rm --name "$NAME" --shm-size=2g \
  --device "/dev/davinci$CARD" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -e "ASCEND_VISIBLE_DEVICES=$CARD" -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -v /root/zhang/vllm-ascend-pspkv-decode:/plugin:ro \
  -v /root/zhang/pspkv-mixed-20261113/assets:/assets:ro \
  -v "$RESULT_ROOT:/eval:ro" \
  -v "$RESULT_ROOT/results:/results" \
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
  ' bash --model "/models/$MODEL" --library /assets/libpspkv-mixed.so --plugin-root /plugin \
     --dataset "$DATASET" --data "/eval/datasets/$DATA" \
     --mode "$MODE" --limit "$LIMIT" --seed "$SEED" --output "/results/${TAG}.json" \
     2>&1 | tee "$RESULT_ROOT/results/${TAG}.log"

#!/usr/bin/env bash
# Latest Qwen that fits this 8-card node: Qwen3.5-35B-A3B hybrid MoE, TP=2 on cards 4,6.
set -euo pipefail
CARDS=${SMOKE_CARDS:-4,6}
WORKDIR=/root/zhang/70b-feasibility-20261110
LOG="$WORKDIR/35b-tp2.log"
CARD_ARR=(${CARDS//,/ })
N=${#CARD_ARR[@]}
LOGICAL=$(seq -s, 0 $((N - 1)))
for card in ${CARD_ARR[@]}; do
  state=$(npu-smi info -t proc-mem -i "$card" -c 0 2>/dev/null || true)
  if [[ "$state" != *'No process in device.'* ]]; then
    echo "NPU $card is occupied: $state" >&2
    exit 1
  fi
done
DEVICES=()
for card in ${CARD_ARR[@]}; do DEVICES+=(--device "/dev/davinci$card"); done
nohup timeout 1800 docker run --rm --name pspkv-35b-smoke --network host --ipc host \
  -e "ASCEND_RT_VISIBLE_DEVICES=$LOGICAL" \
  -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=600 \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  "${DEVICES[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /data/model-pvc:/models:ro \
  -v "$WORKDIR":/work:ro \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.22.1rc1 -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; python -u /work/smoke_generic.py /models/Qwen3.5-35B-A3B 2 4096' \
  > "$LOG" 2>&1 &
echo "launched cards=$CARDS logical=$LOGICAL log=$LOG"

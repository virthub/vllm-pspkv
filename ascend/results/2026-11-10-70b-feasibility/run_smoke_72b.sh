#!/usr/bin/env bash
# Launch the 72B TP=4 smoke test in a detached container on cards 1,4,6,7.
set -euo pipefail
CARDS=${SMOKE_CARDS:-1,4,6,7}
WORKDIR=/root/zhang/70b-feasibility-20261110
mkdir -p "$WORKDIR"
CARD_ARR=(${CARDS//,/ })
N=${#CARD_ARR[@]}
# The container only exposes the selected /dev/davinci* nodes; inside it the
# driver re-enumerates them as logical 0..N-1, so the vLLM/torch_npu visible
# list must be the logical range, NOT the physical card ids.
LOGICAL=$(seq -s, 0 $((N - 1)))
for card in ${CARD_ARR[@]}; do
  state=$(npu-smi info -t proc-mem -i "$card" -c 0 2>/dev/null || true)
  if [[ "$state" != *'No process in device.'* ]]; then
    echo "NPU $card is occupied: $state" >&2
    exit 1
  fi
done
NAME=pspkv-72b-smoke-$(date +%s)
LOG="$WORKDIR/$NAME.log"
DEVICES=()
for card in ${CARDS//,/ }; do DEVICES+=(--device "/dev/davinci$card"); done
nohup docker run --rm --name "$NAME" --network host --ipc host \
  -e "ASCEND_RT_VISIBLE_DEVICES=$LOGICAL" \
  -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=600 \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  "${DEVICES[@]}" --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /data/models:/models:ro \
  -v /root/zhang/70b-feasibility-20261110:/work:ro \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -lc \
  'source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true; python -u /work/smoke_72b.py' \
  > "$LOG" 2>&1 &
echo "$NAME" > "$WORKDIR/current-name"
echo "launched name=$NAME cards=$CARDS log=$LOG"

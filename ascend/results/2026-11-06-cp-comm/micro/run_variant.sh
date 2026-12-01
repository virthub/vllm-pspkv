#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Launch ONE isolated HCCL micro-benchmark container variant on physical NPU 0/1.
# Usage: run_variant.sh <variant-name> [KEY=VALUE ...extra container env]
# Results: /root/zhang/pspkv-cp-comm-20261106/micro/results/<variant-name>/
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <variant> [KEY=VALUE ...]" >&2
  exit 2
fi
VARIANT=$1
shift

BASE=${MICRO_BASE:-/root/zhang/pspkv-cp-comm-20261106/micro}
SCRIPTS=$BASE/scripts
IMAGE=${MICRO_IMAGE:-quay.io/ascend/vllm-ascend:v0.20.2rc1}
CARDS=${MICRO_CARDS:-0,1}
IFS=, read -r -a CARD_ARR <<< "$CARDS"
OUT=$BASE/results/$VARIANT
RUN_NAME=micro-$VARIANT-$(date +%Y%m%d-%H%M%S)

if [[ -e $OUT ]]; then
  echo "refusing to overwrite existing results dir: $OUT" >&2
  exit 2
fi
for card in "${CARD_ARR[@]}"; do
  state=$(/usr/local/sbin/npu-smi info -t proc-mem -i "$card" -c 0)
  if [[ "$state" != *"No process in device."* ]]; then
    echo "NPU $card is occupied, aborting without touching anything: $state" >&2
    exit 1
  fi
done
DEVICE_ARGS=()
for card in "${CARD_ARR[@]}"; do
  DEVICE_ARGS+=(--device "/dev/davinci$card")
done

mkdir -p "$OUT"
{
  echo "variant=$VARIANT"
  echo "start=$(date -Is)"
  echo "image=$IMAGE"
  echo "image_id=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  echo "cards=$CARDS"
  echo "extra_env=$*"
} > "$OUT/run-meta.txt"
for card in "${CARD_ARR[@]}"; do
  /usr/local/sbin/npu-smi info -t proc-mem -i "$card" -c 0 > "$OUT/npu-before-$card.txt"
done
/usr/local/sbin/npu-smi info -t topo > "$OUT/topo.txt" 2>/dev/null || true

ENV_ARGS=(-e "ASCEND_VISIBLE_DEVICES=$CARDS")
for kv in "$@"; do
  ENV_ARGS+=(-e "$kv")
done

DOCKER=(
  docker run --rm --name "$RUN_NAME" --network host --ipc host
  "${ENV_ARGS[@]}"
  -e HCCL_CONNECT_TIMEOUT=120 -e HCCL_EXEC_TIMEOUT=300
  -e "MICRO_VARIANT=$VARIANT"
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro
  -v /usr/local/dcmi:/usr/local/dcmi:ro
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro
  "${DEVICE_ARGS[@]}"
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc
  -v "$SCRIPTS:/bench:ro" -v "$OUT:/results"
  --entrypoint bash "$IMAGE" -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
echo "=== container CANN version ==="
cat /usr/local/Ascend/cann-*/compiler/version.info 2>/dev/null | head -3 || true
ls -d /usr/local/Ascend/cann-* 2>/dev/null || true
echo "=== driver version ==="
cat /usr/local/Ascend/driver/version.info 2>/dev/null | head -8 || true
cat /etc/ascend_install.info 2>/dev/null | head -8 || true
echo "=== HCCL/ASCEND/PYTORCH env ==="
env | grep -E "^(HCCL|ASCEND|PYTORCH_NPU)" | sort || true
cd /bench
exec python -u launch.py
'
)
printf '%s\n' "${DOCKER[*]}" > "$OUT/command.txt"

cleanup() { docker stop --time 15 "$RUN_NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM

set +e
timeout --signal=TERM --kill-after=30s 300s "${DOCKER[@]}" 2>&1 | tee -p "$OUT/console.log"
rc=${PIPESTATUS[0]}
set -e
{
  echo "rc=$rc"
  echo "end=$(date -Is)"
} >> "$OUT/run-meta.txt"
docker ps --filter "name=$RUN_NAME" --format '{{.Names}} {{.Status}}' > "$OUT/container-after.txt"
for card in "${CARD_ARR[@]}"; do
  /usr/local/sbin/npu-smi info -t proc-mem -i "$card" -c 0 > "$OUT/npu-after-$card.txt"
done
echo "variant $VARIANT finished rc=$rc -> $OUT"
exit "$rc"

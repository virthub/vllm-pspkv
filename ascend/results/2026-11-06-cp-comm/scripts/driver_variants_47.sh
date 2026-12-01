#!/usr/bin/env bash
# Serial driver for the HCCL micro-benchmark variants on physical NPU 4,7.
set -u
BASE=/root/zhang/pspkv-cp-comm-20261106/micro
LOG=$BASE/driver-$(date +%Y%m%d-%H%M%S).log
exec >"$LOG" 2>&1
echo "driver start $(date -Is)"

export MICRO_CARDS=${MICRO_CARDS:-4,7}
run() {
  local name=$1
  shift
  echo "############ $name start $(date -Is)"
  bash "$BASE/scripts/run_variant.sh" "$name" "$@"
  echo "############ $name done rc=$? $(date -Is)"
}

run default-47
run aiv-47 HCCL_OP_EXPANSION_MODE=AIV
run buf64-47 HCCL_BUFFSIZE=64
run buf512-47 HCCL_BUFFSIZE=512
run algo-ring-47 HCCL_ALGO=Ring
echo "driver done $(date -Is)"

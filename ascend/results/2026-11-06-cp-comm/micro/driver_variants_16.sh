#!/usr/bin/env bash
# Serial driver for the HCCL micro-benchmark variants on physical NPU 1,6.
set -u
BASE=/root/zhang/pspkv-cp-comm-20261106/micro
LOG=$BASE/driver16-$(date +%Y%m%d-%H%M%S).log
exec >"$LOG" 2>&1
echo "driver16 start $(date -Is)"
export MICRO_CARDS=1,6
run() {
  local name=$1
  shift
  echo "############ $name start $(date -Is)"
  bash "$BASE/scripts/run_variant.sh" "$name" "$@"
  echo "############ $name done rc=$? $(date -Is)"
}
run default16-v2
run aiv-16 HCCL_OP_EXPANSION_MODE=AIV
run buf64-16 HCCL_BUFFSIZE=64
run buf512-16 HCCL_BUFFSIZE=512
run algo-ring-16 HCCL_ALGO=Ring
run dep-16 MICRO_WORKER=bench_dep.py
echo "driver16 done $(date -Is)"

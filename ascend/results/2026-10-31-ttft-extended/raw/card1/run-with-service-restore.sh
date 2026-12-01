#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail
RUN_ROOT=/root/zhang/pspkv-fp32-run-20261029/ttft-card1-20261031-0634
SOURCE_ROOT=/root/zhang/pspkv-fp32-run-20261029/ttft-source-20261031
SERVICE_ID=3af3cfe711ba766e98e640b064854988c5403e54faa9264932827c8d91c63a4f
mkdir -p "$RUN_ROOT"

restore_service() {
  local benchmark_status=$?
  trap - EXIT
  printf '%s\n' "$benchmark_status" >"$RUN_ROOT/benchmark-exit-code.txt"
  docker start "$SERVICE_ID" >"$RUN_ROOT/service-restore.log" 2>&1 || {
    echo "Service restoration failed; inspect service-restore.log" >&2
    exit 1
  }
  date -u >"$RUN_ROOT/finished-utc.txt"
  exit "$benchmark_status"
}

# This exact single-card service was selected with explicit user authorization.
test "$(docker inspect "$SERVICE_ID" --format '{{.State.Running}}')" = true
docker inspect "$SERVICE_ID" --format \
  'Id={{.Id}} Name={{.Name}} AutoRemove={{.HostConfig.AutoRemove}} Restart={{.HostConfig.RestartPolicy.Name}} Devices={{json .HostConfig.Devices}}' \
  >"$RUN_ROOT/paused-service.txt"
npu-smi info >"$RUN_ROOT/npu-before.txt"
date -u >"$RUN_ROOT/started-utc.txt"
trap restore_service EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
docker stop --time 30 "$SERVICE_ID" >"$RUN_ROOT/service-stop.log" 2>&1
PSPKV_NPU_CARD=1 PSPKV_TTFT_OUTPUT_DIR="$RUN_ROOT/benchmark" \
  bash "$SOURCE_ROOT/ascend/run_fp32_ttft_benchmark.sh" --phase all

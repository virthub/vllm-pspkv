#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-quad-20261129
finish() { echo "$?" > "$TASK_ROOT/results/retry-controller-exit-code"; }
trap finish EXIT
bash "$TASK_ROOT/quality-retry.sh" > "$TASK_ROOT/results/quality-retry-controller.log" 2>&1
bash "$TASK_ROOT/model-retry.sh" > "$TASK_ROOT/results/model-retry-controller.log" 2>&1

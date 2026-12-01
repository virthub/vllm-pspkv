#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-quad-20261129
while [[ ! -f $TASK_ROOT/main-primary1/results/model-primary1-exit-code ]]; do sleep 3; done
read -r result < "$TASK_ROOT/main-primary1/results/model-primary1-exit-code"
echo "$result" > "$TASK_ROOT/results/model-retry-exit-code"
exit "$result"

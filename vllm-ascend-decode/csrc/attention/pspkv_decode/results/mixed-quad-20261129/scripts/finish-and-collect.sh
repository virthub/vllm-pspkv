#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-quad-20261129
finish() { echo "$?" > "$TASK_ROOT/results/collection-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/retry-controller-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/retry-controller-exit-code") == 0 ]] || exit 2
[[ $(cat "$TASK_ROOT/quality-retry/results/exit-code") == 0 ]] || exit 2
[[ $(cat "$TASK_ROOT/main-primary1/results/model-primary1-exit-code") == 0 ]] || exit 2
bash "$TASK_ROOT/collect-final.sh"

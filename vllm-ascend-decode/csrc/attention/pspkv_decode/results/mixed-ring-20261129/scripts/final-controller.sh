#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-ring-20261129
finish() { echo "$?" > "$TASK_ROOT/results/final-exit-code"; }
trap finish EXIT
bash "$TASK_ROOT/selection-final.sh"
bash "$TASK_ROOT/model-final.sh"
bash "$TASK_ROOT/quality-final.sh"
bash "$TASK_ROOT/profile-final.sh"

#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
finish() { echo "$?" > "$TASK_ROOT/results/rebuild-r3-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/prefix-r2b-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/prefix-r2b-exit-code") == 0 ]] || exit 2
# Keep the idle worker holding NPU1 while compiling. No shared GPU is reset.
tar -xzf "$TASK_ROOT/overlay-r3.tar.gz" -C "$TASK_ROOT/source"
bash "$TASK_ROOT/screen-r3.sh"

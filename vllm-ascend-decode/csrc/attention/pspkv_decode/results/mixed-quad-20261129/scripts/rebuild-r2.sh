#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-quad-20261129
finish() { echo "$?" > "$TASK_ROOT/results/rebuild-r2-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/screen-r1b-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/screen-r1b-exit-code") == 0 ]] || exit 2
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/r1b-worker-stop.log" 2>&1
cp "$TASK_ROOT/mixed_cube_quad_worker-r2.h" "$TASK_ROOT/source/csrc/attention/pspkv_decode/mixed_cube_quad_worker.h"
bash "$TASK_ROOT/screen-r2.sh"

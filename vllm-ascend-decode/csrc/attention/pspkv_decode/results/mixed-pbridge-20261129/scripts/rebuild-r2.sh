#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
[[ $(cat "$TASK_ROOT/results/screen-r1-exit-code") == 0 ]] || exit 2
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/r1-worker-stop.log" 2>&1
tar -xzf "$TASK_ROOT/overlay-r2.tar.gz" -C "$TASK_ROOT/source"
bash "$TASK_ROOT/screen-r2.sh"

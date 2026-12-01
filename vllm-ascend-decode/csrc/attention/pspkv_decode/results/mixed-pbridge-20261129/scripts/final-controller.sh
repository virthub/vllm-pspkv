#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
finish() {
  result=$?
  trap - EXIT
  echo "$result" > "$TASK_ROOT/results/final-exit-code"
  if [[ -f $TASK_ROOT/results/worker-container.txt ]]; then
    read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
    docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/final-worker-stop.log" 2>&1 || true
  fi
  exit "$result"
}
trap finish EXIT
bash "$TASK_ROOT/validate-r3.sh"
bash "$TASK_ROOT/model-final.sh"
bash "$TASK_ROOT/quality-final.sh"
bash "$TASK_ROOT/profile-final.sh"

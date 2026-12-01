#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-quad-20261129
finish() { echo "$?" > "$TASK_ROOT/results/final-controller-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/validation-r2-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/validation-r2-exit-code") == 0 ]] || exit 2
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
docker cp "$TASK_ROOT/select.py" "$WORKER:/tmp/select.py"
docker exec "$WORKER" /workspace/pspkv-native-build/.venv/bin/python /tmp/select.py
sha256sum "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" > "$TASK_ROOT/results/selected-libraries.sha256"
bash "$TASK_ROOT/quality-final.sh" > "$TASK_ROOT/results/quality-controller.log" 2>&1 &
QUALITY_PID=$!
if bash "$TASK_ROOT/model-final.sh" > "$TASK_ROOT/results/model-controller.log" 2>&1; then
  wait "$QUALITY_PID"
else
  result=$?
  wait "$QUALITY_PID" || true
  exit "$result"
fi

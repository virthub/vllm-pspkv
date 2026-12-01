#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-fix-20261128
while [[ ! -f $TASK_ROOT/results/validation-r3-exit-code ]]; do sleep 5; done
[[ $(cat "$TASK_ROOT/results/validation-r3-exit-code") == 0 ]] || exit 2
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /results/select.py
'
sha256sum "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" > "$TASK_ROOT/results/selected-libraries.sha256"
nohup bash "$TASK_ROOT/quality-final.sh" > "$TASK_ROOT/results/quality-controller.log" 2>&1 < /dev/null &
echo $! > "$TASK_ROOT/results/quality-controller.pid"
exec bash "$TASK_ROOT/model-final.sh"

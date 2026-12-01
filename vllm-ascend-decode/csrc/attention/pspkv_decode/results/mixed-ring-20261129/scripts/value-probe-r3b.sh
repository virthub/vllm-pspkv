#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-ring-20261129
finish() { echo "$?" > "$TASK_ROOT/results/value-probe-r3b-exit-code"; }
trap finish EXIT
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
cp "$TASK_ROOT/assets/libpspkv-value-probe.so" "$TASK_ROOT/assets/libpspkv-value-probe-r3-first.so"
timeout 600 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/csrc/attention/pspkv_decode/build.py \
    /assets/libpspkv-value-probe.so --source mixed_cube_value_probe.asc
' > "$TASK_ROOT/results/value-probe-r3b-build.log" 2>&1
# Never overlap a functional probe with measured attention execution.
while [[ ! -f $TASK_ROOT/results/screen-r2-exit-code ]]; do sleep 3; done
timeout 180 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_value_load.py \
    --library /assets/libpspkv-value-probe.so --output /results/value-load-probe-r3b.json
' > "$TASK_ROOT/results/value-load-probe-r3b.log" 2>&1

#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
finish() { echo "$?" > "$TASK_ROOT/results/prefix-r2b-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/validation-r2b-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/validation-r2b-exit-code") == 0 ]] || exit 2
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 600 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_quad_prefix.py \
    --library /assets/libpspkv-mixed-cube.so \
    --optimizations group4_pbridge,group4_restore,group4_bridge_restore,group4_resident,group4_softmax,group4_softmax_bridge,group4_softmax_resident \
    --output /results/prefix-r2b.json
' > "$TASK_ROOT/results/prefix-r2b.log" 2>&1

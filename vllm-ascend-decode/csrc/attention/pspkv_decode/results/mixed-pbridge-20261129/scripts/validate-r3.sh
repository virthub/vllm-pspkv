#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
finish() { echo "$?" > "$TASK_ROOT/results/validation-r3-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/screen-r3-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/screen-r3-exit-code") == 0 ]] || exit 2
for name in group4_guard group4_command group4_fused; do
  [[ $(cat "$TASK_ROOT/results/exact-r3-$name-exit-code") == 0 ]] || exit 2
done
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
docker exec "$WORKER" /workspace/pspkv-native-build/.venv/bin/python /results/select.py
sha256sum "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" > "$TASK_ROOT/results/selected-libraries.sha256"
NAMES=group4_pbridge,group4_restore,group4_bridge_restore,group4_resident,group4_softmax,group4_softmax_bridge,group4_softmax_resident,group4_guard,group4_command,group4_fused
timeout 900 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group4_prefetch --bitwise --optimizations "$1" \
    --output /results/group-r3-exact-full.json
' bash "$NAMES" > "$TASK_ROOT/results/group-r3-exact-full.log" 2>&1
timeout 900 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group_pipeline.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations "$1" --output /results/group-r3-replay.json
' bash "$NAMES" > "$TASK_ROOT/results/group-r3-replay.log" 2>&1
timeout 900 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_quad_prefix.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations "$1" --output /results/prefix-r3.json
' bash "$NAMES" > "$TASK_ROOT/results/prefix-r3.log" 2>&1
timeout 900 bash benchmarks/run_pspkv_mixed_cube.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-r3-full.json > "$TASK_ROOT/results/verify-r3-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-r3.json
'
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

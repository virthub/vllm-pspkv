#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-ring-20261129
finish() { echo "$?" > "$TASK_ROOT/results/validation-final-exit-code"; }
trap finish EXIT
[[ $(cat "$TASK_ROOT/results/screen-r3-exit-code") == 0 ]] || exit 2
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
NAMES=group4_banks,group4_banks_events,group4_ring,group4_ring_events,group4_value,group4_banks_value,group4_banks_events_value,group4_ring_value,group4_ring_events_value,group4_banks_pipe,group4_banks_pipe_value,group4_ring_pipe_value,group4_exchange,group4_exchange_value,group4_exchange_banks_value,group4_exchange_banks_events_value,group4_exchange_ring_value,group4_exchange_banks_pipe_value,group4_exchange_ring_pipe_value
sha256sum "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" > "$TASK_ROOT/results/selected-libraries.sha256"
timeout 180 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_value_load.py \
    --library /assets/libpspkv-value-probe.so --output /results/value-load-final.json
' > "$TASK_ROOT/results/value-load-final.log" 2>&1
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group4_command --bitwise --optimizations "$1" \
    --output /results/group-final-exact-full.json
' bash "$NAMES" > "$TASK_ROOT/results/group-final-exact-full.log" 2>&1
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group_pipeline.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations "$1" --output /results/group-final-replay.json
' bash "$NAMES" > "$TASK_ROOT/results/group-final-replay.log" 2>&1
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_quad_prefix.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations "$1" --output /results/prefix-final.json
' bash "$NAMES" > "$TASK_ROOT/results/prefix-final.log" 2>&1
timeout 1800 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-final-full.json > "$TASK_ROOT/results/verify-final-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-validation.json
'
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
WORKER=
cleanup() {
  result=$?
  echo "$result" > "$TASK_ROOT/results/validation-r2b-exit-code"
  if (( result != 0 )) && [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/validation-worker-stop.log" 2>&1 || true; fi
}
trap cleanup EXIT
while [[ ! -f $TASK_ROOT/results/screen-r2b-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/screen-r2b-exit-code") == 0 ]] || exit 2
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
NAMES=group4_pbridge,group4_restore,group4_bridge_restore,group4_resident,group4_softmax,group4_softmax_bridge,group4_softmax_resident
timeout 600 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group4_prefetch --bitwise --optimizations "$1" \
    --output /results/group-r2b-exact-full.json
' bash "$NAMES" > "$TASK_ROOT/results/group-r2b-exact-full.log" 2>&1
timeout 600 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group_pipeline.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations "$1" --output /results/group-r2b-replay.json
' bash "$NAMES" > "$TASK_ROOT/results/group-r2b-replay.log" 2>&1
timeout 600 bash benchmarks/run_pspkv_mixed_cube.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-r2b-full.json > "$TASK_ROOT/results/verify-r2b-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-r2b.json
'

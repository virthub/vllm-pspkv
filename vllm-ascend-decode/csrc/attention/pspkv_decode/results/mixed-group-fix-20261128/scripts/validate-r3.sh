#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-fix-20261128
WORKER=
cleanup() {
  result=$?
  echo "$result" > "$TASK_ROOT/results/validation-r3-exit-code"
  echo "$result" > "$TASK_ROOT/results/accepted-exit-code"
  if (( result != 0 )) && [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/validation-worker-stop.log" 2>&1 || true; fi
}
trap cleanup EXIT
while [[ ! -f $TASK_ROOT/results/screen-r3-exit-code ]]; do sleep 5; done
[[ $(cat "$TASK_ROOT/results/screen-r3-exit-code") == 0 ]] || exit 2
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 300 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group2 --bitwise \
    --optimizations group2_compact,group2_direct_compact,group2_exchange,group2_direct_exchange --output /results/group-r3-exact-full.json
' > "$TASK_ROOT/results/group-r3-exact-full.log" 2>&1
timeout 300 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group_pipeline.py \
    --library /assets/libpspkv-mixed-cube.so \
    --optimizations group2_compact,group2_direct_compact,group2_exchange,group2_direct_exchange \
    --output /results/group-r3-replay.json
' > "$TASK_ROOT/results/group-r3-replay.log" 2>&1
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-r3-full.json > "$TASK_ROOT/results/verify-r3-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-r3.json
'

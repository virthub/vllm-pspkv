#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-pipe-20261128
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
finish() {
  result=$?
  trap - EXIT
  echo "$result" > "$TASK_ROOT/results/screen-r1-exit-code"
  if [[ $result != 0 ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/screen-r1-worker-stop.log" 2>&1 || true; fi
  exit "$result"
}
trap finish EXIT
while kill -0 2240266 2>/dev/null; do sleep 5; done
test -s "$TASK_ROOT/assets/libpspkv-mixed-cube.so"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r1.sha256"
timeout 240 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --quick --baseline group2 --bitwise \
    --optimizations group2_events,group2_pack,group2_pipe --output /results/group-r1-quick.json
' > "$TASK_ROOT/results/group-r1-quick.log" 2>&1
for splits in 5 8; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations group2,group2_events,group2_pack,group2_pipe \
    --shapes 1x512,1x32768,8x32768 --rounds 5 --iterations 10 \
    --output "/results/screen-r1-s${splits}.json" > "$TASK_ROOT/results/screen-r1-s${splits}.log" 2>&1
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-r1.json
'

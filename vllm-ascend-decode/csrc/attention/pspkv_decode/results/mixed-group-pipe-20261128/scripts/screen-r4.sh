#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-pipe-20261128
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
trap 'echo $? > "$TASK_ROOT/results/screen-r4-exit-code"' EXIT
while kill -0 2551302 2>/dev/null; do sleep 5; done
test -s "$TASK_ROOT/assets/libpspkv-group-pipe-r4.so"
cp "$TASK_ROOT/assets/libpspkv-group-pipe-r4.so" "$TASK_ROOT/assets/libpspkv-mixed-cube.so"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r4.sha256"
timeout 240 bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" verify --optimized --int8-pair --output /results/verify-r4-full.json > "$TASK_ROOT/results/verify-r4-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --quick --baseline group2 --bitwise \
    --optimizations group2_batch,group2_batch_events --output /results/group-r4-quick.json
' > "$TASK_ROOT/results/group-r4-quick.log" 2>&1
timeout 240 bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" verify --optimized --int8-pair --output /results/verify-r4-full.json > "$TASK_ROOT/results/verify-r4-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group_pipeline.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations group2_batch,group2_batch_events --output /results/group-r4-replay.json
' > "$TASK_ROOT/results/group-r4-replay.log" 2>&1
for splits in 5 8; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations group2,group2_batch,group2_batch_events \
    --shapes 1x512,1x32768,1x131072,8x512,8x32768,8x131072 --rounds 5 --iterations 10 \
    --output "/results/screen-r4-s${splits}.json" > "$TASK_ROOT/results/screen-r4-s${splits}.log" 2>&1
done
timeout 300 bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" verify --optimized --int8-pair --output /results/verify-r4-full.json > "$TASK_ROOT/results/verify-r4-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group2 --bitwise \
    --optimizations group2_batch,group2_batch_events --output /results/group-r4-full.json
' > "$TASK_ROOT/results/group-r4-full.log" 2>&1
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" verify --optimized --int8-pair --output /results/verify-r4-full.json > "$TASK_ROOT/results/verify-r4-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-r4.json
'

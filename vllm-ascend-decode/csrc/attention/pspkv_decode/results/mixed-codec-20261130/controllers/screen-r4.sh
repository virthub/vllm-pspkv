#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-codec-20261130
finish() { echo "$?" > "$TASK_ROOT/results/screen-r4-exit-code"; }
trap finish EXIT
[[ $(cat "$TASK_ROOT/results/screen-r3-exit-code") == 0 ]]
tar -xzf "$TASK_ROOT/overlay-r4.tar.gz" -C "$TASK_ROOT/source"
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 1500 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" build \
  > "$TASK_ROOT/results/build-r4.log" 2>&1
cp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-codec-r4.so"
EXACT=group4_unity,group4_fixed2_unity,group4_vscale_batch_unity,group4_fixed2_vscale_batch_unity
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group4_exchange_banks_events_value --bitwise \
    --optimizations "$1" --output /results/exact-r4-full.json
' bash "$EXACT" > "$TASK_ROOT/results/exact-r4-full.log" 2>&1
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations "group4_exchange_banks_events_value,group4_fixed2,group4_vscale_batch,group4_fixed2_vscale_batch,$EXACT,group4_chunk_softmax,group4_chunk" \
    --shapes "${batch}x32768" --rounds 9 --iterations 20 --output "/results/screen-r4-b$batch.json" \
    > "$TASK_ROOT/results/screen-r4-b$batch.log" 2>&1
done
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group_pipeline.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations "$1" --output /results/replay-r4-exact.json
' bash "$EXACT" > "$TASK_ROOT/results/replay-r4-exact.log" 2>&1
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_quad_prefix.py \
    --library /assets/libpspkv-mixed-cube.so --optimizations "$1" --output /results/prefix-r4-exact.json
' bash "$EXACT" > "$TASK_ROOT/results/prefix-r4-exact.log" 2>&1
timeout 1800 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-r4-full.json > "$TASK_ROOT/results/verify-r4-full.log" 2>&1
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r4.sha256"

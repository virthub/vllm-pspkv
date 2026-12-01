#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-codec-20261130
finish() { echo "$?" > "$TASK_ROOT/results/screen-r2b-exit-code"; }
trap finish EXIT
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 1500 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" build \
  > "$TASK_ROOT/results/build-r2b.log" 2>&1
cp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-codec-r2b.so"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r2b.sha256"
NAMES=group4_chunk_softmax,group4_chunk,group4_chunk_cert,group4_chunk_binary,group4_chunk_plain
timeout 480 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --quick --baseline group4_exchange_banks_events_value \
    --optimizations "$1" --output /results/exact-r2b-chunk.json
' bash "$NAMES" > "$TASK_ROOT/results/exact-r2b-chunk.log" 2>&1
timeout 480 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_quad_prefix.py \
    --library /assets/libpspkv-mixed-cube.so --tolerant --optimizations "$1" --output /results/prefix-r2b-chunk.json
' bash "$NAMES" > "$TASK_ROOT/results/prefix-r2b-chunk.log" 2>&1
OPTS=group4_exchange_banks_events_value,group4_chunk_softmax,group4_chunk,group4_chunk_cert,group4_chunk_binary,group4_chunk_plain,group4_cert_qp,group4_binary_qp
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations "$OPTS" --shapes "${batch}x32768" --rounds 9 --iterations 20 \
    --output "/results/screen-r2b-b${batch}.json" > "$TASK_ROOT/results/screen-r2b-b${batch}.log" 2>&1
done

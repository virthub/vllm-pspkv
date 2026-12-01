#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-codec-20261130
finish() { echo "$?" > "$TASK_ROOT/results/validation-r2b-exit-code"; }
trap finish EXIT
[[ $(cat "$TASK_ROOT/results/screen-r2b-exit-code") == 0 ]] || exit 2
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
NAMES=group4_cert_q,group4_cert_p,group4_cert_qp,group4_binary_q,group4_binary_p,group4_binary_qp,group4_binary_qp_plain,group4_chunk_softmax,group4_chunk,group4_chunk_cert,group4_chunk_binary,group4_chunk_plain
for task in group group_pipeline; do
  timeout 1200 docker exec "$WORKER" bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /workspace/pspkv-native-build/.venv/bin/python -u "/plugin/benchmarks/verify_pspkv_$1.py" \
      --library /assets/libpspkv-mixed-cube.so --optimizations "$2" --output "/results/$1-r2b-full.json"
  ' bash "$task" "$NAMES" > "$TASK_ROOT/results/$task-r2b-full.log" 2>&1
done
timeout 900 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group4_exchange_banks_events_value --bitwise \
    --optimizations group4_cert_q,group4_cert_p,group4_cert_qp --output /results/cert-r2b-bitwise.json
' > "$TASK_ROOT/results/cert-r2b-bitwise.log" 2>&1
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_quad_prefix.py \
    --library /assets/libpspkv-mixed-cube.so --tolerant --optimizations "$1" --output /results/prefix-r2b-full.json
' bash "$NAMES" > "$TASK_ROOT/results/prefix-r2b-full.log" 2>&1
timeout 1800 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-r2b-full.json > "$TASK_ROOT/results/verify-r2b-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-r2b.json
'

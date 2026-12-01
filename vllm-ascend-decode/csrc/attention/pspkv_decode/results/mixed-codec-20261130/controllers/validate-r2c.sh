#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-codec-20261130
finish() { echo "$?" > "$TASK_ROOT/results/validation-r2c-exit-code"; }
trap finish EXIT
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
CERT=group4_cert_q,group4_cert_p,group4_cert_qp
ALTERNATE=group4_binary_q,group4_binary_p,group4_binary_qp,group4_binary_qp_plain,group4_chunk_softmax,group4_chunk,group4_chunk_cert,group4_chunk_binary,group4_chunk_plain
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group4_exchange_banks_events_value --bitwise \
    --optimizations "$1" --output /results/cert-r2c-bitwise.json
' bash "$CERT" > "$TASK_ROOT/results/cert-r2c-bitwise.log" 2>&1
for kind in cert alternate; do
  names=$CERT; extra=()
  if [[ $kind == alternate ]]; then names=$ALTERNATE; extra=(--tolerant); fi
  timeout 1200 docker exec "$WORKER" bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    kind=$1; names=$2; shift 2
    exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group_pipeline.py \
      --library /assets/libpspkv-mixed-cube.so --optimizations "$names" --output "/results/replay-r2c-$kind.json" "$@"
  ' bash "$kind" "$names" "${extra[@]}" > "$TASK_ROOT/results/replay-r2c-$kind.log" 2>&1
done
timeout 1200 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_quad_prefix.py \
    --library /assets/libpspkv-mixed-cube.so --tolerant --optimizations "$1" --output /results/prefix-r2c-full.json
' bash "$CERT,$ALTERNATE" > "$TASK_ROOT/results/prefix-r2c-full.log" 2>&1
timeout 1800 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-r2c-full.json > "$TASK_ROOT/results/verify-r2c-full.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-r2c.json
'

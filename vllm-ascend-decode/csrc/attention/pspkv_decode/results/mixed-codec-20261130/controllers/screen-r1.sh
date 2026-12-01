#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-codec-20261130
finish() { echo "$?" > "$TASK_ROOT/results/screen-r1-exit-code"; }
trap finish EXIT
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
(
  timeout 1500 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" build \
    > "$TASK_ROOT/results/build-r1.log" 2>&1
  echo "$?" > "$TASK_ROOT/results/build-r1-exit-code"
) &
BUILD_PID=$!
timeout 600 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/csrc/attention/pspkv_decode/build.py \
    /assets/libpspkv-pair-probe.so --source mixed_cube_pair_probe.asc
' > "$TASK_ROOT/results/pair-probe-build-r1.log" 2>&1
probe_result=0
timeout 300 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_pair_codec.py \
    --library /assets/libpspkv-pair-probe.so --output /results/pair-codec-r1.json
' > "$TASK_ROOT/results/pair-codec-r1.log" 2>&1 || probe_result=$?
echo "$probe_result" > "$TASK_ROOT/results/pair-codec-r1-exit-code"
wait "$BUILD_PID"
[[ $probe_result == 0 ]] || exit "$probe_result"
cp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-codec-r1.so"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r1.sha256"
for name in group4_cert_q group4_cert_p group4_cert_qp group4_binary_q group4_binary_p group4_binary_qp group4_binary_qp_plain; do
  extra=()
  if [[ $name == group4_cert_* ]]; then extra=(--bitwise); fi
  timeout 240 docker exec "$WORKER" bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    name=$1; shift
    exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
      --library /assets/libpspkv-mixed-cube.so --quick --baseline group4_exchange_banks_events_value \
      --optimizations "$name" --output "/results/exact-r1-$name.json" "$@"
  ' bash "$name" "${extra[@]}" > "$TASK_ROOT/results/exact-r1-$name.log" 2>&1
done
OPTS=group4_exchange_banks_events_value,group4_cert_q,group4_cert_p,group4_cert_qp,group4_binary_q,group4_binary_p,group4_binary_qp,group4_binary_qp_plain
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations "$OPTS" --shapes "${batch}x32768" --rounds 9 --iterations 20 \
    --output "/results/screen-r1-b${batch}.json" > "$TASK_ROOT/results/screen-r1-b${batch}.log" 2>&1
done

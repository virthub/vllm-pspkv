#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-ring-20261129
finish() { echo "$?" > "$TASK_ROOT/results/screen-r2-exit-code"; }
trap finish EXIT
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 1200 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" build > "$TASK_ROOT/results/build-r2.log" 2>&1
cp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-ring-r2.so"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r2.sha256"
PASSED=()
for name in group4_banks group4_banks_events group4_ring group4_ring_events group4_value group4_banks_value group4_banks_events_value group4_ring_value group4_ring_events_value group4_banks_pipe group4_banks_pipe_value group4_ring_pipe_value; do
  if timeout 180 docker exec "$WORKER" bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
      --library /assets/libpspkv-mixed-cube.so --quick --baseline group4_command --bitwise \
      --optimizations "$1" --output "/results/exact-r2-$1.json"
  ' bash "$name" > "$TASK_ROOT/results/exact-r2-$name.log" 2>&1; then
    PASSED+=("$name")
    echo 0 > "$TASK_ROOT/results/exact-r2-$name-exit-code"
  else
    result=$?
    echo "$result" > "$TASK_ROOT/results/exact-r2-$name-exit-code"
    if [[ $result == 124 || $result == 137 ]]; then exit "$result"; fi
  fi
done
(( ${#PASSED[@]} > 0 )) || exit 2
OPTS=group4_command
for name in "${PASSED[@]}"; do OPTS+=,"$name"; done
printf '%s\n' "$OPTS" > "$TASK_ROOT/results/passed-r2-presets.txt"
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations "$OPTS" --shapes "${batch}x32768" --rounds 7 --iterations 10 \
    --output "/results/screen-r2-b${batch}.json" > "$TASK_ROOT/results/screen-r2-b${batch}.log" 2>&1
done

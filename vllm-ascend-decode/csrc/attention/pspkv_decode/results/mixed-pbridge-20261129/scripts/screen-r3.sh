#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
WORKER=
finish() {
  result=$?
  echo "$result" > "$TASK_ROOT/results/screen-r3-exit-code"
  if (( result != 0 )) && [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/screen-r3-worker-stop.log" 2>&1 || true; fi
}
trap finish EXIT
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 1200 bash benchmarks/run_pspkv_mixed_cube.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" build > "$TASK_ROOT/results/build-r3.log" 2>&1
cp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-pbridge-r3.so"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r3.sha256"
PASSED=()
for name in group4_guard group4_command group4_fused; do
  if timeout 300 docker exec "$WORKER" bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
      --library /assets/libpspkv-mixed-cube.so --quick --baseline group4_prefetch --bitwise \
      --optimizations "$1" --output "/results/exact-r3-$1.json"
  ' bash "$name" > "$TASK_ROOT/results/exact-r3-$name.log" 2>&1; then
    PASSED+=("$name")
    echo 0 > "$TASK_ROOT/results/exact-r3-$name-exit-code"
  else
    result=$?
    echo "$result" > "$TASK_ROOT/results/exact-r3-$name-exit-code"
  fi
done
(( ${#PASSED[@]} > 0 )) || exit 2
OPTS=group4_prefetch,group4_restore,group4_softmax
for name in "${PASSED[@]}"; do OPTS+=,"$name"; done
printf '%s\n' "$OPTS" > "$TASK_ROOT/results/passed-r3-presets.txt"
# Fixed model-matched splits; this is not a split scan.
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations "$OPTS" --shapes "${batch}x32768" --rounds 7 --iterations 10 \
    --output "/results/screen-r3-b${batch}.json" > "$TASK_ROOT/results/screen-r3-b${batch}.log" 2>&1
done

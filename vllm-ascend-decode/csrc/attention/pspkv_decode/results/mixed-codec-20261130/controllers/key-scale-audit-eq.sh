#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-codec-20261130
TASK_ROOT=$PARENT/key-audit-eq
mkdir -p "$TASK_ROOT/assets" "$TASK_ROOT/results"
WORKER=
finish() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$TASK_ROOT/results/exit-code"
  exit "$result"
}
trap finish EXIT
cp "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/libpspkv-mixed-cube.so"
cp "$PARENT/key-scale-audit-eq.py" "$TASK_ROOT/results/key-scale-audit.py"
cd "$PARENT/source"
bash benchmarks/run_pspkv_mixed_cube.sh --card 6 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 420 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /results/key-scale-audit.py \
    --library /assets/libpspkv-mixed-cube.so --variant scale_audit --engine cube_int8_pair_pv \
    --kv-policy adaptive --cube-optimization group4_exchange_banks_events_value \
    --prefill-writer direct --prefill-engine native --graph --input 32768 --batch 1 \
    --output-tokens 2 --rounds 1 --splits 5 --kv-bytes 8589934592 \
    --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output /results/key-scale-audit-model.json
' > "$TASK_ROOT/results/model.log" 2>&1

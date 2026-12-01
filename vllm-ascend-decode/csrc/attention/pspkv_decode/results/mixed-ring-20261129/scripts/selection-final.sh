#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-ring-20261129
finish() { echo "$?" > "$TASK_ROOT/results/selection-final-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/validation-final-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/validation-final-exit-code") == 0 ]] || exit 2
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
for order in forward reverse; do
  OPTS=group4_command,group4_value,group4_banks_events_value,group4_exchange_banks_events_value,group4_exchange_banks_pipe_value,group4_exchange_ring_pipe_value
  if [[ $order == reverse ]]; then OPTS=group4_exchange_ring_pipe_value,group4_exchange_banks_pipe_value,group4_exchange_banks_events_value,group4_banks_events_value,group4_value,group4_command; fi
  for batch in 1 8; do
    splits=5
    if [[ $batch == 8 ]]; then splits=8; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
      --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
      --int8-pair --int8-pv --optimizations "$OPTS" --shapes "${batch}x32768" --rounds 11 --iterations 30 \
      --output "/results/audit-$order-b$batch.json" > "$TASK_ROOT/results/audit-$order-b$batch.log" 2>&1
  done
done
docker exec "$WORKER" /workspace/pspkv-native-build/.venv/bin/python /results/select-final.py
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-codec-20261130
finish() { echo "$?" > "$TASK_ROOT/results/profile-final-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/screen-r4-exit-code || ! -f $TASK_ROOT/results/selected-r4-preset.txt ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/screen-r4-exit-code") == 0 ]]
read -r SELECTED < "$TASK_ROOT/results/selected-r4-preset.txt"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
cd "$TASK_ROOT/source"
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  timeout 900 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations "group4_exchange_banks_events_value,$SELECTED,group4_chunk" --shapes "${batch}x32768" \
    --rounds 5 --iterations 10 --profile-dir "/results/profiles-final-b$batch" \
    --profile-modes "selected_int8_pair_qk_pv_group4_exchange_banks_events_value,selected_int8_pair_qk_pv_$SELECTED,selected_int8_pair_qk_pv_group4_chunk,same_cube_fp16_$SELECTED,stock_fia_fp16" \
    --output "/results/kernel-profile-final-b$batch.json" > "$TASK_ROOT/results/profile-final-b$batch.log" 2>&1
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-final.json
'
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-final.sha256"

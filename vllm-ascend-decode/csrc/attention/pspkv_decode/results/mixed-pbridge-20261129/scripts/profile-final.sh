#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
finish() { echo "$?" > "$TASK_ROOT/results/profile-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/quality-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/quality-exit-code") == 0 ]] || exit 2
cd "$TASK_ROOT/source"
read -r SELECTED < "$TASK_ROOT/results/selected-preset.txt"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations "group4_prefetch,$SELECTED" --shapes "${batch}x32768" --rounds 5 --iterations 10 \
    --profile-dir "/results/profiles-b$batch" \
    --profile-modes "selected_int8_pair_qk_pv_group4_prefetch,selected_int8_pair_qk_pv_$SELECTED,same_cube_fp16_$SELECTED,stock_fia_fp16" \
    --output "/results/kernel-profile-b$batch.json" > "$TASK_ROOT/results/profile-b$batch.log" 2>&1
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-final.json
'
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-pipe-20261128
cd "$TASK_ROOT/source"
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/profile-worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$TASK_ROOT/results/profile-final-exit-code"
  exit "$result"
}
trap cleanup EXIT
while [[ ! -f $TASK_ROOT/results/model-final-exit-code ]]; do sleep 5; done
[[ $(cat "$TASK_ROOT/results/model-final-exit-code") == 0 ]] || exit 2
read -r SELECTED < "$TASK_ROOT/results/selected-preset.txt"
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations "group2,group2_batch,$SELECTED" --shapes "${batch}x32768" --rounds 5 --iterations 10 \
    --profile-dir "/results/profiles-selected-b$batch" \
    --profile-modes "selected_int8_pair_qk_pv_group2,selected_int8_pair_qk_pv_group2_batch,selected_int8_pair_qk_pv_$SELECTED,same_cube_fp16_group2,same_cube_fp16_$SELECTED,stock_fia_fp16" \
    --output "/results/kernel-selected-profile-b$batch.json" > "$TASK_ROOT/results/profile-selected-b$batch.log" 2>&1
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-profile.json
'

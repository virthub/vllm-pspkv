#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-fix-20261128
cd "$TASK_ROOT/source"
[[ $(cat "$TASK_ROOT/results/accepted-exit-code") == 0 ]] || exit 2
read -r SELECTED < "$TASK_ROOT/results/selected-preset.txt"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
cleanup() {
  result=$?
  trap - EXIT
  docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/model-worker-stop.log" 2>&1 || true
  echo "$result" > "$TASK_ROOT/results/model-final-exit-code"
  exit "$result"
}
trap cleanup EXIT
while [[ ! -f $TASK_ROOT/quality/results/exit-code ]]; do sleep 5; done
[[ $(cat "$TASK_ROOT/quality/results/exit-code") == 0 ]] || exit 2
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"
for shape in 1x512 1x32768 8x512 8x32768; do
  splits=8; rounds=3
  if [[ $shape == 1x32768 ]]; then splits=5; fi
  if [[ $shape == 8x512 ]]; then splits=1; rounds=5; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" \
    --phase model --skip-build --previous-library "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization group2 --optimization "$SELECTED" --prefill-writer direct \
    --model-splits "$splits" --shapes "$shape" --rounds "$rounds"
done
echo 0 > "$TASK_ROOT/results/model-main-exit-code"
for shape in 8x32768 1x32768; do
  batch=1; splits=5; bytes=8589934592
  if [[ $shape == 8x32768 ]]; then batch=8; splits=8; bytes=34359738368; fi
  for variant in optimized_int8 previous_int8; do
    optimization=$SELECTED; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == previous_int8 ]]; then optimization=group2; library=/assets/libpspkv-mixed-cube-previous.so; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine cube_int8_pair_pv --kv-policy adaptive \
      --cube-optimization "$optimization" --prefill-writer direct --prefill-engine native --graph \
      --input 32768 --batch "$batch" --output-tokens 32 --rounds 3 --splits "$splits" --kv-bytes "$bytes" \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/audit-$variant-$shape.json" \
      > "$TASK_ROOT/results/audit-$variant-$shape.log" 2>&1
  done
done
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations "group2,$SELECTED" --shapes "${batch}x32768" --rounds 5 --iterations 10 \
    --profile-dir "/results/profiles-b$batch" \
    --profile-modes "selected_int8_pair_qk_pv_group2,selected_int8_pair_qk_pv_$SELECTED,same_cube_fp16_group2,same_cube_fp16_$SELECTED,stock_fia_fp16" \
    --output "/results/kernel-profile-b$batch.json" > "$TASK_ROOT/results/profile-b$batch.log" 2>&1
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py
'
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-codec-20261130
TASK_ROOT=$PARENT/final2-model-6
while [[ ! -f $PARENT/results/screen-r4-exit-code || ! -f $PARENT/results/selected-r4-preset.txt || ! -f $PARENT/chunk-model-6/results/exit-code ]]; do sleep 3; done
[[ $(cat "$PARENT/results/screen-r4-exit-code") == 0 && $(cat "$PARENT/chunk-model-6/results/exit-code") == 0 ]]
read -r SELECTED < "$PARENT/results/selected-r4-preset.txt"
[[ ! -e $TASK_ROOT ]]
mkdir -p "$TASK_ROOT/assets" "$TASK_ROOT/results"
cp -a "$PARENT/source" "$TASK_ROOT/source"
cp "$PARENT/assets/libpspkv-codec-r4.so" "$TASK_ROOT/assets/libpspkv-mixed-cube.so"
cp "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/"
echo "$SELECTED" > "$TASK_ROOT/results/selected-preset.txt"
cp "$PARENT/source-r4c-sha256.json" "$TASK_ROOT/source-sha256.json"
WORKER=
finish() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$TASK_ROOT/results/exit-code"
  exit "$result"
}
trap finish EXIT
cd "$TASK_ROOT/source"
bash benchmarks/run_pspkv_mixed_cube.sh --card 6 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/bench_pspkv_mixed_cube_vllm.py \
    --cube-optimization "$1" --engine cube_int8_pair_pv --help
' bash "$SELECTED" > "$TASK_ROOT/results/cli-preflight.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-runtime-r4c.json
'
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/selected-libraries.sha256"
for shape in 1x32768 8x32768; do
  splits=5
  if [[ $shape == 8x32768 ]]; then splits=8; fi
  timeout 1800 bash benchmarks/run_pspkv_mixed_opt.sh --card 6 --run-dir "$TASK_ROOT" --container "$WORKER" \
    --phase model --skip-build --previous-library "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization group4_exchange_banks_events_value --optimization "$SELECTED" --prefill-writer direct \
    --model-splits "$splits" --shapes "$shape" --rounds 3 \
    --variants native,previous_int8,optimized_int8
done
for shape in 8x32768 1x32768; do
  batch=1; splits=5; bytes=8589934592
  if [[ $shape == 8x32768 ]]; then batch=8; splits=8; bytes=34359738368; fi
  for variant in optimized_int8 previous_int8 native; do
    engine=cube_int8_pair_pv; policy=adaptive; writer=direct; optimization=$SELECTED; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == previous_int8 ]]; then optimization=group4_exchange_banks_events_value; library=/assets/libpspkv-mixed-cube-previous.so; fi
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    timeout 600 bash benchmarks/run_pspkv_mixed_cube.sh --card 6 --run-dir "$TASK_ROOT" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" \
      --cube-optimization "$optimization" --prefill-writer "$writer" --prefill-engine native --graph \
      --input 32768 --batch "$batch" --output-tokens 32 --rounds 3 --splits "$splits" --kv-bytes "$bytes" \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/audit-$variant-$shape.json" \
      > "$TASK_ROOT/results/audit-$variant-$shape.log" 2>&1
  done
done
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

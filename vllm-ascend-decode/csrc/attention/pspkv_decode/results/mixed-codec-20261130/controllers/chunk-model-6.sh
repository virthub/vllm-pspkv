#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-codec-20261130
TASK_ROOT=$PARENT/chunk-model-6
mkdir -p "$TASK_ROOT/assets" "$TASK_ROOT/results"
cp -a "$PARENT/source" "$TASK_ROOT/source"
cp "$PARENT/assets/libpspkv-codec-r2b.so" "$TASK_ROOT/assets/libpspkv-mixed-cube.so"
cp "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/"
echo group4_chunk > "$TASK_ROOT/results/selected-preset.txt"
cp "$PARENT/source-r2c-sha256.json" "$TASK_ROOT/source-sha256.json"
WORKER=
finish() { echo "$?" > "$TASK_ROOT/results/exit-code"; }
trap finish EXIT
cd "$TASK_ROOT/source"
bash benchmarks/run_pspkv_mixed_cube.sh --card 6 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/selected-libraries.sha256"
for shape in 1x32768 8x32768; do
  splits=5
  if [[ $shape == 8x32768 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 6 --run-dir "$TASK_ROOT" --container "$WORKER" \
    --phase model --skip-build --previous-library "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization group4_exchange_banks_events_value --optimization group4_chunk --prefill-writer direct \
    --model-splits "$splits" --shapes "$shape" --rounds 3 \
    --variants native,previous_int8,optimized_fp16,optimized_int8
done
for shape in 8x32768 1x32768; do
  batch=1; splits=5; bytes=8589934592
  if [[ $shape == 8x32768 ]]; then batch=8; splits=8; bytes=34359738368; fi
  for variant in optimized_int8 previous_int8 native; do
    engine=cube_int8_pair_pv; policy=adaptive; writer=direct; optimization=group4_chunk; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == previous_int8 ]]; then optimization=group4_exchange_banks_events_value; library=/assets/libpspkv-mixed-cube-previous.so; fi
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 6 --run-dir "$TASK_ROOT" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" \
      --cube-optimization "$optimization" --prefill-writer "$writer" --prefill-engine native --graph \
      --input 32768 --batch "$batch" --output-tokens 32 --rounds 3 --splits "$splits" --kv-bytes "$bytes" \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/audit-$variant-$shape.json" \
      > "$TASK_ROOT/results/audit-$variant-$shape.log" 2>&1
  done
done
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

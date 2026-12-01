#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
finish() { echo "$?" > "$TASK_ROOT/results/model-final-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/validation-r3-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/validation-r3-exit-code") == 0 ]] || exit 2
cd "$TASK_ROOT/source"
read -r SELECTED < "$TASK_ROOT/results/selected-preset.txt"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"
for shape in 1x32768 8x32768; do
  splits=5
  if [[ $shape == 8x32768 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" \
    --phase model --skip-build --previous-library "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization group4_prefetch --optimization "$SELECTED" --prefill-writer direct \
    --model-splits "$splits" --shapes "$shape" --rounds 3 \
    --variants native,previous_int8,optimized_fp16,optimized_int8
done
echo 0 > "$TASK_ROOT/results/model-main-exit-code"
for shape in 8x32768 1x32768; do
  batch=1; splits=5; bytes=8589934592
  if [[ $shape == 8x32768 ]]; then batch=8; splits=8; bytes=34359738368; fi
  for variant in optimized_int8 previous_int8 native; do
    engine=cube_int8_pair_pv; policy=adaptive; writer=direct; optimization=$SELECTED; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == previous_int8 ]]; then optimization=group4_prefetch; library=/assets/libpspkv-mixed-cube-previous.so; fi
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" \
      --cube-optimization "$optimization" --prefill-writer "$writer" --prefill-engine native --graph \
      --input 32768 --batch "$batch" --output-tokens 32 --rounds 3 --splits "$splits" --kv-bytes "$bytes" \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/audit-$variant-$shape.json" \
      > "$TASK_ROOT/results/audit-$variant-$shape.log" 2>&1
  done
done
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

#!/usr/bin/env bash
set -euo pipefail
RUN=/root/zhang/pspkv-group-20261127
cd "$RUN/source"
[[ $(cat "$RUN/results/validation-exit-code") == 0 ]] || exit 2
read -r WORKER < "$RUN/results/worker-container.txt"
cleanup() {
  result=$?
  trap - EXIT
  docker stop --time 10 "$WORKER" > "$RUN/results/worker-stop.log" 2>&1 || true
  echo "$result" > "$RUN/results/model-exit-code"
  exit "$result"
}
trap cleanup EXIT
for shape in 1x512 1x32768 8x512 8x32768; do
  splits=8; rounds=3
  if [[ $shape == 1x32768 ]]; then splits=5; fi
  if [[ $shape == 8x512 ]]; then splits=1; rounds=5; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 3 --run-dir "$RUN" --container "$WORKER" \
    --phase model --skip-build --previous-library "$RUN/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization vscale_warm --optimization group2 --prefill-writer direct \
    --model-splits "$splits" --shapes "$shape" --rounds "$rounds"
done
echo 0 > "$RUN/results/performance-exit-code"
for shape in 1x32768 8x32768; do
  batch=1; splits=5; bytes=8589934592
  if [[ $shape == 8x32768 ]]; then batch=8; splits=8; bytes=34359738368; fi
  for kind in fp16 int8; do
    engine=cube_int8_pair_pv; policy=adaptive
    if [[ $kind == fp16 ]]; then engine=cube_fp16; policy=fp16; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" model \
      --variant "grouped_serial_$kind" --engine "$engine" --kv-policy "$policy" --cube-optimization group2_serial \
      --prefill-writer direct --prefill-engine native --graph --input 32768 --batch "$batch" --output-tokens 32 \
      --rounds 3 --splits "$splits" --kv-bytes "$bytes" --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
      --output "/results/model-grouped_serial_$kind-$shape.json" > "$RUN/results/model-grouped_serial_$kind-$shape.log" 2>&1
  done
done
for shape in 8x32768 1x32768; do
  batch=1; splits=5; bytes=8589934592
  if [[ $shape == 8x32768 ]]; then batch=8; splits=8; bytes=34359738368; fi
  for variant in optimized_int8 previous_int8; do
    optimization=group2; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == previous_int8 ]]; then optimization=vscale_warm; library=/assets/libpspkv-mixed-cube-previous.so; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine cube_int8_pair_pv --kv-policy adaptive \
      --cube-optimization "$optimization" --prefill-writer direct --prefill-engine native --graph \
      --input 32768 --batch "$batch" --output-tokens 32 --rounds 3 --splits "$splits" --kv-bytes "$bytes" \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/audit-$variant-$shape.json" \
      > "$RUN/results/audit-$variant-$shape.log" 2>&1
  done
done
for batch in 1 8; do
  splits=5
  if [[ $batch == 8 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations vscale_warm,group2_serial,group2 --shapes "${batch}x32768" --rounds 5 --iterations 10 \
    --profile-dir "/results/profiles-b$batch" \
    --profile-modes selected_int8_pair_qk_pv_vscale_warm,selected_int8_pair_qk_pv_group2_serial,selected_int8_pair_qk_pv_group2,same_cube_fp16_vscale_warm,same_cube_fp16_group2,stock_fia_fp16 \
    --output "/results/kernel-profile-b$batch.json" > "$RUN/results/profile-b$batch.log" 2>&1
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

#!/usr/bin/env bash
set -euo pipefail
RUN=/root/zhang/pspkv-mixed-rows-20261126
BASELINE=/root/zhang/pspkv-mixed-fix-20261126/assets/libpspkv-mixed-cube.so
cd "$RUN/source"
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$RUN/results/worker-stop-model.log" 2>&1 || true; fi
  echo "$result" > "$RUN/results/model-exit-code"
  exit "$result"
}
trap cleanup EXIT
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
for shape in 1x512 1x32768 8x512 8x32768; do
  optimization=codec
  if [[ $shape == 1x512 ]]; then optimization=rows; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 2 --run-dir "$RUN" --container "$WORKER" \
    --phase model --skip-build --previous-library "$BASELINE" --previous-optimization all \
    --optimization "$optimization" --shapes "$shape" --rounds 3
done
for task in arithmetic retrieval; do
  for variant in native previous_int8 optimized_int8; do
    engine=cube_int8_pair_pv; library=/assets/libpspkv-mixed-cube.so; policy=adaptive; optimization=codec
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; fi
    if [[ $variant == previous_int8 ]]; then library=/assets/libpspkv-mixed-cube-previous.so; optimization=all; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" \
      --cube-optimization "$optimization" --graph --prompt-kind "$task" --input 135 --batch 1 \
      --output-tokens 192 --rounds 2 --splits 8 --kv-bytes 4294967296 \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/quality-$task-$variant.json" \
      > "$RUN/results/quality-$task-$variant.log" 2>&1
done
done
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" kernel \
  --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
  --optimizations all,codec --shapes 1x32768 --rounds 3 --iterations 10 \
  --profile-dir /results/profiles --profile-modes selected_int8_pair_qk_pv_all,selected_int8_pair_qk_pv_codec,same_cube_fp16_codec,stock_fia_fp16 \
  --output /results/kernel-profile.json > "$RUN/results/profile.log" 2>&1
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

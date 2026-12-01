#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-mixed-rows-20261126
RUN=$PARENT/final-model
BASELINE=/root/zhang/pspkv-mixed-fix-20261126/assets/libpspkv-mixed-cube.so
while [[ ! -f $PARENT/results/model-exit-code ]]; do sleep 10; done
[[ $(cat "$PARENT/results/model-exit-code") == 0 ]] || exit 1
[[ ! -e $RUN ]] || { echo 'Final-model directory already exists'; exit 2; }
mkdir -p "$RUN/assets" "$RUN/results"
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$RUN/assets/"
cd "$PARENT/source"
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$RUN/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$RUN/results/exit-code"
  exit "$result"
}
trap cleanup EXIT
# Reuse this session's original controls; retain every exploratory result.
for shape in 1x512 1x32768 8x512 8x32768; do
  for variant in native previous_fp16 previous_int8; do
    cp "$PARENT/results/model-$variant-$shape.json" "$RUN/results/"
  done
done
cp "$PARENT/results/model-optimized_fp16-1x512.json" "$RUN/results/"
cp "$PARENT/results/model-optimized_int8-1x512.json" "$RUN/results/"
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
for shape in 1x32768 8x512 8x32768; do
  optimization=rows_pmax
  if [[ $shape == 8x512 ]]; then optimization=rows; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 2 --run-dir "$RUN" --container "$WORKER" \
    --phase model --skip-build --previous-library "$BASELINE" --previous-optimization all \
    --optimization "$optimization" --shapes "$shape" --rounds 3 \
    --variants optimized_fp16,optimized_int8
done
for task in arithmetic retrieval; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" model \
    --variant optimized_int8 --library /assets/libpspkv-mixed-cube.so --engine cube_int8_pair_pv \
    --kv-policy adaptive --cube-optimization rows_pmax --graph --prompt-kind "$task" \
    --input 135 --batch 1 --output-tokens 192 --rounds 2 --splits 8 --kv-bytes 4294967296 \
    --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/quality-$task-optimized_int8.json" \
    > "$RUN/results/quality-$task-optimized_int8.log" 2>&1
done
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" kernel \
  --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
  --optimizations all,rows_pmax,codec --shapes 1x32768 --rounds 3 --iterations 10 \
  --profile-dir /results/profiles \
  --profile-modes selected_int8_pair_qk_pv_all,selected_int8_pair_qk_pv_rows_pmax,selected_int8_pair_qk_pv_codec,same_cube_fp16_rows_pmax,stock_fia_fp16 \
  --output /results/kernel-profile.json > "$RUN/results/profile.log" 2>&1
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

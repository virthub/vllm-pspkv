#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-vscale-20261127
RUN=$PARENT/model
while [[ ! -f $PARENT/results/validation-exit-code ]]; do sleep 10; done
[[ $(cat "$PARENT/results/validation-exit-code") == 0 ]] || exit 3
[[ ! -e $RUN ]] || exit 2
mkdir -p "$RUN/assets" "$RUN/results"
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$RUN/assets/"
cp "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$RUN/assets/"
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
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
for shape in 1x512 1x32768 8x512 8x32768; do
  rounds=3; splits=8
  if [[ $shape == 1x32768 ]]; then splits=5; fi
  if [[ $shape == 8x512 ]]; then splits=1; rounds=5; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 3 --run-dir "$RUN" --container "$WORKER" \
    --phase model --skip-build --previous-library "$PARENT/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization deep --optimization vscale --prefill-writer direct --model-splits "$splits" \
    --shapes "$shape" --rounds "$rounds"
done
echo 0 > "$RUN/results/performance-exit-code"
for task in arithmetic retrieval; do
  for variant in native previous_int8 optimized_int8; do
    engine=cube_int8_pair_pv; library=/assets/libpspkv-mixed-cube.so; policy=adaptive; optimization=vscale; writer=direct
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    if [[ $variant == previous_int8 ]]; then library=/assets/libpspkv-mixed-cube-previous.so; optimization=deep; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" \
      --cube-optimization "$optimization" --prefill-writer "$writer" --prefill-engine native \
      --graph --prompt-kind "$task" --input 4096 --batch 1 --output-tokens 192 --rounds 2 \
      --splits 5 --kv-bytes 4294967296 --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
      --output "/results/quality-$task-$variant.json" > "$RUN/results/quality-$task-$variant.log" 2>&1
  done
done
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" kernel \
  --kv-heads 8 --group 2 --splits 5 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
  --optimizations deep,vscale --shapes 1x32768 --rounds 5 --iterations 10 \
  --profile-dir /results/profiles \
  --profile-modes selected_int8_pair_qk_pv_deep,selected_int8_pair_qk_pv_vscale,same_cube_fp16_deep,same_cube_fp16_vscale,stock_fia_fp16 \
  --output /results/kernel-profile.json > "$RUN/results/profile.log" 2>&1
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

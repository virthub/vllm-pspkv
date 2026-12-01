#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-vscale-warm-20261127
RUN=$PARENT/model
[[ $(cat "$PARENT/results/validation-exit-code") == 0 && ! -e $RUN ]] || exit 2
mkdir -p "$RUN/assets" "$RUN/results"
cp "$PARENT/assets/"*.so "$RUN/assets/"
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
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
for shape in 1x32768 8x32768; do
  splits=5
  if [[ $shape == 8x32768 ]]; then splits=8; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card 4 --run-dir "$RUN" --container "$WORKER" \
    --phase model --skip-build --previous-library "$PARENT/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization deep --optimization vscale_warm --prefill-writer direct --model-splits "$splits" \
    --variants previous_int8,optimized_int8,optimized_fp16,native --shapes "$shape" --rounds 3
done
# Reverse order, fresh output names; no selective replacement of primary rounds.
for shape in 8x32768 1x32768; do
  splits=5; bytes=8589934592; batch=1
  if [[ $shape == 8x32768 ]]; then splits=8; bytes=34359738368; batch=8; fi
  for variant in optimized_int8 previous_int8; do
    optimization=vscale_warm; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == previous_int8 ]]; then optimization=deep; library=/assets/libpspkv-mixed-cube-previous.so; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine cube_int8_pair_pv --kv-policy adaptive \
      --cube-optimization "$optimization" --prefill-writer direct --prefill-engine native --graph \
      --input 32768 --batch "$batch" --output-tokens 32 --rounds 3 --splits "$splits" --kv-bytes "$bytes" \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/audit-$variant-$shape.json" \
      > "$RUN/results/audit-$variant-$shape.log" 2>&1
  done
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

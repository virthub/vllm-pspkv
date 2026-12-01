#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-mixed-deep-20261127
RUN=$PARENT/audit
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
  if [[ $result == 0 ]]; then tar -czf "$PARENT/audit-results-review.tar.gz" -C "$RUN/results" .; fi
  exit "$result"
}
trap cleanup EXIT
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
for batch in 1 8; do
  bytes=8589934592
  if [[ $batch == 8 ]]; then bytes=34359738368; fi
  for variant in optimized_int8 previous_int8; do
    library=/assets/libpspkv-mixed-cube.so; optimization=deep
    if [[ $variant == previous_int8 ]]; then library=/assets/libpspkv-mixed-cube-previous.so; optimization=dual_resident; fi
    echo "Reverse audit $variant batch=$batch context=32768"
    bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine cube_int8_pair_pv --kv-policy adaptive \
      --cube-optimization "$optimization" --graph --input 32768 --batch "$batch" \
      --output-tokens 32 --rounds 3 --splits 8 --kv-bytes "$bytes" \
      --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/model-$variant-${batch}x32768.json" \
      > "$RUN/results/model-$variant-${batch}x32768.log" 2>&1
    grep '^SUMMARY' "$RUN/results/model-$variant-${batch}x32768.log"
  done
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

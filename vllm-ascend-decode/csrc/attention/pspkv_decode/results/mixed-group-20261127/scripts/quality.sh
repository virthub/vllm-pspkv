#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-group-20261127
RUN=$PARENT/quality
[[ $(cat "$PARENT/results/validation-exit-code") == 0 && ! -e $RUN ]] || exit 2
mkdir -p "$RUN/assets" "$RUN/results"
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$RUN/assets/"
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
for task in arithmetic retrieval; do
  for variant in native previous_int8 optimized_int8; do
    engine=cube_int8_pair_pv; policy=adaptive; optimization=group2; writer=direct; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    if [[ $variant == previous_int8 ]]; then optimization=vscale_warm; library=/assets/libpspkv-mixed-cube-previous.so; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" --cube-optimization "$optimization" \
      --prefill-writer "$writer" --prefill-engine native --graph --prompt-kind "$task" --input 4096 --batch 1 \
      --output-tokens 192 --rounds 2 --splits 5 --kv-bytes 4294967296 --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
      --output "/results/quality-$task-$variant.json" > "$RUN/results/quality-$task-$variant.log" 2>&1
  done
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

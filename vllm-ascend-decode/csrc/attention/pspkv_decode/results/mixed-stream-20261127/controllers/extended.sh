#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-mixed-stream-20261127
RUN=$PARENT/extended-model
while [[ ! -f $PARENT/serial-model/results/exit-code ]]; do sleep 15; done
[[ $(cat "$PARENT/serial-model/results/exit-code") == 0 ]] || exit 1
[[ ! -e $RUN ]] || exit 2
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
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
for input in 2048 4096 8192; do
  bash benchmarks/run_pspkv_mixed_opt.sh --card 2 --run-dir "$RUN" --container "$WORKER" \
    --phase model --skip-build --previous-library "$PARENT/assets/libpspkv-mixed-cube-previous.so" \
    --previous-optimization rows --optimization stream_resident --shapes "1x$input" \
    --variants native,optimized_fp16,optimized_int8 --rounds 3
done
for splits in 1 2 4 5 8 10 16; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations rows_pmax,stream_resident --shapes 1x32768,8x32768 --splits "$splits" \
    --rounds 5 --iterations 10 --output "/results/kernel-split$splits.json" \
    > "$RUN/results/kernel-split$splits.log" 2>&1
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

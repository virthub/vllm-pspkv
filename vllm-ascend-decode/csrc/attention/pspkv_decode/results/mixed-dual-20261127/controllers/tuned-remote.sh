#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-mixed-dual-20261127
RUN=$PARENT/tuned
while [[ ! -f $PARENT/model/results/exit-code ]]; do sleep 10; done
[[ $(cat "$PARENT/model/results/exit-code") == 0 ]] || exit 1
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
bash benchmarks/run_pspkv_mixed_opt.sh --card 2 --run-dir "$RUN" --container "$WORKER" \
  --phase model --skip-build --previous-library "$PARENT/assets/libpspkv-mixed-cube-previous.so" \
  --previous-optimization stream_resident --optimization dual_resident --shapes 1x32768 \
  --model-splits 5 --rounds 3
for splits in 5 8; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" kernel \
    --kv-heads 4 --group 7 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations stream_resident,dual,dual_resident --shapes 1x32768,8x32768 --splits "$splits" \
    --rounds 5 --iterations 10 --output "/results/kernel-gqa7-split$splits.json" \
    > "$RUN/results/kernel-gqa7-split$splits.log" 2>&1
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

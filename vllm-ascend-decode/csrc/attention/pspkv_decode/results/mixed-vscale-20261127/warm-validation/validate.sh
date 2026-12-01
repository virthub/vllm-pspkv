#!/usr/bin/env bash
set -euo pipefail
RUN=/root/zhang/pspkv-vscale-warm-20261127
cd "$RUN/source"
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$RUN/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$RUN/results/validation-exit-code"
  exit "$result"
}
trap cleanup EXIT
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" --container "$WORKER" build
timeout 180 bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" --container "$WORKER" verify \
  --quick --optimized --int8-pair --output /results/verify-quick.json
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_vscale.py --library /assets/libpspkv-mixed-cube.so --output /results/verify-vscale.json' \
  > "$RUN/results/verify-vscale.log" 2>&1
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" --container "$WORKER" verify \
  --optimized --int8-pair --output /results/verify-full.json
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_prefill_write.py --library /assets/libpspkv-mixed-cube.so --edges-only --output /results/verify-prefill-edges.json' \
  > "$RUN/results/verify-prefill-edges.log" 2>&1
for splits in 5 8; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations deep,vscale,vscale_warm --splits "$splits" \
    --shapes 1x512,1x32768,1x131072,8x512,8x32768,8x131072 \
    --rounds 5 --iterations 10 --output "/results/kernel-s${splits}.json" > "$RUN/results/kernel-s${splits}.log" 2>&1
done
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$RUN" --container "$WORKER" kernel \
  --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
  --optimizations deep_trace,vscale_trace,vscale_warm_trace --shapes 1x32768,8x32768 --splits 5 \
  --rounds 2 --iterations 1 --output /results/stage-vscale.json > "$RUN/results/stage.log" 2>&1
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

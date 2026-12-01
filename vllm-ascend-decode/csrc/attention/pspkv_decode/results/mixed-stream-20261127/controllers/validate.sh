#!/usr/bin/env bash
set -euo pipefail
RUN=/root/zhang/pspkv-mixed-stream-20261127
cd "$RUN/source"
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$RUN/results/worker-stop-validate.log" 2>&1 || true; fi
  echo "$result" > "$RUN/results/validation-exit-code"
  exit "$result"
}
trap cleanup EXIT
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" build
timeout 180 bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" verify \
  --quick --optimized --output /results/verify-quick.json
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" verify \
  --optimized --output /results/verify-stream.json
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" kernel \
  --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
  --optimizations rows,rows_pmax,stream,resident,stream_resident \
  --shapes 1x512,1x32768,1x131072,8x512,8x32768,8x131072 \
  --rounds 5 --iterations 10 --output /results/kernel-stream.json
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

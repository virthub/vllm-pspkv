#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-group-fix-20261128
TASK_ROOT=$PARENT/short-audit
while [[ ! -f $PARENT/results/model-final-exit-code ]]; do sleep 5; done
[[ $(cat "$PARENT/results/model-final-exit-code") == 0 && ! -e $TASK_ROOT ]] || exit 2
mkdir -p "$TASK_ROOT/assets" "$TASK_ROOT/results"
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/"
read -r SELECTED < "$PARENT/results/selected-preset.txt"
cd "$PARENT/source"
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$TASK_ROOT/results/exit-code"
  exit "$result"
}
trap cleanup EXIT
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
for variant in optimized_int8 previous_int8; do
  optimization=$SELECTED; library=/assets/libpspkv-mixed-cube.so
  if [[ $variant == previous_int8 ]]; then optimization=group2; library=/assets/libpspkv-mixed-cube-previous.so; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" model \
    --variant "$variant" --library "$library" --engine cube_int8_pair_pv --kv-policy adaptive \
    --cube-optimization "$optimization" --prefill-writer direct --prefill-engine native --graph \
    --input 512 --batch 1 --output-tokens 32 --rounds 5 --splits 8 --kv-bytes 4294967296 \
    --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/short-$variant.json" \
    > "$TASK_ROOT/results/short-$variant.log" 2>&1
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py
'

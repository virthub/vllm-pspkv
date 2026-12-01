#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-pipe-20261128
cd "$TASK_ROOT/source"
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
trap 'echo $? > "$TASK_ROOT/results/isolate-r1-exit-code"' EXIT
for preset in group2_events group2_pack; do
  if timeout 240 docker exec "$WORKER" bash -c '
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
      --library /assets/libpspkv-mixed-cube.so --quick --baseline group2 --bitwise \
      --optimizations "$1" --output "/results/isolated-r1-$1.json"
  ' bash "$preset" > "$TASK_ROOT/results/isolated-r1-$preset.log" 2>&1; then
    echo 0 > "$TASK_ROOT/results/isolated-r1-$preset-exit-code"
  else
    echo $? > "$TASK_ROOT/results/isolated-r1-$preset-exit-code"
  fi
done
if [[ $(cat "$TASK_ROOT/results/isolated-r1-group2_pack-exit-code") == 0 ]]; then
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits 5 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations group2,group2_pack \
    --shapes 1x512,1x32768,8x32768 --rounds 5 --iterations 10 \
    --output /results/isolated-r1-pack-s5.json > "$TASK_ROOT/results/isolated-r1-pack-s5.log" 2>&1
fi

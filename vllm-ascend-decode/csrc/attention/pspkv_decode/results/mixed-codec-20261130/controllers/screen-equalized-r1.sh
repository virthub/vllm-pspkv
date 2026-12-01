#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-codec-20261130
finish() { echo "$?" > "$TASK_ROOT/results/equalized-r1-exit-code"; }
trap finish EXIT
[[ $(cat "$TASK_ROOT/results/validation-r2c-exit-code") == 0 ]]
tar -xzf "$TASK_ROOT/overlay-equalized-r1.tar.gz" -C "$TASK_ROOT/source"
cd "$TASK_ROOT/source"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
timeout 1500 bash benchmarks/run_pspkv_mixed_cube.sh --card 7 --run-dir "$TASK_ROOT" --container "$WORKER" build \
  > "$TASK_ROOT/results/build-equalized-r1.log" 2>&1
cp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-equalized-r1.so"
mkdir -p "$TASK_ROOT/assets/real-model-kv"
for layer in 0 27; do
  cp -l "$TASK_ROOT/real-kv/assets/real-model-kv/layer-$layer.pt" "$TASK_ROOT/assets/real-model-kv/"
done
timeout 900 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/bench_pspkv_shared_query.py \
    --library /assets/libpspkv-mixed-cube.so --data-root /assets/real-model-kv \
    --rounds 9 --iterations 20 --kv-nmse 5e-5 --output /results/shared-query-r1.json
' > "$TASK_ROOT/results/shared-query-r1.log" 2>&1
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-equalized-r1.sha256"

#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-group-fix-20261128
WORKER=
finish() {
  result=$?
  echo "$result" > "$TASK_ROOT/results/screen-r1-exit-code"
  if (( result != 0 )) && [[ -n $WORKER ]]; then
    docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/screen-r1-worker-stop.log" 2>&1 || true
  fi
}
trap finish EXIT
cd "$TASK_ROOT/source"
timeout 1200 bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" build > "$TASK_ROOT/results/build-r1.log" 2>&1
cp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-group-fix-r1.so"
sha256sum "$TASK_ROOT/assets/"*.so > "$TASK_ROOT/results/libraries-r1.sha256"
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" worker > "$TASK_ROOT/results/worker-create.log" 2>&1
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
for attempt in $(seq 1 60); do
  if docker logs "$WORKER" 2>&1 | grep -q PSPKV_WORKER_READY; then break; fi
  sleep 1
done
docker logs "$WORKER" 2>&1 | grep -q PSPKV_WORKER_READY
timeout 240 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --quick --baseline group2 --bitwise \
    --optimizations group2_compact,group2_direct_compact --output /results/group-r1-exact-quick.json
' > "$TASK_ROOT/results/group-r1-exact-quick.log" 2>&1
timeout 240 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --quick --baseline group2 \
    --optimizations group2_recip,group2_compact_recip,group2_fast --output /results/group-r1-numeric-quick.json
' > "$TASK_ROOT/results/group-r1-numeric-quick.log" 2>&1
for splits in 5 8; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$TASK_ROOT" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
    --int8-pair --int8-pv --optimizations group2,group2_direct_batch,group2_recip,group2_compact,group2_compact_recip,group2_direct_compact,group2_fast \
    --shapes 1x32768,8x32768 --rounds 5 --iterations 10 \
    --output "/results/screen-r1-s${splits}.json" > "$TASK_ROOT/results/screen-r1-s${splits}.log" 2>&1
done

#!/usr/bin/env bash
set -euo pipefail
RUN=/root/zhang/pspkv-group-20261127
cd "$RUN/source"
trap 'echo $? > "$RUN/results/validation-exit-code"' EXIT
while kill -0 1999279 2>/dev/null; do sleep 5; done
[[ -s $RUN/assets/libpspkv-mixed-cube.so ]] || exit 2
read -r WORKER < "$RUN/results/worker-container.txt"
sha256sum "$RUN/assets/"*.so > "$RUN/results/library.sha256"
timeout 240 docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py --library /assets/libpspkv-mixed-cube.so --quick --output /results/group-quick.json' > "$RUN/results/group-quick.log" 2>&1
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" verify --quick --optimized --int8-pair --output /results/verify-quick.json
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py --library /assets/libpspkv-mixed-cube.so --output /results/group-full.json' > "$RUN/results/group-full.log" 2>&1
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" verify --optimized --int8-pair --output /results/verify-full.json
for splits in 5 8; do
  bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" --container "$WORKER" kernel \
    --kv-heads 8 --group 2 --splits "$splits" --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
    --optimizations vscale_warm,group2_serial,group2 --shapes 1x512,1x32768,1x131072,8x512,8x32768,8x131072 \
    --rounds 5 --iterations 10 --output "/results/kernel-s${splits}.json" > "$RUN/results/kernel-s${splits}.log" 2>&1
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'

#!/usr/bin/env bash
set -euo pipefail
CARD=${1:?physical idle card required}
TASK_ROOT=${2:?fresh result directory required}
PREVIOUS=${3:-/root/zhang/pspkv-group-20261127/assets/libpspkv-mixed-cube.so}
EXPECTED=d88f1e5baf89e4d50a0ef816a383441b6790897bc09ccf585eb44e2920b1a5b5
SOURCE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
[[ $CARD =~ ^[0-9]+$ && ! -e $TASK_ROOT && -f $PREVIOUS ]] || exit 2
read -r DIGEST _ < <(sha256sum "$PREVIOUS")
[[ $DIGEST == "$EXPECTED" ]] || { echo 'Archived group2 baseline changed'; exit 2; }
cd "$SOURCE"
RUNNER=(bash benchmarks/run_pspkv_mixed_cube.sh --card "$CARD" --run-dir "$TASK_ROOT")
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/worker-stop.log" 2>&1 || true; fi
  exit "$result"
}
trap cleanup EXIT
"${RUNNER[@]}" build
"${RUNNER[@]}" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
RUNNER+=(--container "$WORKER")
"${RUNNER[@]}" verify --optimized --int8-pair --output /results/verify-full.json
timeout 300 docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py \
    --library /assets/libpspkv-mixed-cube.so --baseline group2 --bitwise \
    --optimizations group2_direct_exchange --output /results/group-full.json
'
for shape in 1x512 1x32768 8x512 8x32768; do
  splits=8; rounds=3
  if [[ $shape == 1x32768 ]]; then splits=5; fi
  if [[ $shape == 8x512 ]]; then splits=1; rounds=5; fi
  bash benchmarks/run_pspkv_mixed_opt.sh --card "$CARD" --run-dir "$TASK_ROOT" --container "$WORKER" \
    --phase model --skip-build --previous-library "$PREVIOUS" --previous-optimization group2 \
    --optimization group2_direct_exchange --prefill-writer direct --model-splits "$splits" \
    --shapes "$shape" --rounds "$rounds"
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py
'

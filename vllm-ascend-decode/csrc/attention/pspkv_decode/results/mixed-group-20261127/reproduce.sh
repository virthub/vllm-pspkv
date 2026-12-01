#!/usr/bin/env bash
# Run in the isolated source checkout on an idle 910B3; never stop other jobs.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOURCE=$(cd "$HERE/../../../../.." && pwd)
CARD=${1:-3}
RUN=${2:-/root/zhang/pspkv-group-reproduce-$(date +%Y%m%d-%H%M%S)}
PREVIOUS=${3:-/root/zhang/pspkv-group-20261127/assets/libpspkv-mixed-cube-previous.so}
[[ $CARD =~ ^[0-9]+$ && ! -e $RUN && -f $PREVIOUS ]] || exit 2
EXPECTED=34efd281e8972a1a356dc6dd97075c2d72f8478602920506318df5d8f2f18692
[[ $(sha256sum "$PREVIOUS" | cut -d ' ' -f 1) == "$EXPECTED" ]] || { echo 'Previous library hash differs'; exit 2; }
IMAGE=quay.io/ascend/vllm-ascend@sha256:a926b560b81785a9f820f975748a39807f0b1753675ab40ec30cb4ae3dabb71e
RUNNER=(bash "$SOURCE/benchmarks/run_pspkv_mixed_cube.sh" --card "$CARD" --run-dir "$RUN" --image "$IMAGE")
mkdir -p "$RUN/assets" "$RUN/results"
cp "$PREVIOUS" "$RUN/assets/libpspkv-mixed-cube-previous.so"
"${RUNNER[@]}" build
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$RUN/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$RUN/results/exit-code"
  exit "$result"
}
trap cleanup EXIT
"${RUNNER[@]}" worker
read -r WORKER < "$RUN/results/worker-container.txt"
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_group.py --library /assets/libpspkv-mixed-cube.so --output /results/verify-group.json'
for shape in 1x512 1x32768 8x512 8x32768; do
  splits=8; rounds=3
  if [[ $shape == 1x32768 ]]; then splits=5; fi
  if [[ $shape == 8x512 ]]; then splits=1; rounds=5; fi
  bash "$SOURCE/benchmarks/run_pspkv_mixed_opt.sh" --card "$CARD" --run-dir "$RUN" --container "$WORKER" \
    --phase model --skip-build --previous-library "$PREVIOUS" --previous-optimization vscale_warm \
    --optimization group2 --prefill-writer direct --model-splits "$splits" --shapes "$shape" --rounds "$rounds"
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'
echo "Comparison table and raw rounds: $RUN/results/OPT_COMPARISON.md"

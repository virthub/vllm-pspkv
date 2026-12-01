#!/usr/bin/env bash
# Re-run against the frozen previous library on an idle 910B3. No other job is stopped.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOURCE=$(cd "$HERE/../../../../.." && pwd)
CARD=${1:-3}
OPT=${2:-vscale_warm}
RUN=${3:-/root/zhang/pspkv-vscale-reproduce-$(date +%Y%m%d-%H%M%S)}
PREVIOUS=${4:-/root/zhang/pspkv-prefill-opt-20261127/assets/libpspkv-mixed-prefill.so}
[[ $CARD =~ ^[0-9]+$ && ! -e $RUN && -f $PREVIOUS ]] || exit 2
case "$OPT" in vscale|vscale_warm) ;; *) exit 2 ;; esac
EXPECTED=82abc3e10ee0d9a5bcf001dd3506c779255331a206b12fbd5ea0835da1075d66
[[ $(sha256sum "$PREVIOUS" | cut -d ' ' -f 1) == "$EXPECTED" ]] || { echo 'Previous library hash differs'; exit 2; }
IMAGE=quay.io/ascend/vllm-ascend@sha256:a926b560b81785a9f820f975748a39807f0b1753675ab40ec30cb4ae3dabb71e
RUNNER=(bash "$SOURCE/benchmarks/run_pspkv_mixed_cube.sh" --card "$CARD" --run-dir "$RUN" --image "$IMAGE")
OPT_RUNNER=(bash "$SOURCE/benchmarks/run_pspkv_mixed_opt.sh" --card "$CARD" --run-dir "$RUN" --previous-library "$PREVIOUS")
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
"${RUNNER[@]}" --container "$WORKER" verify --optimized --int8-pair --output /results/verify.json
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/verify_pspkv_vscale.py --library /assets/libpspkv-mixed-cube.so --output /results/verify-vscale.json'
for shape in 1x512 1x32768 8x512 8x32768; do
  splits=8; rounds=3
  if [[ $shape == 1x32768 ]]; then splits=5; fi
  if [[ $shape == 8x512 ]]; then splits=1; rounds=5; fi
  "${OPT_RUNNER[@]}" --container "$WORKER" --phase model --skip-build \
    --previous-optimization deep --optimization "$OPT" --prefill-writer direct \
    --model-splits "$splits" --rounds "$rounds" --shapes "$shape"
done
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py'
echo "Results and comparison table: $RUN/results/OPT_COMPARISON.md"

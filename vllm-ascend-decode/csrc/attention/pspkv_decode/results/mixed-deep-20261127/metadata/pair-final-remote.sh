#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-mixed-deep-20261127
RUN=$PARENT/pair-final
[[ ! -e $RUN ]] || exit 2
mkdir -p "$RUN/assets" "$RUN/results"
cd "$PARENT/source"
WORKER=
cleanup() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$RUN/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$RUN/results/exit-code"
  exit "$result"
}
trap cleanup EXIT
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
sha256sum csrc/attention/pspkv_decode/mixed_cube_pair_probe.asc benchmarks/bench_pspkv_pair_layout.py > "$RUN/results/source.sha256"
docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/csrc/attention/pspkv_decode/build.py /assets/libpspkv-pair-probe.so --source mixed_cube_pair_probe.asc' > "$RUN/results/build.log" 2>&1
sha256sum "$RUN/assets/libpspkv-pair-probe.so" > "$RUN/results/library.sha256"
timeout 180 docker exec "$WORKER" bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec /workspace/pspkv-native-build/.venv/bin/python -u /plugin/benchmarks/bench_pspkv_pair_layout.py --library /assets/libpspkv-pair-probe.so --output /results/pair-layout.json' > "$RUN/results/pair-layout.log" 2>&1

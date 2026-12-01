#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-mixed-stream-20261127
RUN=$PARENT/native-audit
while [[ ! -f $PARENT/extended-model/results/exit-code ]]; do sleep 15; done
[[ $(cat "$PARENT/extended-model/results/exit-code") == 0 ]] || exit 1
[[ ! -e $RUN ]] || exit 2
mkdir -p "$RUN/assets" "$RUN/results"
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$RUN/assets/"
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
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" worker
read -r WORKER < "$RUN/results/worker-container.txt"
for shape in 8x512 1x4096; do
  batch=${shape%x*}; input=${shape#*x}; splits=8
  if (( batch == 8 )); then splits=1; fi
  bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir "$RUN" --container "$WORKER" model \
    --engine native --variant native --kv-policy fp16 --graph --input "$input" --batch "$batch" \
    --output-tokens 32 --rounds 5 --splits "$splits" --kv-bytes 4294967296 \
    --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --output "/results/model-native-$shape.json" \
    > "$RUN/results/model-native-$shape.log" 2>&1
done

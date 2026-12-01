#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-quad-20261129
TASK_ROOT=$PARENT/quality
[[ $(cat "$PARENT/results/validation-r2-exit-code") == 0 && ! -e $TASK_ROOT ]] || exit 2
read -r SELECTED < "$PARENT/results/selected-preset.txt"
mkdir -p "$TASK_ROOT/assets" "$TASK_ROOT/results"
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/"
cp /root/zhang/pspkv-prefill-opt-20261127/source/benchmarks/sonnet.txt "$TASK_ROOT/assets/sonnet.txt"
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
CARD=0
STATE=$(npu-smi info -t proc-mem -i "$CARD" -c 0)
if [[ $STATE != *"No process in device."* ]]; then CARD=1; fi
echo "$CARD" > "$TASK_ROOT/results/card.txt"
bash benchmarks/run_pspkv_mixed_cube.sh --card "$CARD" --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
for task in natural arithmetic retrieval; do
  input=4096; bytes=4294967296; prompt_kind=$task; extra=()
  if [[ $task == natural ]]; then prompt_kind=repeat; extra=(--prompt-file /assets/sonnet.txt); fi
  if [[ $task == retrieval ]]; then input=32768; bytes=8589934592; fi
  for variant in native previous_int8 optimized_int8; do
    engine=cube_int8_pair_pv; policy=adaptive; optimization=$SELECTED; writer=direct; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    if [[ $variant == previous_int8 ]]; then optimization=group2_direct_exchange; library=/assets/libpspkv-mixed-cube-previous.so; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card "$CARD" --run-dir "$TASK_ROOT" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" --cube-optimization "$optimization" \
      --prefill-writer "$writer" --prefill-engine native --graph --prompt-kind "$prompt_kind" "${extra[@]}" --input "$input" --batch 1 \
      --decode-logprobs --output-tokens 192 --rounds 2 --splits 5 --kv-bytes "$bytes" --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
      --output "/results/quality-$task-$variant.json" > "$TASK_ROOT/results/quality-$task-$variant.log" 2>&1
  done
done
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py
'

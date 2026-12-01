#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-ring-20261129
TASK_ROOT=$PARENT/quality-parallel
mkdir -p "$TASK_ROOT/assets" "$TASK_ROOT/results"
WORKER=
finish() {
  result=$?
  trap - EXIT
  if [[ -n $WORKER ]]; then docker stop --time 10 "$WORKER" > "$TASK_ROOT/results/worker-stop.log" 2>&1 || true; fi
  echo "$result" > "$TASK_ROOT/results/exit-code"
  exit "$result"
}
trap finish EXIT
STATE=$(npu-smi info -t proc-mem -i 6 -c 0)
[[ $STATE == *"No process in device."* ]] || exit 2
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/"
cd "$PARENT/source"
bash benchmarks/run_pspkv_mixed_cube.sh --card 6 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
while [[ ! -f $PARENT/results/validation-final-exit-code || ! -f $PARENT/results/selection-final-exit-code ]]; do sleep 3; done
[[ $(cat "$PARENT/results/validation-final-exit-code") == 0 && $(cat "$PARENT/results/selection-final-exit-code") == 0 ]] || exit 2
read -r SELECTED < "$PARENT/results/selected-preset.txt"
cp /root/zhang/pspkv-prefill-opt-20261127/source/benchmarks/sonnet.txt "$TASK_ROOT/assets/sonnet.txt"
for task in natural arithmetic retrieval; do
  input=4096; bytes=4294967296; prompt_kind=$task; extra=()
  if [[ $task == natural ]]; then prompt_kind=repeat; extra=(--prompt-file /assets/sonnet.txt); fi
  if [[ $task == retrieval ]]; then input=32768; bytes=8589934592; fi
  for variant in native previous_int8 optimized_int8; do
    engine=cube_int8_pair_pv; policy=adaptive; optimization=$SELECTED; writer=direct; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    if [[ $variant == previous_int8 ]]; then optimization=group4_command; library=/assets/libpspkv-mixed-cube-previous.so; fi
    timeout 360 bash benchmarks/run_pspkv_mixed_cube.sh --card 6 --run-dir "$TASK_ROOT" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" --cube-optimization "$optimization" \
      --prefill-writer "$writer" --prefill-engine native --graph --prompt-kind "$prompt_kind" "${extra[@]}" --input "$input" --batch 1 \
      --decode-logprobs --output-tokens 192 --rounds 2 --splits 5 --kv-bytes "$bytes" --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
      --output "/results/quality-$task-$variant.json" > "$TASK_ROOT/results/quality-$task-$variant.log" 2>&1
  done
done
cmp "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$PARENT/assets/libpspkv-mixed-cube.so"
cmp "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" "$PARENT/assets/libpspkv-mixed-cube-previous.so"

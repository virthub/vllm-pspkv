#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-pbridge-20261129
finish() { echo "$?" > "$TASK_ROOT/results/quality-exit-code"; }
trap finish EXIT
while [[ ! -f $TASK_ROOT/results/model-final-exit-code ]]; do sleep 3; done
[[ $(cat "$TASK_ROOT/results/model-final-exit-code") == 0 ]] || exit 2
# Reuse independent-card results if that optional worker succeeded.
if [[ -d $TASK_ROOT/quality-parallel/results ]]; then
  while [[ ! -f $TASK_ROOT/quality-parallel/results/exit-code ]]; do sleep 5; done
  cp "$TASK_ROOT/quality-parallel/results/exit-code" "$TASK_ROOT/results/quality-parallel-exit-code"
  if [[ $(cat "$TASK_ROOT/quality-parallel/results/exit-code") == 0 ]]; then
    cp "$TASK_ROOT/quality-parallel/results/quality-"* "$TASK_ROOT/results/"
    echo 0 > "$TASK_ROOT/results/quality-card.txt"
    exit 0
  fi
fi
echo 1 > "$TASK_ROOT/results/quality-card.txt"
cd "$TASK_ROOT/source"
read -r SELECTED < "$TASK_ROOT/results/selected-preset.txt"
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
cp /root/zhang/pspkv-prefill-opt-20261127/source/benchmarks/sonnet.txt "$TASK_ROOT/assets/sonnet.txt"
for task in natural arithmetic retrieval; do
  input=4096; bytes=4294967296; prompt_kind=$task; extra=()
  if [[ $task == natural ]]; then prompt_kind=repeat; extra=(--prompt-file /assets/sonnet.txt); fi
  if [[ $task == retrieval ]]; then input=32768; bytes=8589934592; fi
  for variant in native previous_int8 optimized_int8; do
    engine=cube_int8_pair_pv; policy=adaptive; optimization=$SELECTED; writer=direct; library=/assets/libpspkv-mixed-cube.so
    if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
    if [[ $variant == previous_int8 ]]; then optimization=group4_prefetch; library=/assets/libpspkv-mixed-cube-previous.so; fi
    bash benchmarks/run_pspkv_mixed_cube.sh --card 1 --run-dir "$TASK_ROOT" --container "$WORKER" model \
      --variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" --cube-optimization "$optimization" \
      --prefill-writer "$writer" --prefill-engine native --graph --prompt-kind "$prompt_kind" "${extra[@]}" --input "$input" --batch 1 \
      --decode-logprobs --output-tokens 192 --rounds 2 --splits 5 --kv-bytes "$bytes" --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
      --output "/results/quality-$task-$variant.json" > "$TASK_ROOT/results/quality-$task-$variant.log" 2>&1
  done
done
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256"

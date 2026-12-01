#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-codec-20261130
TASK_ROOT=$PARENT/final2-quality-4
while [[ ! -f $PARENT/results/screen-r4-exit-code || ! -f $PARENT/results/selected-r4-preset.txt || ! -f $PARENT/chunk-quality-4/results/exit-code ]]; do sleep 3; done
[[ $(cat "$PARENT/results/screen-r4-exit-code") == 0 && $(cat "$PARENT/chunk-quality-4/results/exit-code") == 0 ]]
read -r SELECTED < "$PARENT/results/selected-r4-preset.txt"
[[ ! -e $TASK_ROOT ]]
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
cp -a "$PARENT/source" "$TASK_ROOT/source"
cp "$PARENT/assets/libpspkv-codec-r4.so" "$TASK_ROOT/assets/libpspkv-mixed-cube.so"
cp "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/"
cp "$PARENT/source-r4c-sha256.json" "$TASK_ROOT/source-sha256.json"
cp "$PARENT/teacher-force.py" "$TASK_ROOT/assets/"
cp /root/zhang/pspkv-prefill-opt-20261127/source/benchmarks/sonnet.txt "$TASK_ROOT/assets/sonnet.txt"
for task in natural arithmetic retrieval; do
  cp "/root/zhang/pspkv-ring-20261129/results/quality-$task-native.json" "$TASK_ROOT/assets/targets-$task.json"
done
echo "$SELECTED" > "$TASK_ROOT/results/selected-preset.txt"
cd "$TASK_ROOT/source"
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$TASK_ROOT" worker
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/bench_pspkv_mixed_cube_vllm.py \
    --cube-optimization "$1" --engine cube_int8_pair_pv --help
' bash "$SELECTED" > "$TASK_ROOT/results/cli-preflight.log" 2>&1
docker exec "$WORKER" bash -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  exec /workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/capture_pspkv_mixed_opt_environment.py --output /results/environment-runtime-r4c.json
'
# Reuse completed untimed controls from the CLI-only failed attempt.
for variant in native previous_int8; do
  cp "$PARENT/final-quality-4/results/teacher-natural-$variant.json" "$TASK_ROOT/results/"
  sha256sum "$PARENT/final-quality-4/results/teacher-natural-$variant.json"
done > "$TASK_ROOT/results/reused-quality-controls.sha256"
sha256sum "$TASK_ROOT/assets/"* > "$TASK_ROOT/results/assets.sha256"
for kind in teacher quality; do
  for task in natural arithmetic retrieval; do
    input=4096; bytes=4294967296; prompt_kind=$task; extra=()
    if [[ $task == natural ]]; then prompt_kind=repeat; extra=(--prompt-file /assets/sonnet.txt); fi
    if [[ $task == retrieval ]]; then input=32768; bytes=8589934592; fi
    for variant in native previous_int8 optimized_int8; do
      if [[ $kind == teacher && $task == natural && $variant != optimized_int8 ]]; then continue; fi
      engine=cube_int8_pair_pv; policy=adaptive; optimization=$SELECTED; writer=direct; library=/assets/libpspkv-mixed-cube.so
      if [[ $variant == native ]]; then engine=native; policy=fp16; optimization=none; writer=legacy; fi
      if [[ $variant == previous_int8 ]]; then optimization=group4_exchange_banks_events_value; library=/assets/libpspkv-mixed-cube-previous.so; fi
      args=(--variant "$variant" --library "$library" --engine "$engine" --kv-policy "$policy" --cube-optimization "$optimization"
        --prefill-writer "$writer" --prefill-engine native --graph --prompt-kind "$prompt_kind" "${extra[@]}" --input "$input" --batch 1
        --decode-logprobs --output-tokens 192 --rounds 2 --splits 5 --kv-bytes "$bytes" --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4
        --output "/results/$kind-$task-$variant.json")
      if [[ $kind == teacher ]]; then
        timeout 480 docker exec -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e OMP_NUM_THREADS=4 "$WORKER" bash -c '
          source /usr/local/Ascend/ascend-toolkit/set_env.sh
          exec /workspace/pspkv-native-build/.venv/bin/python -u /assets/teacher-force.py --targets-file "$1" "${@:2}"
        ' bash "/assets/targets-$task.json" "${args[@]}" > "$TASK_ROOT/results/$kind-$task-$variant.log" 2>&1
      else
        timeout 480 bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir "$TASK_ROOT" --container "$WORKER" model \
          "${args[@]}" > "$TASK_ROOT/results/$kind-$task-$variant.log" 2>&1
      fi
    done
  done
done
sha256sum -c "$TASK_ROOT/results/assets.sha256"

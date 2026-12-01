#!/usr/bin/env bash
set -euo pipefail
PARENT=/root/zhang/pspkv-quad-20261129
TASK_ROOT=$PARENT/main-primary1
finish() {
  result=$?
  echo "$result" > "$PARENT/results/start-primary1-exit-code"
  if [[ ! -f $TASK_ROOT/results/model-primary1-exit-code ]]; then
    mkdir -p "$TASK_ROOT/results"
    echo "$result" > "$TASK_ROOT/results/model-primary1-exit-code"
  fi
}
trap finish EXIT
[[ ! -e $TASK_ROOT ]] || exit 2
STATE=$(npu-smi info -t proc-mem -i 1 -c 0)
[[ $STATE == *"No process in device."* ]] || { echo "$STATE"; exit 3; }
mkdir -p "$TASK_ROOT/assets" "$TASK_ROOT/results"
cp "$PARENT/assets/libpspkv-mixed-cube.so" "$PARENT/assets/libpspkv-mixed-cube-previous.so" "$TASK_ROOT/assets/"
cp "$PARENT/results/selected-preset.txt" "$PARENT/results/validation-r2-exit-code" "$TASK_ROOT/results/"
sha256sum "$TASK_ROOT/assets/libpspkv-mixed-cube.so" "$TASK_ROOT/assets/libpspkv-mixed-cube-previous.so" > "$TASK_ROOT/results/selected-libraries.sha256"
bash "$PARENT/model-primary1.sh"

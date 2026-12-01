#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-quad-20261129
STAGE=$TASK_ROOT/delivery-raw
[[ ! -e $STAGE ]] || exit 2
mkdir -p "$STAGE/main" "$STAGE/quality" "$STAGE/failed-quality-card0" "$STAGE/diagnostics" "$STAGE/scripts"
find "$TASK_ROOT/results" -maxdepth 1 -type f -exec cp -t "$STAGE/diagnostics" {} +
find "$TASK_ROOT/quality/results" -maxdepth 1 -type f -exec cp -t "$STAGE/failed-quality-card0" {} +
find "$TASK_ROOT/quality-retry/results" -maxdepth 1 -type f -exec cp -t "$STAGE/quality" {} +
find "$TASK_ROOT/main-primary1/results" -maxdepth 1 -type f -exec cp -t "$STAGE/main" {} +
while IFS= read -r file; do
  rel=${file#"$TASK_ROOT/main-primary1/results/"}
  mkdir -p "$STAGE/main/$(dirname "$rel")"
  cp "$file" "$STAGE/main/$rel"
done < <(find "$TASK_ROOT/main-primary1/results" -name kernel_details.csv -type f)
find "$TASK_ROOT" -maxdepth 1 -type f \( -name '*.sh' -o -name '*.py' \) -exec cp -t "$STAGE/scripts" {} +
cp "$TASK_ROOT/source-r2-sha256.json" "$STAGE/source-sha256.json"
sha256sum "$TASK_ROOT/assets/"*.so "$TASK_ROOT/main-primary1/assets/"*.so > "$STAGE/libraries.sha256"
for card in 0 1 4; do
  npu-smi info -t proc-mem -i "$card" -c 0
done > "$STAGE/final-resource-receipt.txt"
date -u >> "$STAGE/final-resource-receipt.txt"
tar -czf "$TASK_ROOT/delivery-raw.tar.gz" -C "$STAGE" .
sha256sum "$TASK_ROOT/delivery-raw.tar.gz"

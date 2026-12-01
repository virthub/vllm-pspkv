#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/root/zhang/pspkv-ring-20261129
while [[ ! -f $TASK_ROOT/results/final-exit-code ]]; do sleep 5; done
[[ $(cat "$TASK_ROOT/results/final-exit-code") == 0 ]] || exit 2
read -r WORKER < "$TASK_ROOT/results/worker-container.txt"
if docker inspect "$WORKER" > /dev/null 2>&1; then
  docker stop --time 10 "$WORKER" >> "$TASK_ROOT/results/final-worker-stop.log" 2>&1
fi
# --rm cleanup can complete after docker stop returns.
for attempt in {1..20}; do
  if ! docker inspect "$WORKER" > /dev/null 2>&1; then break; fi
  sleep 1
done
if docker inspect "$WORKER" > /dev/null 2>&1; then echo 'Own worker still exists'; exit 2; fi
cd "$TASK_ROOT/source"
sha256sum -c "$TASK_ROOT/source-files.sha256" > "$TASK_ROOT/results/final-source-verification.txt"
sha256sum -c "$TASK_ROOT/results/selected-libraries.sha256" > "$TASK_ROOT/results/final-library-verification.txt"
STAGE=$TASK_ROOT/delivery-raw
[[ ! -e $STAGE ]] || exit 2
mkdir -p "$STAGE/main" "$STAGE/quality" "$STAGE/diagnostics" "$STAGE/scripts" "$STAGE/source-archives"
for file in "$TASK_ROOT/results/"*; do
  [[ -f $file ]] || continue
  name=${file##*/}
  case "$name" in
    audit-forward-*|audit-reverse-*) cp "$file" "$STAGE/diagnostics/" ;;
    model-*|audit-*|kernel-profile-*) cp "$file" "$STAGE/main/" ;;
    quality-*) cp "$file" "$STAGE/quality/" ;;
    *) cp "$file" "$STAGE/diagnostics/" ;;
  esac
done
while IFS= read -r file; do
  rel=${file#"$TASK_ROOT/results/"}
  mkdir -p "$STAGE/main/$(dirname "$rel")"
  cp "$file" "$STAGE/main/$rel"
done < <(find "$TASK_ROOT/results" -name kernel_details.csv -type f)
find "$TASK_ROOT" -maxdepth 1 -type f \( -name '*.sh' -o -name '*.py' \) -exec cp -t "$STAGE/scripts" {} +
if [[ -d $TASK_ROOT/quality-parallel/results ]]; then
  mkdir -p "$STAGE/quality-independent-card6"
  find "$TASK_ROOT/quality-parallel/results" -maxdepth 1 -type f -exec cp -t "$STAGE/quality-independent-card6" {} +
fi
for file in "$TASK_ROOT/"*.tar.gz; do
  case "${file##*/}" in overlay-*|before-source*|source-r1-final*|source-r2-final*|source-r3-final*|value-probe-*) cp "$file" "$STAGE/source-archives/" ;; esac
done
cp "$TASK_ROOT/source-r3-sha256.json" "$STAGE/source-sha256.json"
cp "$TASK_ROOT/source-r1-sha256.json" "$TASK_ROOT/source-r2-sha256.json" "$TASK_ROOT/before-sha256.json" "$STAGE/source-archives/"
sha256sum "$TASK_ROOT/assets/"*.so > "$STAGE/libraries.sha256"
for card in 0 1 2 3 4 5 6 7; do npu-smi info -t proc-mem -i "$card" -c 0; done > "$STAGE/final-resource-receipt.txt"
date -u >> "$STAGE/final-resource-receipt.txt"
tar -czf "$TASK_ROOT/delivery-raw.tar.gz" -C "$STAGE" .
sha256sum "$TASK_ROOT/delivery-raw.tar.gz"

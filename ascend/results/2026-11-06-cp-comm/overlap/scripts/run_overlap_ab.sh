#!/usr/bin/env bash
# A/B: ring communication/compute overlap and decode stats payload compression.
set -uo pipefail
ROOT=/root/zhang/pspkv-cp-profile-20261105
SRC=/root/zhang/pspkv-cp-comm-20261106/overlap-source
BASE=/root/zhang/pspkv-cp-comm-20261106/results
MODEL06=/root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B
MODEL4B=/root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507
mkdir -p "$BASE"
run() {
  local name=$1; shift
  echo "=== START $name $(date +%F_%T) ==="
  PSPKV_CP_CARDS=4,7 PSPKV_CP_ROOT="$ROOT" PSPKV_CP_RESULTS="$BASE/$name" \
    timeout --signal=TERM --kill-after=30s 1500 bash "$SRC/run.sh" "$@" \
    > "$BASE/$name.launch.log" 2>&1
  local rc=$?
  echo "=== END $name rc=$rc $(date +%F_%T) ==="
  if [ $rc -ne 0 ]; then echo "$name FAILED rc=$rc"; fi
}
COMMON06=(--model "$MODEL06" --input 2048 --outputs 32 --batch 8 --rounds 2 --warmup-input 2048 --fused-cast --fused-writer --modes fp16 --reference)
run 06b-control "${COMMON06[@]}"
run 06b-control-comm "${COMMON06[@]}" --profile --profile-level communication --profile-stride 8
run 06b-ring "${COMMON06[@]}" --ring-overlap
run 06b-ring-comm "${COMMON06[@]}" --ring-overlap --profile --profile-level communication --profile-stride 8
run 06b-stats16 "${COMMON06[@]}" --stats-fp16 --reuse-buffers
run 06b-combo "${COMMON06[@]}" --ring-overlap --stats-fp16 --reuse-buffers
COMMON4B=(--model "$MODEL4B" --input 1024 --outputs 16 --batch 8 --rounds 2 --warmup-input 1024 --fused-cast --fused-writer --modes fp16 --reference)
run 4b-control "${COMMON4B[@]}"
run 4b-ring "${COMMON4B[@]}" --ring-overlap
echo ALL_DONE

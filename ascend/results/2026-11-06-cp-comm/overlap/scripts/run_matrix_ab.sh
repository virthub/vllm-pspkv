#!/usr/bin/env bash
# 2x2 A/B in one session: {FP32 KV, FP16 KV} x {no overlap, ring overlap}, CP=2, cards 4,7.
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
  echo "=== END $name rc=$? $(date +%F_%T) ==="
}
C06=(--model "$MODEL06" --input 2048 --outputs 32 --batch 8 --rounds 2 --warmup-input 2048 --fused-cast --fused-writer --reference)
run 06b-fp32-base "${C06[@]}" --modes fp32
run 06b-fp32-ring "${C06[@]}" --modes fp32 --ring-overlap
run 06b-fp16-base "${C06[@]}" --modes fp16
run 06b-fp16-ring "${C06[@]}" --modes fp16 --ring-overlap
C4B=(--model "$MODEL4B" --input 1024 --outputs 16 --batch 8 --rounds 2 --warmup-input 1024 --fused-cast --fused-writer --reference)
run 4b-fp32-base "${C4B[@]}" --modes fp32
run 4b-fp32-ring "${C4B[@]}" --modes fp32 --ring-overlap
run 4b-fp16-base "${C4B[@]}" --modes fp16
run 4b-fp16-ring "${C4B[@]}" --modes fp16 --ring-overlap
echo ALL_DONE

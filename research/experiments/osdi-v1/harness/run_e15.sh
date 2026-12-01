#!/bin/bash
# E15 offline matrix driver: one child process per method so that an OOM or a
# crash is recorded instead of aborting the whole sweep.
set -u
ROOT=${ROOT:-$HOME/pspkv-osdi}
H=$ROOT/tools/harness
PY=$ROOT/env/venv/bin/python
MODEL=$ROOT/models/Qwen3-1.7B
OUT=${OUT:-$ROOT/results/osdi-v1/E15/rtx5090d_v2/Qwen3-1.7B/cfg-base-v1/$(date +%Y%m%dT%H%M%S)}
ROUNDS=${ROUNDS:-5}
SMOKE=${SMOKE:-}
mkdir -p "$OUT"
export PATH=$HOME/.local/bin:$ROOT/cuda-12.8/bin:$PATH
export CUDA_HOME=$ROOT/cuda-12.8
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
# Compiled kernels use 16 tokens/block; keep the Python side in sync.
export PSP_KV_BLOCK_SIZE=${PSP_KV_BLOCK_SIZE:-16}
cd $ROOT/src-dev || exit 1

run_one() {  # name, env assignments, extra args
  local name=$1; shift
  local envs=$1; shift
  echo "=== $name $(date +%H:%M:%S) ==="
  env $envs $PY "$H/e15_matrix.py" --model "$MODEL" --out "$OUT/$name.json" \
      --method "$name" --rounds "$ROUNDS" ${SMOKE:+--smoke} "$@" \
      > "$OUT/$name.log" 2>&1
  echo "$name exit=$?"
  grep -v '^\s*$' "$OUT/$name.log" | tail -4
}

# B00 native best available route
run_one B00_native ""
# B01 native, eager (no cuda graphs / no compile)
run_one B01_native_eager "" --enforce-eager
# B02 enhanced reader, full precision KV (the "same reader" anchor)
run_one B02_psp_lossless "PSPKV_FORMAT=1 PSPKV_PRECISION=lossless" --attention-backend PSP_KV --enforce-eager
# B03 whole page INT8 (e4m3), basic layout
run_one B03_psp_e4m3 "PSPKV_FORMAT=1 PSPKV_PRECISION=e4m3" --attention-backend PSP_KV --enforce-eager
# B04 adaptive per-block precision (magnitude criterion), basic layout
run_one B04_psp_adaptive "PSPKV_FORMAT=1 PSPKV_PRECISION=e4m3 PSPKV_ADAPTIVE_PRECISION=1" --attention-backend PSP_KV --enforce-eager
# B05 basic layout (token-major V), full precision -- the second reader
run_one B05_psp_fmt0_lossless "PSPKV_FORMAT=0 PSPKV_PRECISION=lossless" --attention-backend PSP_KV --enforce-eager

python3 - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
rows = []
for f in sorted(out.glob("*.json")):
    d = json.loads(f.read_text())
    for r in d["results"]:
        s = r["summary"]
        rows.append(dict(method=d["method"], ctx=r["ctx"], batch=r["batch"],
                         round=r["round"], ttft_ms=s.get("ttft_ms_median"),
                         tpot_ms=s.get("tpot_ms_median"),
                         total_s=s.get("total_s_median"),
                         peak_alloc=d.get("peak_alloc_bytes")))
(out / "matrix.csv").write_text(
    "method,ctx,batch,round,ttft_ms,tpot_ms,total_s,peak_alloc\n" +
    "\n".join(",".join("" if v is None else str(v) for v in (r["method"], r["ctx"], r["batch"], r["round"], r["ttft_ms"], r["tpot_ms"], r["total_s"], r["peak_alloc"])) for r in rows) + "\n")
print("matrix.csv rows:", len(rows), "->", out / "matrix.csv")
PY

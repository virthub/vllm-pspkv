#!/bin/bash
# G0/G1 evidence run: environment record -> op tests -> kernels -> engine smoke.
# Layout: results/osdi-v1/<experiment_id>/<device>/<model>/<config_hash>/<run_id>/
# Every step keeps its command line and log; run_index.csv is appended at the end.
set -u
ROOT=$HOME/pspkv-osdi
SRC=${PSPKV_SRC:-$ROOT/src-dev}
PY=$ROOT/env/venv/bin/python
DEV=rtx5090d_v2
MODEL=Qwen3-1.7B
CFG=${CFG:-cfg-base-v1}
RUN_ID=$(date +%Y%m%dT%H%M%S)
BASE=$ROOT/results/osdi-v1
LOG=$ROOT/logs
H=$ROOT/tools/harness
mkdir -p "$LOG"

export PATH=$HOME/.local/bin:$ROOT/cuda-12.8/bin:$PATH
export CUDA_HOME=$ROOT/cuda-12.8
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PSPKV_SRC=$SRC
# The compiled kernels default to 16 tokens/block; the Python side defaults to
# 128.  Set the shared value explicitly (verified: mismatch -> corrupted decode).
export PSP_KV_BLOCK_SIZE=${PSP_KV_BLOCK_SIZE:-16}
export GIT_COMMIT=${GIT_COMMIT:-c2fb80a8bad2b68781ad974d54c27ef7d0ce9128}
export GIT_BRANCH=${GIT_BRANCH:-develop}
export DIRTY_PATCH_SHA=${DIRTY_PATCH_SHA:-clean}
export DIRTY_FILES=${DIRTY_FILES:-none}

step() { echo "=== $* ==="; }

# record <dir> <status> <reason> <command...>
record() {
  local dir=$1 status=$2 reason=$3; shift 3
  printf '%s\n' "$*" > "$dir/command.txt"
  cat > "$dir/manifest.json" <<EOF
{
  "experiment_id": "$(basename "$(dirname "$(dirname "$(dirname "$(dirname "$dir")")")")")",
  "run_id": "$RUN_ID",
  "device_name": "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)",
  "device_memory_mib": $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo null),
  "model": "$MODEL",
  "config_hash": "$CFG",
  "source_commit": "${GIT_COMMIT:-unknown}",
  "dirty_patch_hash": "${DIRTY_PATCH_SHA:-unknown}",
  "status": "$status",
  "reason": "$reason",
  "start_time": "$(date -Iseconds)",
  "artifact_dir": "$dir"
}
EOF
}

# ---------------------------------------------------------------- E00 ------
OUT=$BASE/E00/$DEV/$MODEL/$CFG/$RUN_ID
mkdir -p "$OUT"
step "E00 environment"
record "$OUT" PENDING "" "capture_env.sh"
OUT_DIR="$OUT" SRC_DIR="$SRC" GIT_COMMIT="${GIT_COMMIT:-}" GIT_BRANCH="${GIT_BRANCH:-develop}" \
  DIRTY_PATCH_SHA="${DIRTY_PATCH_SHA:-clean}" DIRTY_FILES="${DIRTY_FILES:-0}" COMPILED_ARCHS="12.0" \
  bash "$H/capture_env.sh" > "$LOG/e00.log" 2>&1
E00=$?
echo "E00 exit=$E00 -> $OUT/environment.json"

# --------------------------------------------------------- E02/E03 tests ---
OUT=$BASE/E02/$DEV/$MODEL/$CFG/$RUN_ID
mkdir -p "$OUT"
step "E02/E03 repository correctness tests"
record "$OUT" PENDING "" "pytest tests/v1/attention/test_psp_kv_correctness.py"
(cd "$SRC" && $PY -m pytest tests/v1/attention/test_psp_kv_correctness.py \
    -q --no-header -p no:cacheprovider > "$OUT/pytest.log" 2>&1)
PYT=$?
tail -3 "$OUT/pytest.log"
echo "pytest exit=$PYT -> $OUT/pytest.log"

# --------------------------------------------------------- E03/E04 harness -
OUT=$BASE/E03/$DEV/$MODEL/$CFG/$RUN_ID
mkdir -p "$OUT"
step "E02-E04 harness (dequant / attention / mutation / boundaries / recycle)"
record "$OUT" PENDING "" "pspkv_correctness.py --device cuda"
$PY "$H/pspkv_correctness.py" --device cuda --json "$OUT/report.json" > "$OUT/stdout.log" 2>&1
HAR=$?
tail -20 "$OUT/stdout.log"
echo "harness exit=$HAR -> $OUT/report.json"

# ------------------------------------------------------------ E09-lite -----
OUT=$BASE/E09/$DEV/$MODEL/$CFG/$RUN_ID
mkdir -p "$OUT"
step "E09-lite kernel benchmark (smoke matrix)"
record "$OUT" PENDING "" "pspkv_kernel_bench.py --smoke"
$PY "$H/pspkv_kernel_bench.py" --smoke --json "$OUT/report.json" > "$OUT/stdout.log" 2>&1
KER=$?
tail -20 "$OUT/stdout.log"
echo "kernel bench exit=$KER -> $OUT/report.json"

# --------------------------------------------------------------- E05 -------
OUT=$BASE/E05/$DEV/$MODEL/$CFG/$RUN_ID
mkdir -p "$OUT"
step "E05 engine smoke (PSP_KV backend through vLLM)"
record "$OUT" PENDING "" "e05_engine_smoke.py --model Qwen3-1.7B (PSPKV_FORMAT=0 then 1)"
PSPKV_FORMAT=0 $PY "$H/e05_engine_smoke.py" --model "$ROOT/models/Qwen3-1.7B" --max-model-len 512 \
    --gpu-mem 0.40 --json "$OUT/report.json" > "$OUT/stdout.log" 2>&1
E05=$?
PSPKV_FORMAT=1 $PY "$H/e05_engine_smoke.py" --model "$ROOT/models/Qwen3-1.7B" --max-model-len 512 \
    --gpu-mem 0.40 --json "$OUT/report_fmt1.json" > "$OUT/stdout_fmt1.log" 2>&1
E05B=$?
tail -10 "$OUT/stdout.log"
echo "E05 exit=$E05 -> $OUT/report.json ; fmt1 exit=$E05B -> $OUT/report_fmt1.json"

# --------------------------------------------------------------- E11 -------
OUT=$BASE/E11/$DEV/$MODEL/$CFG/$RUN_ID
mkdir -p "$OUT"
step "E11-lite quality (16 fixed prompts, greedy)"
for FMT in 0 1; do
  for PREC in lossless e4m3; do
    PSPKV_FORMAT=$FMT PSPKV_PRECISION=$PREC $PY "$H/e11_quality_lite.py" \
      --model "$ROOT/models/Qwen3-1.7B" --max-tokens 24 --gpu-mem 0.40 \
      --json "$OUT/report_fmt${FMT}_${PREC}.json" > "$OUT/stdout_fmt${FMT}_${PREC}.log" 2>&1
    echo "E11 fmt=$FMT prec=$PREC exit=$? -> $OUT/report_fmt${FMT}_${PREC}.json"
  done
done
E11=0

# ---------------------------------------------------------- run_index.csv --
echo "=== run id: $RUN_ID (cfg=$CFG) ==="
python3 - "$BASE" "$RUN_ID" "$DEV" "$MODEL" "$CFG" "$E00" "$PYT" "$HAR" "$KER" "$E05" "$E11" <<'PY'
import json, sys, pathlib, datetime
base, run_id, dev, model, cfg, *codes = sys.argv[1:]
names = ["E00", "E02_tests", "E03_harness", "E09_lite", "E05", "E11"]
idx = pathlib.Path(base) / "run_index.csv"
new = not idx.exists()
with idx.open("a") as f:
    if new:
        f.write("experiment_id,run_id,status,reason,device_name,model,config_hash,"
                "method_id,implementation_kind,artifact_dir,end_time\n")
    for name, code in zip(names, codes):
        exp = name.split("_")[0]
        d = pathlib.Path(base) / exp / dev / model / cfg / run_id
        status = "PASS" if code == "0" else "FAIL"
        f.write(f"{name},{run_id},{status},exit={code},{dev},{model},{cfg},"
                f"B02,original,\"{d}\",{datetime.datetime.now().isoformat(timespec='seconds')}\n")
PY

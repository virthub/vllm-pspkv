#!/usr/bin/env bash
# E00: capture the exact environment that produced each experimental result.
# Writes environment/environment.json and prints a human-readable summary.
# Run on the GPU host from the source root:  bash tools/capture_env.sh
set -uo pipefail
SRC_DIR="${SRC_DIR:-${PSPKV_SRC:-$HOME/pspkv-osdi/src-dev}}"
OUT_DIR="${OUT_DIR:-$SRC_DIR/research/experiments/osdi-v1/environment}"
mkdir -p "$OUT_DIR"
PY="${PY:-$HOME/pspkv-osdi/env/venv/bin/python}"
NVCC="${NVCC:-$HOME/pspkv-osdi/cuda-12.8/bin/nvcc}"

json_escape() { "$PY" -c 'import json,sys;print(json.dumps(sys.stdin.read()))'; }

gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
gpu_mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
cap=$("$PY" - <<'P'
import torch
print(".".join(map(str, torch.cuda.get_device_capability(0))) if torch.cuda.is_available() else "")
P
)
torch_ver=$("$PY" -c 'import torch;print(torch.__version__)')
cuda_rt=$("$PY" -c 'import torch;print(torch.version.cuda)')
py_ver=$("$PY" -c 'import sys;print(sys.version.split()[0])')
nvcc_ver=$("$NVCC" --version 2>/dev/null | grep -oP 'release \K[0-9.]+' | head -1)
uv_ver=$(uv --version 2>/dev/null | awk '{print $2}')
# The remote copy is rsynced without .git, so the source identity is passed in
# from the (git) working tree that produced it; local git is only a fallback.
commit="${GIT_COMMIT:-$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null)}"
branch="${GIT_BRANCH:-$(git -C "$SRC_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null)}"
dirty="${DIRTY_PATCH_SHA:-$(git -C "$SRC_DIR" diff --binary 2>/dev/null | sha256sum | awk '{print $1}')}"
n_dirty="${DIRTY_FILES:-$(git -C "$SRC_DIR" status --porcelain 2>/dev/null | wc -l)}"
dirty_json=${n_dirty:-null}
case "$dirty_json" in (*[!0-9]*) dirty_json=null;; esac
so_path=$("$PY" - <<'P'
try:
    import vllm._C as c
    print(c.__file__)
except Exception:
    print("")
P
)
if [ -n "$so_path" ] && [ -f "$so_path" ]; then
  so_sha=$(sha256sum "$so_path" | awk '{print $1}')
  so_size=$(stat -c %s "$so_path")
else
  so_sha=""; so_size=""
fi
archs="${COMPILED_ARCHS:-$(grep -ho "compute_[0-9]*" "$SRC_DIR/build/build.ninja" 2>/dev/null | sort -u | tr '\n' ' ')}"
model_cfg="$HOME/pspkv-osdi/models/Qwen3-1.7B/config.json"
model_sha=$(sha256sum "$model_cfg" 2>/dev/null | awk '{print $1}')

cat > "$OUT_DIR/environment.json" <<JSON
{
  "captured_at": "$(date -Iseconds)",
  "hostname": "$(hostname)",
  "gpu": {"name": $(printf '%s' "$gpu_name" | json_escape), "memory_total": $(printf '%s' "$gpu_mem" | json_escape), "driver": $(printf '%s' "$driver" | json_escape), "compute_capability": $(printf '%s' "$cap" | json_escape)},
  "toolchain": {"nvcc": $(printf '%s' "$nvcc_ver" | json_escape), "cuda_runtime": $(printf '%s' "$cuda_rt" | json_escape), "cuda_home": "$HOME/pspkv-osdi/cuda-12.8", "compiled_archs": $(printf '%s' "$archs" | json_escape)},
  "python": {"version": $(printf '%s' "$py_ver" | json_escape), "managed_by_uv": true, "uv": $(printf '%s' "$uv_ver" | json_escape), "torch": $(printf '%s' "$torch_ver" | json_escape)},
  "source": {"dir": "$SRC_DIR", "branch": $(printf '%s' "$branch" | json_escape), "commit": "$commit", "dirty_patch_sha256": "$dirty", "dirty_files": $dirty_json},
  "extension": {"path": $(printf '%s' "$so_path" | json_escape), "sha256": "$so_sha", "bytes": "${so_size:-0}"},
  "model": {"id": "Qwen/Qwen3-1.7B", "dir": "$(dirname "$model_cfg")", "config_sha256": "$model_sha"},
  "deps": {"cutlass": "v4.4.2 (tarball)", "vllm_flash_attn": "f5bc33cfc02c744d24a2e9d50e6db656de40611c (tarball)"}
}
JSON
echo "wrote $OUT_DIR/environment.json"
"$PY" -c "import json;d=json.load(open('$OUT_DIR/environment.json'));print(json.dumps(d,indent=1)[:1200])"

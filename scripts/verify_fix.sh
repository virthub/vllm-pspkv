#!/bin/bash
# Post-fix verification on eco4. Run from /root/workspace/vllm-pspkv.
#
# Checks:
#   1. the three regressions (each fails on the unfixed tree),
#   2. the full psp_kv kernel + backend test files,
#   3. engine token equality (packed vs unpacked, 8 greedy tokens),
#   4. decode-row bit-exactness at ctx=206 (max_tokens=2, so both engines
#      process the same first decode token and the comparison is not
#      confounded by token divergence),
#   5. the offline kernel repro on the engine's own packed/unpacked caches.
set -eo pipefail
cd /root/workspace/vllm-pspkv
PY=.venv34/bin/python

echo "=== 1. regressions ==="
$PY -m pytest --noconftest -q \
  tests/kernels/attention/test_psp_kv_kernels.py::test_mixed_decode_fixed_mode_row0_fp4_regression \
  tests/kernels/attention/test_psp_kv_kernels.py::test_mixed_decode_all_fp8_per_group_scales \
  tests/v1/attention/test_psp_kv_backend_cpu.py::test_decode_passes_per_layer_block_offsets \
  2>&1 | tail -4

echo "=== 2. full psp_kv kernel + backend test files ==="
$PY -m pytest --noconftest -q tests/kernels/attention/test_psp_kv_kernels.py 2>&1 | tail -3
$PY -m pytest --noconftest -q tests/v1/attention/test_psp_kv_backend_cpu.py 2>&1 | tail -3

echo "=== 3. engine tokens (greedy, 8 tokens) ==="
MAXTOK=8 PACK=1 $PY scripts/pyref.py /root/workspace/verify-packed.log \
  > /root/workspace/verify-packed.log 2>&1
MAXTOK=8 PACK=0 $PY scripts/pyref.py /root/workspace/verify-unpacked.log \
  > /root/workspace/verify-unpacked.log 2>&1
PTOK=$(grep -m1 "^TOKENS:" /root/workspace/verify-packed.log)
UTOK=$(grep -m1 "^TOKENS:" /root/workspace/verify-unpacked.log)
echo "packed   $PTOK"
echo "unpacked $UTOK"
[ "$PTOK" = "$UTOK" ] && echo "TOKENS_MATCH: yes" || { echo "TOKENS_MATCH: NO"; exit 1; }

echo "=== 4. decode rows at ctx=206 (max_tokens=2) ==="
MAXTOK=2 PACK=1 $PY scripts/pyref.py /root/workspace/verify2-packed.log \
  > /root/workspace/verify2-packed.log 2>&1
MAXTOK=2 PACK=0 $PY scripts/pyref.py /root/workspace/verify2-unpacked.log \
  > /root/workspace/verify2-unpacked.log 2>&1
$PY - <<'PYEOF'
import torch
p = torch.load("/tmp/ref_l0_packed.pt", map_location="cpu", weights_only=False)
u = torch.load("/tmp/ref_l0_unpacked.pt", map_location="cpu", weights_only=False)
# Only rows the decode actually writes: the prompt (0..ctx-2) plus the single
# decode slot this run writes (row ctx-1). The refs hold one extra trailing
# slot, which max_tokens=2 never fills and therefore still contains warm-up
# garbage that differs across runs.
n = int(p["ctx"])
worst = 0.0
bad = []
for li in range(len(p["K_all"])):
    dk = (p["K_all"][li][:n] - u["K_all"][li][:n]).abs().max().item()
    dv = (p["V_all"][li][:n] - u["V_all"][li][:n]).abs().max().item()
    worst = max(worst, dk, dv)
    if max(dk, dv) > 1e-6:
        bad.append((li, dk, dv))
print(f"ROWS_COMPARED: {len(p['K_all'])} layers x {n} rows (prompt + first decode slot)")
print(f"ROW_MAXDIFF: {worst:.6f}")
print("ROW_MISMATCH_LAYERS:", bad if bad else "none")
raise SystemExit(1 if bad else 0)
PYEOF

echo "=== 5. offline kernel repro on the engine's caches ==="
for L in 0 1 25; do
  echo "--- layer $L ---"
  $PY scripts/pyrepro.py "$L" 2>&1 | tail -2
done
echo "=== DONE ==="

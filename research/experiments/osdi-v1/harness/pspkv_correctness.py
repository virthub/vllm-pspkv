#!/usr/bin/env python
"""E02--E04 correctness harness for the PSP-KV CUDA (decode) path.

Every check is independent and reports PASS/FAIL/ERROR with the numbers that
justify the verdict.  Nothing here measures performance.

Checks
------
E02.dequant_basic    psp_dequantize_kv vs pure-PyTorch reference (basic layout)
E02.scatter_basic    quantize_and_scatter_kv write path vs reference packing
E02.dequant_enhanced enhanced layout (transposed V) dequant vs reference
E03.attn_basic       psp_attention_basic vs reference_paged_attention
E03.attn_enhanced    psp_attention_enhanced vs reference (mixed precision)
E03.mutation         corrupting compressed bytes must change the output
E04.boundaries       context lengths across 16/128/256 block boundaries
E04.recycle          a physical block rewritten under a new precision

Usage:  python pspkv_correctness.py --json /path/report.json [--device cuda]
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import torch

def _repo_root() -> Path:
    """Locate the vLLM checkout: env override, local layout, then remote layout."""
    import os
    cands = []
    if os.environ.get("PSPKV_SRC"):
        cands.append(Path(os.environ["PSPKV_SRC"]))
    cands.append(Path(__file__).resolve().parents[4])
    cands.append(Path.home() / "pspkv-osdi" / "src")
    for c in cands:
        if (c / "tests" / "v1" / "attention" / "psp_kv_reference.py").exists():
            return c
    raise SystemExit(f"cannot locate vLLM checkout (tried {cands})")


REPO = _repo_root()
sys.path.insert(0, str(REPO / "tests" / "v1" / "attention"))
import psp_kv_reference as ref  # noqa: E402

OPS = None


def get_ops(device):
    global OPS
    if OPS is None:
        # Import the extension module itself: `import vllm` is lazy and does not
        # load _C, which is where the TORCH_LIBRARY(psp_kv) block lives.
        import vllm._C  # noqa: F401

        OPS = torch.ops.psp_kv
    return OPS


RECORDS = []


def record(check, status, **kw):
    rec = {"check": check, "status": status}
    rec.update({k: _to_jsonable(v) for k, v in kw.items()})
    RECORDS.append(rec)
    print(json.dumps(rec, sort_keys=True))
    return rec


def _to_jsonable(v):
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, list):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _to_jsonable(x) for k, x in v.items()}
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().tolist()
    return str(v)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def make_kv(nblocks, kv_heads, block_size, head_size, dtype, device, gen, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    k = torch.randn(nblocks, kv_heads, block_size, head_size, device=device, generator=g)
    v = torch.randn_like(k)
    return k.to(dtype), v.to(dtype)


def uniform_table(nblocks, fmt, device):
    return torch.full((nblocks,), fmt, dtype=torch.uint8, device=device)


def mixed_table(nblocks, device, seed=1):
    """Deterministic mixed precision: cycles 0,1,2,3 (lossless/e4m3/e5m2/fp4)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    vals = torch.randint(0, 4, (nblocks,), generator=g, dtype=torch.uint8)
    vals[0] = 0  # at least one lossless block
    return vals.to(device)


def rel_err(a, b):
    a = a.float()
    b = b.float()
    denom = b.abs().max().clamp_min(1e-6)
    return float(((a - b).abs().max() / denom).item())


def dequant_ref(kb, vb, offs, pt, scale_table, nblocks, kv_heads, block_size,
                head_size, dtype, device, gen):
    """Reference dequant for a given format generation (V transposed for gen 1/2)."""
    k_out = torch.empty(nblocks, kv_heads, block_size, head_size,
                        dtype=dtype, device=device)
    v_out = torch.empty_like(k_out)
    scalar_size = 2 if dtype in (torch.float16, torch.bfloat16) else 1
    for b in range(nblocks):
        fmt = int(pt[b].item())
        per_head = ref._bytes_per_head(fmt, block_size, head_size, scalar_size)
        bb = per_head * kv_heads
        off = int(offs[b].item())
        s = scale_table[b].float()[:, None, None] if (gen != 0 and fmt != 0) else 1.0
        k_out[b] = ref._dequant_elements(kb[off:off + bb], fmt, dtype,
                                         (kv_heads, block_size, head_size), 1.0) * s
        if gen in (0, 3):
            v = ref._dequant_elements(vb[off:off + bb], fmt, dtype,
                                      (kv_heads, block_size, head_size), 1.0)
        else:
            v = ref._dequant_elements(vb[off:off + bb], fmt, dtype,
                                      (kv_heads, head_size, block_size), 1.0)
            v = v.transpose(1, 2)
        v_out[b] = v * s
    return k_out, v_out


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------
NBLOCKS = 8
KV_HEADS = 2
BLOCK = 16
FORMAT_GEN = int(os.environ.get("PSPKV_FORMAT", "0"))
HEAD_DIM = 128


def check_dequant(dtype, gen, device):
    if gen != 0:
        return record("E02.dequant_enhanced", "UNSUPPORTED",
                      note="psp_dequantize_kv has no layout flag and assumes the "
                           "token-major (basic) V layout; enhanced V is transposed "
                           "and is exercised through E03.attn_enhanced instead")
    ops = get_ops(device)
    pt = mixed_table(NBLOCKS, device)
    k, v = make_kv(NBLOCKS, KV_HEADS, BLOCK, HEAD_DIM, dtype, device, gen)
    kb, vb, offs = ref.pack_kv_cache(k, v, gen, pt, dtype)
    scale_table = torch.ones(NBLOCKS, KV_HEADS, dtype=torch.float32, device=device)
    k_out = torch.empty(NBLOCKS, KV_HEADS, BLOCK, HEAD_DIM, dtype=dtype, device=device)
    v_out = torch.empty_like(k_out)
    ops.psp_dequantize_kv(kb, vb, offs, pt, scale_table, NBLOCKS, KV_HEADS,
                          BLOCK, HEAD_DIM, k_out, v_out)
    k_ref, v_ref = dequant_ref(kb, vb, offs, pt, scale_table, NBLOCKS, KV_HEADS,
                               BLOCK, HEAD_DIM, dtype, device, gen)
    ek, ev = rel_err(k_out, k_ref), rel_err(v_out, v_ref)
    status = "PASS" if max(ek, ev) <= 2e-3 else "FAIL"
    return record(f"E02.dequant_{'basic' if gen == 0 else 'enhanced'}", status,
                  dtype=str(dtype).split(".")[-1], rel_err_k=ek, rel_err_v=ev,
                  formats=[int(x) for x in pt.cpu()])


def check_scatter(dtype, device):
    """Write path: quantize_and_scatter_kv, then read back with the dequant op."""
    ops = get_ops(device)
    num_blocks = 6
    tokens = num_blocks * BLOCK
    pt = uniform_table(num_blocks, 0, device)  # lossless keeps arithmetic exact
    g = torch.Generator(device=device).manual_seed(3)
    scratch = torch.randn(tokens, 2, KV_HEADS, HEAD_DIM, device=device,
                          generator=g).to(dtype)
    slot_mapping = torch.arange(tokens, dtype=torch.int64, device=device)

    # byte layout for precision table (unit scale reference kernel)
    scalar = 2 if dtype in (torch.float16, torch.bfloat16) else 1
    per_head = BLOCK * HEAD_DIM * scalar
    offsets = torch.arange(num_blocks, dtype=torch.int32, device=device) * (per_head * KV_HEADS)
    total = int(offsets[-1]) + per_head * KV_HEADS
    k_cache = torch.zeros(total, dtype=torch.uint8, device=device)
    v_cache = torch.zeros_like(k_cache)
    scale_table = torch.zeros(num_blocks, KV_HEADS, dtype=torch.float32, device=device)

    block_tables = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        num_blocks, 1)
    ops.quantize_and_scatter_kv(scratch, k_cache, v_cache, block_tables,
                                slot_mapping, pt, offsets, scale_table, tokens,
                                FORMAT_GEN)
    k_bt = scratch[:, 0].reshape(num_blocks, BLOCK, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    v_bt = scratch[:, 1].reshape(num_blocks, BLOCK, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
    kb, vb, offs_ref = ref.pack_kv_cache(k_bt.contiguous(), v_bt.contiguous(), 0, pt, dtype)
    ek = rel_err(k_cache, kb)
    ev = rel_err(v_cache, vb)
    eoff = rel_err(offsets, offs_ref)
    status = "PASS" if max(ek, ev, eoff) == 0.0 else "FAIL"
    return record("E02.scatter_basic", status, byte_rel_err_k=ek,
                  byte_rel_err_v=ev, offset_rel_err=eoff)


def _run_attention(gen, dtype, pt, k, v, ctx_lens, device, block_table=None,
                   mutate=None):
    ops = get_ops(device)
    kb, vb, offs = ref.pack_kv_cache(k, v, gen, pt, dtype)
    if mutate is not None:
        kb = kb.clone()
        kb[mutate[0]] = mutate[1]
    scale_table = torch.ones(len(pt), KV_HEADS, dtype=torch.float32, device=device)
    n_seqs = len(ctx_lens)
    max_blocks = (max(ctx_lens) + BLOCK - 1) // BLOCK
    if block_table is None:
        block_table = torch.arange(max_blocks, dtype=torch.int32,
                                   device=device).repeat(n_seqs, 1)
    q = torch.randn(n_seqs, 4 * KV_HEADS, HEAD_DIM, device=device,
                    generator=torch.Generator(device=device).manual_seed(7)).to(dtype)
    out = torch.empty(n_seqs, 4 * KV_HEADS, HEAD_DIM, dtype=dtype, device=device)
    table = torch.tensor(ctx_lens, dtype=torch.int32, device=device)
    scale = 1.0 / (HEAD_DIM ** 0.5)
    if gen == 0:
        k_stage = torch.empty(len(pt), KV_HEADS, BLOCK, HEAD_DIM, dtype=dtype, device=device)
        v_stage = torch.empty_like(k_stage)
        ops.psp_dequantize_kv(kb, vb, offs, pt, scale_table, len(pt), KV_HEADS,
                              BLOCK, HEAD_DIM, k_stage, v_stage)
        ops.psp_attention_uniform(q, k_stage, v_stage, block_table, table, scale,
                                  KV_HEADS, HEAD_DIM, out)
    else:
        ops.psp_attention_enhanced(q, kb, vb, block_table, table, pt, offs,
                                   scale_table, scale, KV_HEADS, HEAD_DIM,
                                   0, False, 0, 1, 1, False, False, out)
    expect = ref.reference_paged_attention(q, kb, vb, block_table, table, gen, pt,
                                           scale_table, offs, KV_HEADS, BLOCK, scale)
    return out, expect, kb, vb, offs


def check_attention(gen, dtype, device, mixed):
    pt = mixed_table(NBLOCKS, device) if mixed else uniform_table(NBLOCKS, 1, device)
    k, v = make_kv(NBLOCKS, KV_HEADS, BLOCK, HEAD_DIM, dtype, device, gen)
    ctx = [16 * NBLOCKS] * 2
    out, expect, *_ = _run_attention(gen, dtype, pt, k, v, ctx, device)
    err = rel_err(out, expect)
    status = "PASS" if err <= 5e-3 else "FAIL"
    return record(f"E03.attn_{'basic' if gen == 0 else 'enhanced'}", status,
                  mixed=mixed, dtype=str(dtype).split(".")[-1], rel_err=err,
                  formats=[int(x) for x in pt.cpu()])


def check_mutation(dtype, device):
    """If the output does not move when the compressed bytes are corrupted, the
    kernel is not actually reading the compressed history."""
    pt = uniform_table(4, 1, device)
    k, v = make_kv(4, KV_HEADS, BLOCK, HEAD_DIM, dtype, device, 1)
    ctx = [64]
    base, _, kb, _, _ = _run_attention(1, dtype, pt, k, v, ctx, device)
    mut = (7 * 1024 + 13, torch.tensor(0x38, dtype=torch.uint8, device=device))
    after, expect, *_ = _run_attention(1, dtype, pt, k, v, ctx, device, mutate=mut)
    finite = bool(torch.isfinite(after).all().item())
    delta = float((after.float() - base.float()).abs().max().item())
    status = "PASS" if (finite and delta > 1e-3) else "FAIL"
    return record("E03.mutation", status, max_abs_delta=delta, finite=finite,
                  note="output must change when compressed bytes change")


def check_boundaries(dtype, device):
    gen = 1
    nblocks = 20
    pt = mixed_table(nblocks, device)
    k, v = make_kv(nblocks, KV_HEADS, BLOCK, HEAD_DIM, dtype, device, gen)
    ctxs = [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257]
    max_blocks = (max(ctxs) + BLOCK - 1) // BLOCK
    bt = torch.arange(max_blocks, dtype=torch.int32, device=device).repeat(len(ctxs), 1)
    out, expect, *_ = _run_attention(gen, dtype, pt, k, v, ctxs, device, block_table=bt)
    err = rel_err(out, expect)
    status = "PASS" if err <= 5e-3 else "FAIL"
    return record("E04.boundaries", status, n_contexts=len(ctxs), rel_err=err,
                  ctx_lens=ctxs)


def check_recycle(dtype, device):
    """Overwrite one physical block with new content under a new precision."""
    ops = get_ops(device)
    nblocks = 4
    pt = mixed_table(nblocks, device)
    k, v = make_kv(nblocks, KV_HEADS, BLOCK, HEAD_DIM, dtype, device, 1)
    ctx = [32]
    first, expect1, *_ = _run_attention(1, dtype, pt, k, v, ctx, device)
    # new content + new precision for block 1
    k2 = k.clone()
    v2 = v.clone()
    g = torch.Generator(device=device).manual_seed(11)
    k2[1] = torch.randn(KV_HEADS, BLOCK, HEAD_DIM, device=device, generator=g).to(dtype) * 0.5
    v2[1] = torch.randn(KV_HEADS, BLOCK, HEAD_DIM, device=device, generator=g).to(dtype) * 0.5
    pt2 = pt.clone()
    pt2[1] = 3
    second, expect2, *_ = _run_attention(1, dtype, pt2, k2, v2, ctx, device)
    err = rel_err(second, expect2)
    changed = rel_err(second, first)
    status = "PASS" if (err <= 5e-3 and changed > 1e-3) else "FAIL"
    return record("E04.recycle", status, rel_err_vs_ref=err,
                  rel_change_vs_previous=changed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    print(json.dumps({
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
    }))
    get_ops(device)

    checks = []
    for dtype in (torch.float16, torch.bfloat16):
        checks.append(lambda d=dtype: check_dequant(d, 0, device))
        checks.append(lambda d=dtype: check_dequant(d, 1, device))
    checks.append(lambda: check_scatter(torch.bfloat16, device))
    checks.append(lambda: check_attention(0, torch.float16, device, mixed=False))
    checks.append(lambda: check_attention(1, torch.float16, device, mixed=False))
    checks.append(lambda: check_attention(1, torch.bfloat16, device, mixed=True))
    checks.append(lambda: check_mutation(torch.float16, device))
    checks.append(lambda: check_boundaries(torch.float16, device))
    checks.append(lambda: check_recycle(torch.float16, device))

    for fn in checks:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            record(getattr(fn, "__name__", "check"), "ERROR",
                   exception=f"{type(exc).__name__}: {exc}",
                   traceback=traceback.format_exc().splitlines()[-6:])

    summary = {
        "total": len(RECORDS),
        "pass": sum(1 for r in RECORDS if r["status"] == "PASS"),
        "fail": sum(1 for r in RECORDS if r["status"] == "FAIL"),
        "error": sum(1 for r in RECORDS if r["status"] == "ERROR"),
        "records": RECORDS,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("total", "pass", "fail", "error")}))
    return 0 if summary["fail"] == 0 and summary["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

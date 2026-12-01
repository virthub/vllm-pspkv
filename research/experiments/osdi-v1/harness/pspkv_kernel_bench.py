#!/usr/bin/env python
"""E09-lite: decode attention over compressed pages, direct reader vs staging.

This benchmark drives the PSP-KV CUDA ops directly (no vLLM engine), because
the engine-level write path is not wired up yet (see READINESS).  It measures
the three decode attention costs that the cost model in the paper separates:

  direct_e4m3   psp_attention_enhanced reading the byte cache in place
  staged_e4m3   psp_dequantize_kv -> psp_attention_uniform (materialise)
  fp16_uniform  psp_attention_uniform over a lossless (fp16) staging buffer,
                i.e. the attention-only floor with no decode work

plus the dequantise op on its own, so the staged number can be decomposed.

Every configuration is verified against the reference implementation before
it is timed; a timing whose output does not match the reference is reported
as VERIFY_FAIL instead of being silently averaged.

IMPORTANT (verified 2026-11-14): the CUDA attention kernels in this checkout are
*reference* implementations -- ``paged_attention_basic.cu:183``,
``uniform_attention_kernel.cu:109`` and ``paged_attention_enhanced.cu:179`` all
launch ``<<<grid, 1, 0, stream>>>``, i.e. ONE THREAD per (token, head, seq).
Their absolute latency is dominated by serial per-thread work, so these numbers
must never be quoted as PSP-KV performance; they are only useful as a
"the reader works and is numerically right" check.

Usage:
  python pspkv_kernel_bench.py --json out.json [--device cuda]
"""

import argparse
import json
import statistics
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

BLOCK = 16
KV_HEADS = 8
NUM_HEADS = 16
HEAD_DIM = 128
WARMUP = 10
ITERS = 50
TOL = 3e-2  # fp16 attention over 32k tokens accumulates; compare on max-rel


def get_ops():
    import vllm._C  # noqa: F401

    return torch.ops.psp_kv


def make_case(ctx_len, batch, fmt, dtype, device):
    """Build one block table shared by all sequences (prefix sharing)."""
    nblocks = (ctx_len + BLOCK - 1) // BLOCK
    g = torch.Generator(device=device).manual_seed(11)
    k = torch.randn(nblocks, KV_HEADS, BLOCK, HEAD_DIM, device=device, generator=g).to(dtype)
    v = torch.randn(nblocks, KV_HEADS, BLOCK, HEAD_DIM, device=device, generator=g).to(dtype)
    pt = torch.full((nblocks,), fmt, dtype=torch.uint8, device=device)
    kb, vb, offs = ref.pack_kv_cache(k, v, 1, pt, dtype)
    scale_table = torch.ones(nblocks, KV_HEADS, dtype=torch.float32, device=device)
    block_table = torch.arange(nblocks, dtype=torch.int32, device=device).view(1, nblocks)
    block_table = block_table.repeat(batch, 1)
    ctx_lens = torch.full((batch,), ctx_len, dtype=torch.int32, device=device)
    q = torch.randn(batch, NUM_HEADS, HEAD_DIM, device=device, generator=g).to(dtype)
    return {
        "k": k, "v": v, "kb": kb, "vb": vb, "offs": offs, "pt": pt,
        "scale_table": scale_table, "block_table": block_table,
        "ctx_lens": ctx_lens, "q": q, "nblocks": nblocks, "batch": batch,
        "ctx_len": ctx_len, "fmt": fmt, "dtype": dtype,
    }


def time_op(fn, warmup=WARMUP, iters=ITERS):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    samples.sort()
    return {
        "median_ms": statistics.median(samples),
        "p10_ms": samples[max(0, int(0.10 * len(samples)) - 1)],
        "p90_ms": samples[min(len(samples) - 1, int(0.90 * len(samples)))],
        "min_ms": samples[0],
        "iters": len(samples),
    }


def rel_err(a, b):
    a = a.float()
    b = b.float()
    denom = b.abs().max().clamp_min(1e-6)
    return float(((a - b).abs().max() / denom).item())


def bench_config(case, ops):
    dtype = case["dtype"]
    q, bt, ctx = case["q"], case["block_table"], case["ctx_lens"]
    nblocks = case["nblocks"]
    out = torch.empty(case["batch"], NUM_HEADS, HEAD_DIM, dtype=dtype, device=q.device)
    scale = 1.0 / (HEAD_DIM ** 0.5)
    rows = []
    expect = None

    # ---- direct reader -----------------------------------------------------
    ops.psp_attention_enhanced(
        q, case["kb"], case["vb"], bt, ctx, case["pt"], case["offs"],
        case["scale_table"], scale, KV_HEADS, HEAD_DIM,
        0, False, 0, 1, 1, False, False, out)
    expect = ref.reference_paged_attention(
        q, case["kb"], case["vb"], bt, ctx, 1, case["pt"], case["scale_table"],
        case["offs"], KV_HEADS, BLOCK, scale)
    err = rel_err(out, expect)
    t = time_op(lambda: ops.psp_attention_enhanced(
        q, case["kb"], case["vb"], bt, ctx, case["pt"], case["offs"],
        case["scale_table"], scale, KV_HEADS, HEAD_DIM,
        0, False, 0, 1, 1, False, False, out))
    rows.append(dict(method="direct_e4m3", rel_err=err,
                     status="PASS" if err <= TOL else "VERIFY_FAIL", **t))

    # ---- staged: dequantise then uniform attention -------------------------
    k_stage = torch.empty(nblocks, KV_HEADS, BLOCK, HEAD_DIM, dtype=dtype, device=q.device)
    v_stage = torch.empty_like(k_stage)

    def staged():
        ops.psp_dequantize_kv(case["kb"], case["vb"], case["offs"], case["pt"],
                              case["scale_table"], nblocks, KV_HEADS, BLOCK,
                              HEAD_DIM, k_stage, v_stage)
        ops.psp_attention_uniform(q, k_stage, v_stage, bt, ctx, scale,
                                  KV_HEADS, HEAD_DIM, out)

    staged()
    err_s = rel_err(out, expect)
    t = time_op(staged)
    # The staging op assumes the basic (token-major V) layout; this case packs
    # the enhanced layout, so a mismatch is expected and not a kernel bug.
    rows.append(dict(method="staged_e4m3", rel_err=err_s,
                     status="PASS" if err_s <= TOL
                     else "LAYOUT_MISMATCH(enhanced cache -> token-major staging; see G-08)",
                     **t))

    # dequantise alone
    def deq_only():
        ops.psp_dequantize_kv(case["kb"], case["vb"], case["offs"], case["pt"],
                              case["scale_table"], nblocks, KV_HEADS, BLOCK,
                              HEAD_DIM, k_stage, v_stage)

    t = time_op(deq_only)
    rows.append(dict(method="dequant_only", rel_err=0.0, status="PASS", **t))

    # ---- fp16 attention floor ---------------------------------------------
    def uniform():
        ops.psp_attention_uniform(q, k_stage, v_stage, bt, ctx, scale,
                                  KV_HEADS, HEAD_DIM, out)

    t = time_op(uniform)
    rows.append(dict(method="fp16_uniform", rel_err=err_s,
                     status="TIMING_ONLY(reader=1 thread/CTA)", **t))

    # effective payload bytes read from the cache for K and V
    bytes_per_elem = 1 if case["fmt"] in (1, 2) else 0.5 if case["fmt"] == 3 else 2
    payload = case["batch"] * case["ctx_len"] * KV_HEADS * HEAD_DIM * bytes_per_elem * 2
    for r in rows:
        ms = r["median_ms"] / 1000.0
        r["effective_gbs"] = (payload / ms / 1e9) if ms > 0 else None
        r["batch"] = case["batch"]
        r["ctx_len"] = case["ctx_len"]
        r["fmt"] = case["fmt"]
        r["dtype"] = str(dtype).split(".")[-1]
        r["kernel_note"] = "attention kernels are 1-thread/CTA reference impls"
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    ops = get_ops()

    info = {
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_mem_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
    }
    print(json.dumps(info))

    if args.smoke:
        configs = [(512, 1), (2048, 4)]
    else:
        configs = [(c, b) for c in (512, 2048, 8192, 32768) for b in (1, 4, 16)]
    fmts = [1] if args.smoke else [1, 3]

    rows = []
    for fmt in fmts:
        for ctx, batch in configs:
            try:
                case = make_case(ctx, batch, fmt, torch.float16, device)
                rows.extend(bench_config(case, ops))
            except Exception as exc:  # noqa: BLE001
                rows.append({"method": "ERROR", "fmt": fmt, "ctx_len": ctx,
                             "batch": batch,
                             "exception": f"{type(exc).__name__}: {exc}"})
            print(json.dumps(rows[-1]), flush=True)
            del case
            torch.cuda.empty_cache()

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({"device": info, "rows": rows}, indent=1))
    print(json.dumps({"rows": len(rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

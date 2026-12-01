# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Attribute decode time inside the FP32 Cube kernel to its sections.

The kernel can be built with ``-DPSPKV_CUBE_PROFILE=1`` (the in-tree switch is
``PSPKV_CUBE_PROFILE``), in which case every (seq, kv head, split) job writes
eight cycle counters right after the split partials:

    0 KV decode (MTE2 + half/float -> fp32 staging)
    1 QK matmul (Cube) + copy of the scores tile into UB
    2 softmax (VEC: scale, exp, reductions) + probability DMA
    3 PV matmul (Cube) + accumulation
    4 total job cycles
    5 processed pages
    6 KV prefetch cycles
    7 wait for the value tile produced by the sibling sub-block

The script builds synthetic Qwen2.5-1.5B-shaped tensors (12 query heads over 2
KV heads, head_dim 128), runs the operator, and reports the section shares plus
the critical-path cycle count per core.  Run it inside the vLLM-Ascend image
with the profiling library built from
``ascend/native/build.py --source pspkv_fp32_cube_prof.asc --link-tiling``.
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

PARTIALS_BYTES = 96 * 1024 * 1024
HEAD_DIM = 128


def make_tensors(batch, heads, kv_heads, capacity, length, dtype, device):
    torch.manual_seed(20261110)
    lengths = torch.full((batch,), length, dtype=torch.int32, device=device)
    query = torch.randn(batch, heads, HEAD_DIM, device=device) * 0.5
    keys = (torch.randn(batch, kv_heads, capacity, HEAD_DIM, device=device) * 0.5).to(
        dtype
    )
    values = (torch.randn(batch, kv_heads, capacity, HEAD_DIM, device=device) * 0.5).to(
        dtype
    )
    out = torch.empty(batch, heads, HEAD_DIM, dtype=torch.float32, device=device)
    return query, keys, values, lengths, out


def workspace_floats(batch, heads, kv_heads, splits):
    # Producer jobs are (seq, kv head, split); the partials carry one row per
    # query head, so the stats block starts past batch * heads * splits rows.
    rows = batch * heads * splits
    stats = batch * kv_heads * splits * 16  # eight uint64 counters per job
    return max(128 * 1024 * 1024 // 4, PARTIALS_BYTES // 4 + rows * 144 + stats)


def read_stats(workspace, jobs, rows):
    offset = PARTIALS_BYTES // 4 + rows * 144
    block = workspace[offset : offset + jobs * 16].cpu().numpy().tobytes()
    return np.frombuffer(block, dtype=np.uint64).reshape(jobs, 8)


def run_case(args, operator, dtype):
    batch, heads, kv_heads = args.batch, args.heads, args.kv_heads
    jobs = batch * kv_heads * args.splits
    cores = min(20, jobs)
    query, keys, values, lengths, out = make_tensors(
        batch, heads, kv_heads, args.capacity, args.length, dtype, "npu"
    )
    workspace = torch.empty(
        workspace_floats(batch, heads, kv_heads, args.splits),
        dtype=torch.float32,
        device="npu",
    )
    scale = 1.0 / math.sqrt(HEAD_DIM)
    call = lambda: operator(  # noqa: E731
        query, keys, values, lengths, out, workspace, args.splits, scale
    )
    for _ in range(args.warmup):
        call()
    torch.npu.synchronize()
    timings = []
    for _ in range(args.rounds):
        torch.npu.synchronize()
        start = time.perf_counter()
        call()
        torch.npu.synchronize()
        timings.append((time.perf_counter() - start) * 1e6)
    stats = read_stats(workspace, jobs, batch * heads * args.splits)
    names = ["decode", "qk", "softmax", "pv", "total", "pages", "prefetch", "wait"]
    columns = {name: stats[:, i].astype(np.float64) for i, name in enumerate(names)}
    busy = columns["pages"] > 0
    section_sum = {name: float(columns[name][busy].sum()) for name in names[:4]}
    section_sum["wait"] = float(columns["wait"][busy].sum())
    section_sum["prefetch"] = float(columns["prefetch"][busy].sum())
    total = sum(section_sum[name] for name in ("decode", "qk", "softmax", "pv")) or 1.0
    shares = {name: value / total * 100.0 for name, value in section_sum.items()}
    per_core = np.zeros(cores)
    for job in range(jobs):
        per_core[job % cores] += columns["total"][job]
    critical = float(per_core.max())
    wall_us = float(np.mean(timings))
    kernel_us = critical / args.counter_mhz
    record = {
        "dtype": "half" if dtype == torch.float16 else "float",
        "batch": batch,
        "splits": args.splits,
        "length": args.length,
        "jobs": jobs,
        "busy_jobs": int(busy.sum()),
        "pages": float(columns["pages"].sum()),
        "wall_us": wall_us,
        "critical_cycles": critical,
        "kernel_us": kernel_us,
        "launch_overhead_us": wall_us - kernel_us,
        "section_core_us": {
            name: value / args.counter_mhz for name, value in section_sum.items()
        },
        "section_cycles": section_sum,
        "shares_percent": shares,
    }
    print(
        f"{record['dtype']:5s} B{batch:<3d} splits={args.splits} len={args.length:<5d} "
        f"wall {wall_us / 1e3:8.3f} ms  decode {shares['decode']:5.1f}%  "
        f"qk {shares['qk']:5.1f}%  softmax {shares['softmax']:5.1f}%  "
        f"pv {shares['pv']:5.1f}%  wait {shares['wait']:5.1f}%  "
        f"prefetch {shares['prefetch']:5.1f}%  kernel {kernel_us:7.1f} us  "
        f"launch {record['launch_overhead_us']:6.1f} us"
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--batches", default="1,4,8,16")
    parser.add_argument("--lengths", default="512")
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument(
        "--counter-mhz",
        type=float,
        default=50.0,
        help="frequency of the 64-bit system cycle counter (50 MHz on 910B)",
    )
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output")
    args = parser.parse_args()

    torch.ops.load_library(args.library)
    operator = torch.ops.psp_kv_fp32_cube.attention
    records = []
    for batch in [int(value) for value in args.batches.split(",")]:
        for length in [int(value) for value in args.lengths.split(",")]:
            args.batch = batch
            args.length = length
            for dtype in (torch.float16, torch.float32):
                records.append(run_case(args, operator, dtype))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({"records": records}, handle, indent=2)
        print(json.dumps({"passed": True, "output": args.output}))


if __name__ == "__main__":
    main()

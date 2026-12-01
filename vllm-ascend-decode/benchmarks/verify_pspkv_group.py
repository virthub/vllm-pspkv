# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full grouped attention: shuffled pages, distinct scales, guards and replay."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture
from verify_pspkv_mixed import load_apis, reference, unpack


def one_case(
    api, group, mode, splits, optimizations=("group2_serial", "group2"), baseline="vscale_warm", bitwise=False
):
    torch.manual_seed(271127 + group)
    heads, lengths_cpu = 2, [1025, 647]
    counts = [(n + 127) // 128 for n in lengths_cpu]
    pages = sum(counts)
    order = torch.randperm(pages).tolist()
    mappings = [order[: counts[0]], order[counts[0] :]]
    table_cpu = torch.tensor([m + [-999] * (max(counts) - len(m)) for m in mappings], dtype=torch.int32)
    slots = torch.tensor(
        [mapping[t // 128] * 128 + t % 128 for n, mapping in zip(lengths_cpu, mappings) for t in range(n)],
        dtype=torch.int32,
        device="npu",
    )
    key = torch.randn(sum(lengths_cpu), heads, 128).half()
    value = torch.randn_like(key)
    key *= torch.linspace(0.1, 4, 128).half()[None, None, :]
    value *= torch.linspace(3, 0.2, 128).half()[None, None, :]
    if mode == "mixed":
        start = 0
        for n in lengths_cpu:
            for page in range(n // 128):
                if page % 2 == 0:
                    key[start + page * 128 : start + (page + 1) * 128].fill_(1)
                    value[start + page * 128 : start + (page + 1) * 128].fill_(0.5)
            start += n
    modes = {"fp16": api.PrecisionPolicy.FP16, "int8": api.PrecisionPolicy.INT8, "mixed": api.PrecisionPolicy.ADAPTIVE}
    policy = api.MixedPolicy(modes[mode], 1e-7)
    cache = api.make_mixed_cache(pages, heads, torch.device("npu:0"))
    cache.key.fill_(0x7E)
    cache.value.fill_(0x7E)
    status = torch.empty(slots.numel(), heads, 8, dtype=torch.int32, device="npu")
    api.mixed_write(key.npu(), value.npu(), slots, slots[slots % 128 == 127].contiguous(), cache, status, policy)
    assert not status.cpu().any()
    page_tokens = {m[t // 128]: min(128, n - t) for n, m in zip(lengths_cpu, mappings) for t in range(0, n, 128)}
    dense = unpack(cache, page_tokens)
    if mode == "mixed":
        codes = cache.formats[..., 0].cpu()
        assert codes.any() and not codes.all(), "Mixed-format fixture was not mixed"
    query = torch.randn(2, heads * group, 128).half()
    expected, lse = reference(query, table_cpu, lengths_cpu, dense, group)
    q, lengths, tables = query.npu(), torch.tensor(lengths_cpu, dtype=torch.int32).npu(), table_cpu.npu()
    records = []
    for q_budget, p_budget in ((1e-4, 1e-4), (0.0, 1e-4), (1e-4, 0.0), (0.0, 0.0)):
        for name in optimizations:
            print("GROUP_CHECK", group, mode, splits, name, q_budget, p_budget, flush=True)
            compute = api.MixedComputePolicy(True, q_budget, True, p_budget, 2, name)
            ws = api.make_mixed_cube_workspace(q, heads, splits, policy=compute, max_pages=tables.shape[1])
            run = partial(api.mixed_cube_decode, q, lengths, tables, cache, ws, compute)
            output = run().cpu()
            torch.testing.assert_close(output, expected, atol=0.004, rtol=0.03)
            torch.testing.assert_close(ws.decode.logsumexp[..., 0].cpu(), lse, atol=0.008, rtol=0.005)
            baseline_compute = api.MixedComputePolicy(True, q_budget, True, p_budget, 2, baseline)
            baseline_ws = api.make_mixed_cube_workspace(
                q, heads, splits, policy=baseline_compute, max_pages=tables.shape[1]
            )
            baseline_output = api.mixed_cube_decode(q, lengths, tables, cache, baseline_ws, baseline_compute).cpu()
            torch.testing.assert_close(
                output, baseline_output, atol=0 if bitwise else 0.004, rtol=0 if bitwise else 0.001
            )
            diagnostic = api.cube_diagnostics(ws)
            assert not diagnostic["budget_violation"] and not diagnostic["status_nonzero"]
            assert not ws.decode.status.cpu().any()
            if name.endswith("serial"):
                assert diagnostic["grouped_qk_joined"] == diagnostic["grouped_pv_joined"] == 0
            elif group <= 4 and mode == "int8" and splits in (1, 3):
                if name.startswith("group4") and group <= 2:
                    # Quad joins INT8 only: an exact-zero guard can route the
                    # whole group through serial FP16, which must stay legal.
                    if q_budget > 0:
                        assert diagnostic["grouped_qk_joined"] > 0
                    if p_budget > 0:
                        assert diagnostic["grouped_pv_joined"] > 0
                else:
                    assert diagnostic["grouped_qk_joined"] > 0 and diagnostic["grouped_pv_joined"] > 0
            graph = capture(run)
            for changed in (257, 129, 1, 0):
                lengths.fill_(changed)
                control = api.mixed_cube_decode(q, lengths, tables, cache, baseline_ws, baseline_compute).cpu()
                graph.replay()
                torch.npu.synchronize()
                torch.testing.assert_close(
                    ws.decode.output.cpu(), control, atol=0 if bitwise else 0.004, rtol=0 if bitwise else 0.001
                )
                assert not ws.decode.status.cpu().any()
            lengths.copy_(torch.tensor(lengths_cpu, dtype=torch.int32, device="npu"))
            torch.npu.synchronize()
            records.append(
                dict(
                    group=group,
                    mode=mode,
                    splits=splits,
                    optimization=name,
                    q_budget=q_budget,
                    p_budget=p_budget,
                    max_abs_old=float((output - baseline_output).abs().max()),
                    **diagnostic,
                )
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--optimizations", default="group2_serial,group2")
    parser.add_argument("--baseline", default="vscale_warm")
    parser.add_argument("--bitwise", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    _, api = load_apis(args.library)
    records = []
    for group in (2,) if args.quick else (1, 2, 4, 7, 8):
        for mode in ("fp16", "int8", "mixed"):
            for splits in (1, 3, 8):
                records.extend(
                    one_case(
                        api, group, mode, splits, tuple(args.optimizations.split(",")), args.baseline, args.bitwise
                    )
                )
                print("GROUP_VERIFIED", group, mode, splits, flush=True)
    args.output.write_text(json.dumps(dict(passed=True, checks=records), indent=2) + "\n")


if __name__ == "__main__":
    main()

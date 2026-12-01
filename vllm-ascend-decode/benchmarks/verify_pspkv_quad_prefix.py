# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NPU regression for ordered page maxima, rescaling, underflow and replay."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture
from verify_pspkv_mixed import load_apis, reference, unpack


def one_case(api, group, splits, names, tolerant=False):
    torch.manual_seed(291129 + group + splits)
    heads, pages = 2, 12
    levels = torch.tensor([0, 12, -4, 24, -36, 48, 8, 64, -80, 96, 4, 112])
    key = torch.zeros(pages, 128, heads, 128, dtype=torch.float16)
    key[..., 0] = levels[:, None, None] + torch.arange(128)[None, :, None] / 256
    key[..., 1] = torch.arange(pages)[:, None, None] / 16
    value = torch.sin(torch.arange(key.numel(), dtype=torch.float32) / 31).reshape_as(key).half()
    table_cpu = torch.randperm(pages, dtype=torch.int32).view(1, pages)
    slots = (table_cpu[0].long()[:, None] * 128 + torch.arange(128)).flatten().int().npu()
    cache = api.make_mixed_cache(pages, heads, torch.device("npu:0"))
    status = torch.empty(slots.numel(), heads, 8, dtype=torch.int32, device="npu")
    api.mixed_write(
        key.flatten(0, 1).npu(),
        value.flatten(0, 1).npu(),
        slots,
        slots[127::128].contiguous(),
        cache,
        status,
        api.MixedPolicy(api.PrecisionPolicy.INT8, 5e-5),
    )
    assert not status.cpu().any()
    assert (cache.formats[..., 0].cpu() == 1).all()
    dense = unpack(cache, {int(p): 128 for p in table_cpu.flatten()})
    query = torch.zeros(1, heads * group, 128, dtype=torch.float16)
    query[0, :, 0] = torch.tensor([1 if h % 2 == 0 else -1 for h in range(heads * group)]) * 128**0.5
    query[..., 1] = 0.125
    q, tables = query.npu(), table_cpu.npu()
    lengths = torch.tensor([pages * 128], dtype=torch.int32, device="npu")
    base_policy = api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, "group4_prefetch")
    baseline = api.make_mixed_cube_workspace(q, heads, splits, policy=base_policy, max_pages=pages)
    records = []
    for name in names:
        print("PREFIX_CHECK", group, splits, name, flush=True)
        policy = api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, name)
        ws = api.make_mixed_cube_workspace(q, heads, splits, policy=policy, max_pages=pages)
        run = partial(api.mixed_cube_decode, q, lengths, tables, cache, ws, policy)
        expected, expected_lse = reference(query, table_cpu, [pages * 128], dense, group)
        actual = run().cpu()
        torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.03)
        torch.testing.assert_close(ws.decode.logsumexp[..., 0].cpu(), expected_lse, atol=0.008, rtol=0.005)
        graph = capture(run)
        for length in (1536, 1425, 1024, 512, 129, 1, 0):
            for factor in (1.0, -1.0, 0.125):
                lengths.fill_(length)
                q.copy_((query * factor).npu())
                old = api.mixed_cube_decode(q, lengths, tables, cache, baseline, base_policy).cpu()
                old_lse = baseline.decode.logsumexp[..., 0].cpu()
                graph.replay()
                torch.npu.synchronize()
                torch.testing.assert_close(
                    ws.decode.output.cpu(), old, atol=0.004 if tolerant else 0, rtol=0.001 if tolerant else 0
                )
                torch.testing.assert_close(
                    ws.decode.logsumexp[..., 0].cpu(),
                    old_lse,
                    atol=0.008 if tolerant else 0,
                    rtol=0.0005 if tolerant else 0,
                )
                if tolerant and length:
                    ref, ref_lse = reference(query * factor, table_cpu, [length], dense, group)
                    torch.testing.assert_close(ws.decode.output.cpu(), ref, atol=0.004, rtol=0.03)
                    torch.testing.assert_close(ws.decode.logsumexp[..., 0].cpu(), ref_lse, atol=0.008, rtol=0.005)
                assert not ws.decode.status.cpu().any()
                diagnostics = api.cube_diagnostics(ws)
                assert not diagnostics["budget_violation"] and not diagnostics["status_nonzero"]
                records.append(dict(group=group, splits=splits, optimization=name, length=length, query_factor=factor))
        lengths.fill_(pages * 128)
        q.copy_(query.npu())
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--optimizations", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tolerant", action="store_true", help="Compare reassociated/alternative codecs against FP32 attention too"
    )
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    _, api = load_apis(args.library)
    records = []
    for group in (1, 2):
        for splits in (1, 3):
            records.extend(one_case(api, group, splits, args.optimizations.split(","), args.tolerant))
    args.output.write_text(json.dumps(dict(passed=True, cases=records), indent=2) + "\n")
    print("QUAD_PREFIX_VERIFIED", len(records), flush=True)


if __name__ == "__main__":
    main()

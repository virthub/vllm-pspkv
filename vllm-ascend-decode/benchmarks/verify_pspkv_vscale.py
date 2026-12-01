# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify direct V scale reads, relay independence and mutable graph replay."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture
from verify_pspkv_mixed import load_apis

RELAY_OFFSET = 20 * 92_224 + 20 * 32
RELAY_BYTES = 704
RELAY_VALUE_OFFSET = 192
VALUE_BYTES = 128 * 4


def one_case(api, splits, query_budget):
    torch.manual_seed(271127)
    heads, group, pages = 2, 2, 9
    mappings = ([6, 2, 7, 1], [4, 8, 3])
    lengths_cpu = [391, 257]
    slots = torch.tensor(
        [
            p * 128 + t
            for mapping, length in zip(mappings, lengths_cpu)
            for p, count in zip(mapping, [128] * (length // 128) + [length % 128])
            for t in range(count)
        ],
        dtype=torch.int32,
        device="npu",
    )
    closing = slots[(slots % 128) == 127].contiguous()
    key = torch.randn(sum(lengths_cpu), heads, 128, dtype=torch.float16, device="npu")
    value = torch.randn_like(key) * torch.linspace(0.25, 2.0, 128, device="npu").half()[None, None, :]
    cache = api.make_mixed_cache(pages, heads, key.device)
    cache.key.fill_(0x7E)
    cache.value.fill_(0x7E)
    policy = api.MixedPolicy(api.PrecisionPolicy.INT8)
    status = torch.empty(key.shape[0], heads, 8, dtype=torch.int32, device="npu")
    api.mixed_write(key, value, slots, closing, cache, status, policy)
    assert not status.cpu().any()
    query = torch.randn(2, heads * group, 128, dtype=torch.float16, device="npu")
    lengths = torch.tensor(lengths_cpu, dtype=torch.int32, device="npu")
    tables = torch.tensor([mappings[0], [*mappings[1], -999]], dtype=torch.int32, device="npu")
    resources = {}
    for name in ("deep", "vscale", "vscale_trace", "vscale_warm", "vscale_warm_trace"):
        compute = api.MixedComputePolicy(True, query_budget, True, 1e-4, 2, name)
        ws = api.make_mixed_cube_workspace(query, heads, splits, policy=compute, max_pages=4)
        run = partial(api.mixed_cube_decode, query, lengths, tables, cache, ws, compute)
        resources[name] = (ws, compute, run, capture(run))
    replacement_k = torch.randn(128, heads, 128, dtype=torch.float16, device="npu")
    replacement_v = torch.randn_like(replacement_k) * 3
    replacement_slots = torch.arange(128, device="npu", dtype=torch.int32) + mappings[0][0] * 128
    write_status = torch.empty(128, heads, 8, dtype=torch.int32, device="npu")
    checks = []
    for mutation in ("initial", "value_scale", "key_scale", "table", "reuse_fp16", "reseal_int8"):
        if mutation == "value_scale":
            cache.value_scales.mul_(1.125)
        elif mutation == "key_scale":
            cache.key_scales.mul_(0.75)
        elif mutation == "table":
            tables[:, :2].copy_(tables[:, :2].flip(1))
        elif mutation == "reuse_fp16":
            api.mixed_write(
                replacement_k, replacement_v, replacement_slots, replacement_slots[:0], cache, write_status, policy
            )
            assert not write_status.cpu().any()
            assert not cache.formats[mappings[0][0], :, 0].cpu().any()
        elif mutation == "reseal_int8":
            api.mixed_write(
                replacement_k[-1:],
                replacement_v[-1:],
                replacement_slots[-1:],
                replacement_slots[-1:],
                cache,
                write_status[:1],
                policy,
            )
            assert not write_status[:1].cpu().any()
            assert (cache.formats[mappings[0][0], :, 0].cpu() == 1).all()
        # Complete all producers before the captured consumer. This fixture
        # synchronization is untimed and is not part of the production op.
        torch.npu.synchronize()
        old_ws, _, old_run, _ = resources["deep"]
        expected = old_run().cpu()
        expected_lse = old_ws.decode.logsumexp.cpu()
        for name in ("vscale", "vscale_trace", "vscale_warm", "vscale_warm_trace"):
            ws, compute, _, graph = resources[name]
            for slot in range(20 * 2):
                start = RELAY_OFFSET + slot * RELAY_BYTES + RELAY_VALUE_OFFSET
                ws.scratch[start : start + VALUE_BYTES].fill_(255)  # FP32 NaNs if accidentally consumed
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(ws.decode.output.cpu(), expected, atol=0, rtol=0)
            torch.testing.assert_close(ws.decode.logsumexp.cpu(), expected_lse, atol=0, rtol=0)
            diagnostic = api.cube_diagnostics(ws)
            assert not diagnostic["status_nonzero"] and not diagnostic["budget_violation"]
            host = ws.scratch.cpu()
            for slot in range(20 * 2):
                start = RELAY_OFFSET + slot * RELAY_BYTES + RELAY_VALUE_OFFSET
                assert (host[start : start + VALUE_BYTES] == 255).all(), "V scale relay was still written"
            if name.endswith("trace"):
                api.cube_stage_statistics(ws, compute)
            checks.append(
                dict(
                    mutation=mutation,
                    optimization=name,
                    relay_value_unmodified=True,
                    outputs_bitwise_equal=True,
                    **diagnostic,
                )
            )
    return dict(splits=splits, query_budget=query_budget, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    _, api = load_apis(args.library)
    records = []
    for splits in (1, 8):
        for budget in (0.0, 1e-4):
            records.append(one_case(api, splits, budget))
            print("DIRECT_V_SCALE_VERIFIED", splits, budget, flush=True)
    args.output.write_text(json.dumps(dict(passed=True, records=records), indent=2) + "\n")


if __name__ == "__main__":
    main()

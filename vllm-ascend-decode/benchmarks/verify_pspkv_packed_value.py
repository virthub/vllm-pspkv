# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check packed INT8 V writes and complete attention on Ascend."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture
from verify_pspkv_mixed import load_apis

BASELINE = "group4_q_publish_row_bounds"
PACKED = f"{BASELINE}_packed_v"


def compare_payloads(caches, mapping, counts):
    old, new = caches
    formats = old.formats.cpu()
    assert torch.equal(formats, new.formats.cpu())
    for name in ("key_scales", "value_scales", "errors"):
        torch.testing.assert_close(getattr(old, name).cpu(), getattr(new, name).cpu(), rtol=0, atol=0, equal_nan=True)
    offsets = old.offsets.cpu()
    assert torch.equal(offsets, new.offsets.cpu())
    for page, count in zip(mapping, counts):
        for head in range(old.kv_heads):
            quantized = int(formats[page, head, 0])
            size = count * 128 * (1 if quantized else 2)
            offset = int(offsets[page, head])
            span = slice(offset, offset + size)
            assert torch.equal(old.key[span].cpu(), new.key[span].cpu())
            value = old.value[span].cpu()
            if quantized:
                assert count == 128
                value = value.reshape(4, 32, 128).transpose(1, 2).contiguous().flatten()
            assert torch.equal(value, new.value[span].cpu()), (page, head)
    return formats


def compare_attention(workspaces):
    old, new = [ws.decode for ws in workspaces]
    for ws in (old, new):
        assert not ws.status.cpu().any()
    assert torch.equal(old.output.cpu().view(torch.int16), new.output.cpu().view(torch.int16))
    assert torch.equal(
        old.logsumexp[..., 0].cpu().contiguous().view(torch.int32),
        new.logsumexp[..., 0].cpu().contiguous().view(torch.int32),
    )


def verify(api, *, group, slot_dtype, adaptive):
    page, dim, heads = 128, 128, 2
    mapping = [5, 1, 7, 0, 4]
    shape = (len(mapping) * page, heads * 3, dim)
    source = torch.randn(shape, dtype=torch.float16, device="npu")
    key, value = source[:, :heads], source[:, heads : 2 * heads]
    if adaptive:
        # Force both an accepted INT8 page/head and an FP16 fallback at 5e-5.
        key[:page, 0].zero_()
        value[:page, 0].zero_()
        key[page : 2 * page, 0].fill_(0.5)
        key[page, 0].fill_(127.0)
    mode = api.PrecisionPolicy.ADAPTIVE if adaptive else api.PrecisionPolicy.INT8
    kv_policy = api.MixedPolicy(mode, 5e-5)
    caches = tuple(api.make_mixed_cache(8, heads, key.device, packed_value=packed) for packed in (False, True))
    table = torch.tensor([mapping], dtype=torch.int32, device=key.device)
    slots = (table.flatten()[:, None] * page + torch.arange(page, device=key.device)).flatten().to(slot_dtype)
    prefix = 4 * page + 7
    ranges = torch.tensor(api.fresh_page_ranges([prefix], [prefix]), dtype=torch.int64, device=key.device)
    prefill_status = torch.empty(len(mapping), heads, 8, dtype=torch.int32, device=key.device)
    for cache in caches:
        api.mixed_write_prefill(key[:prefix], value[:prefix], slots[:prefix], ranges, cache, prefill_status, kv_policy)
        assert not prefill_status.cpu().any()
    formats = compare_payloads(caches, mapping, [page] * 4 + [7])
    assert formats[mapping[0], 0, 0] == 1
    assert formats[mapping[1], 0, 0] == int(not adaptive)
    assert not formats[mapping[-1], :, 0].any()

    q = torch.randn(1, heads * group, dim, dtype=torch.float16, device=key.device)
    lengths = torch.full((1,), prefix, dtype=torch.int32, device=key.device)
    policies = tuple(api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, name) for name in (BASELINE, PACKED))

    def readers(current_caches, splits):
        workspaces = tuple(
            api.make_mixed_cube_workspace(q, heads, splits, policy=policy, max_pages=len(mapping))
            for policy in policies
        )
        runs = [
            partial(api.mixed_cube_decode, q, lengths, table, cache, ws, policy)
            for cache, ws, policy in zip(current_caches, workspaces, policies)
        ]
        return workspaces, runs

    workspaces, runs = readers(caches, 1)
    graphs = [capture(run) for run in runs]
    for length in (prefix, 512, 391, 263, 135, 128, 7, 0):
        lengths.fill_(length)
        for graph in graphs:
            graph.replay()
        compare_attention(workspaces)

    # Finish the open page through the decode sealer and reuse captured inputs.
    count = shape[0] - prefix
    status = torch.empty(count, heads, 8, dtype=torch.int32, device=key.device)
    for cache in caches:
        api.mixed_write(key[prefix:], value[prefix:], slots[prefix:], slots[-1:], cache, status, kv_policy)
        assert not status.cpu().any()
    compare_payloads(caches, mapping, [page] * 5)
    lengths.fill_(shape[0])
    for graph in graphs:
        graph.replay()
    compare_attention(workspaces)

    compact = tuple(api.compact_snapshot(cache, mapping) for cache in caches)
    compact_workspaces, compact_runs = readers(compact, 5)
    for run in compact_runs:
        run()
    compare_attention(compact_workspaces)

    # A reused physical page starts as FP16 and must ignore old packed bytes.
    one = torch.empty(1, heads, 8, dtype=torch.int32, device=key.device)
    no_close = torch.full((1,), -1, dtype=slot_dtype, device=key.device)
    for cache in caches:
        api.mixed_write(key[-1:], value[-1:], slots[:1], no_close, cache, one, kv_policy)
        assert not one.cpu().any()
        assert not cache.formats[mapping[0], :, 0].cpu().any()
    lengths.fill_(1)
    for graph in graphs:
        graph.replay()
    compare_attention(workspaces)
    torch.testing.assert_close(
        workspaces[-1].decode.output.cpu(), value[-1:].cpu().repeat_interleave(group, dim=1), atol=0, rtol=0
    )
    return dict(group=group, slots=str(slot_dtype), kv_policy=mode.name, compact_bytes=compact[-1].value.numel())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(20261218)
    _, api = load_apis(args.library)
    cases = []
    for group in (1, 2):
        for slot_dtype in (torch.int32, torch.int64):
            for adaptive in (False, True):
                cases.append(verify(api, group=group, slot_dtype=slot_dtype, adaptive=adaptive))
                print("PACKED_VALUE_VERIFIED", json.dumps(cases[-1]), flush=True)
    output = dict(passed=True, library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()

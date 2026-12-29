# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check single-launch decode writes and measure ordinary ACL Graph appends."""

import argparse
import hashlib
import itertools
import json
import statistics
import time
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture
from verify_pspkv_mixed import load_apis
from verify_pspkv_packed_value import compare_attention


def compare_cache(caches, mapping, counts):
    old, new = caches
    formats = old.formats.cpu()
    assert torch.equal(formats, new.formats.cpu())
    for field in ("key_scales", "value_scales", "errors"):
        torch.testing.assert_close(getattr(old, field).cpu(), getattr(new, field).cpu(), rtol=0, atol=0, equal_nan=True)
    for field in ("key", "value"):
        a, b = (getattr(cache, field).cpu().view(cache.pages, cache.kv_heads, -1) for cache in caches)
        for page, count in zip(mapping, counts, strict=True):
            for head in range(old.kv_heads):
                used = count * 128 * (1 if formats[page, head, 0] else 2)
                assert torch.equal(a[page, head, :used], b[page, head, :used]), (field, page, head)
    return formats


def verify(api, batch, dtype, packed, mode):
    heads = 8
    prefix = 126
    device = torch.device("npu:0")
    mapping = list(reversed(range(batch)))
    tables = torch.tensor(mapping, dtype=torch.int32, device=device).view(batch, 1)
    lengths = torch.full((batch,), prefix + 1, dtype=torch.int32, device=device)
    policy = api.MixedPolicy(mode, 5e-5)
    preset = "group4_q_publish_row_bounds" + ("_packed_v" if packed else "")
    compute = api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, preset)
    caches = [api.make_mixed_cache(batch, heads, device, packed_value=packed) for _ in range(2)]
    status = [torch.empty(batch, heads, 8, dtype=torch.int32, device=device) for _ in caches]

    def kv(tokens):
        qkv = torch.randn(tokens, 3 * heads, 128, dtype=torch.float16, device=device)
        key, value = qkv[:, :heads], qkv[:, heads : 2 * heads]
        key[:, 0].fill_(0.5)
        value[:, 0].fill_(0.25)
        key[:, 1].fill_(0.5)
        return key, value

    key, value = kv(batch * prefix)
    key[::prefix, 1].fill_(127)
    slots = (tables * 128 + torch.arange(prefix, device=device)).flatten().to(dtype)
    ranges = torch.tensor([(i * prefix, prefix) for i in range(batch)], dtype=torch.int64, device=device)
    for cache, report in zip(caches, status, strict=True):
        api.mixed_write_prefill(key, value, slots, ranges, cache, report, policy)
        assert not report.cpu().any()

    key, value = kv(batch)
    live = (tables[:, 0] * 128 + prefix).to(dtype).contiguous()
    writes = [
        partial(api.mixed_write, key, value, live, live, caches[0], status[0], policy),
        partial(api.mixed_write_decode, key, value, live, caches[1], status[1], policy),
    ]
    q = torch.randn(batch, heads * 2, 128, dtype=torch.float16, device=device)
    workspaces = [api.make_mixed_cube_workspace(q, heads, 1, policy=compute, max_pages=1) for _ in caches]

    def step(index):
        writes[index]()
        api.mixed_cube_decode(q, lengths, tables, caches[index], workspaces[index], compute)

    def compare(counts, expected_status):
        for report in status:
            assert torch.equal(report[..., 0].cpu(), expected_status)
            assert not report[..., 1:].cpu().any()
        compare_attention(workspaces)
        return compare_cache(caches, mapping, counts)

    ok = torch.zeros(batch, heads, dtype=torch.int32)
    for index in range(len(caches)):
        step(index)
    compare([prefix + 1] * batch, ok)
    graphs = [capture(partial(step, index)) for index in range(len(caches))]

    def replay():
        for graph in graphs:
            graph.replay()
        torch.npu.synchronize()

    live.add_(1)
    lengths.fill_(128)
    replay()
    closed = compare([128] * batch, ok)
    if mode == api.PrecisionPolicy.ADAPTIVE:
        assert closed[:, 0, 0].all() and not closed[:, 1, 0].any()
    elif mode == api.PrecisionPolicy.FP16:
        assert not closed.any()
    else:
        assert closed[..., 0].all()

    # The same captured addresses can carry a reused page or a padded slot.
    live.copy_(tables[:, 0] * 128)
    live[::2] = -1
    lengths.fill_(1)
    lengths[::2] = 0
    replay()
    padding = ok.clone()
    padding[::2] = 1
    compare([0 if i % 2 == 0 else 1 for i in range(batch)], padding)

    live.copy_(tables[:, 0] * 128)
    lengths.fill_(1)
    replay()
    assert not compare([1] * batch, ok).any()
    torch.testing.assert_close(
        workspaces[-1].decode.output.cpu(), value.cpu().repeat_interleave(2, dim=1), rtol=0, atol=0
    )
    return dict(batch=batch, slots=str(dtype), packed_value=packed, mode=mode.name)


def benchmark(api, batch):
    heads = 8
    device = torch.device("npu:0")
    key = torch.ones(batch, heads, 128, dtype=torch.float16, device=device)
    value = key.clone()
    slots = torch.arange(batch, dtype=torch.int64, device=device) * 128 + 1
    policy = api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, 5e-5)
    caches = [api.make_mixed_cache(batch, heads, device) for _ in range(2)]
    reports = [torch.empty(batch, heads, 8, dtype=torch.int32, device=device) for _ in caches]
    graphs = [
        capture(partial(api.mixed_write, key, value, slots, slots, caches[0], reports[0], policy)),
        capture(partial(api.mixed_write_decode, key, value, slots, caches[1], reports[1], policy)),
    ]
    durations = [[], []]
    iterations = 100
    for rnd in range(10):
        for index in (0, 1) if rnd % 2 == 0 else (1, 0):
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(iterations):
                graphs[index].replay()
            torch.npu.synchronize()
            durations[index].append((time.perf_counter() - start) * 1e6 / iterations)
    assert not any(report.cpu().any() for report in reports)
    return dict(
        batch=batch,
        iterations=iterations,
        legacy_us=durations[0],
        fused_us=durations[1],
        legacy_median_us=statistics.median(durations[0]),
        fused_median_us=statistics.median(durations[1]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(20261227)
    _, api = load_apis(args.library)
    shapes = list(itertools.product((1, 8), (torch.int32, torch.int64), (False, True)))
    cases = [verify(api, *shape, api.PrecisionPolicy.ADAPTIVE) for shape in shapes]
    for mode in (api.PrecisionPolicy.FP16, api.PrecisionPolicy.INT8):
        cases.append(verify(api, 8, torch.int64, True, mode))
    result = dict(
        passed=True,
        cases=cases,
        graph_ordinary_append=[benchmark(api, b) for b in (1, 8)],
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

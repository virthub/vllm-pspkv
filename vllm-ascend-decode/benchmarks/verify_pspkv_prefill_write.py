# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check direct fresh-page encoding against legacy sealing on the real NPU."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_prefill_operators import measure
from verify_pspkv_mixed import load_apis


def compare_payloads(left, right, mapping, lengths):
    assert torch.equal(left.formats.cpu(), right.formats.cpu())
    for field in ("key_scales", "value_scales", "errors"):
        torch.testing.assert_close(
            getattr(left, field).cpu(), getattr(right, field).cpu(), rtol=0, atol=0, equal_nan=True
        )
    codes, offsets = left.formats[..., 0].cpu(), left.offsets.cpu()
    for page, count in zip(mapping, lengths):
        for head in range(left.kv_heads):
            size = count * 128 * (1 if int(codes[page, head]) else 2)
            off = int(offsets[page, head])
            for name in ("key", "value"):
                a, b = getattr(left, name), getattr(right, name)
                assert torch.equal(a[off : off + size].cpu(), b[off : off + size].cpu()), (page, head, name)


def fixture(api, lengths, heads, dtype, strided):
    ends = torch.tensor(lengths).cumsum(0).tolist()
    ranges = api.fresh_page_ranges(lengths, ends)
    total = sum(lengths)
    source = torch.randn(total, heads * (3 if strided else 2), 128, device="npu", dtype=torch.float16)
    key, value = source[:, :heads], source[:, heads : heads * 2]
    if ranges[0][1] == 128:
        key[:128, 0].zero_()
        value[:128, 0].zero_()
    mapping = torch.randperm(len(ranges) + 3).tolist()[: len(ranges)]
    slots = torch.tensor(
        [page * 128 + i for page, (_, count) in zip(mapping, ranges) for i in range(count)], dtype=dtype, device="npu"
    )
    closing = torch.tensor(
        [page * 128 + 127 for page, (_, count) in zip(mapping, ranges) if count == 128], dtype=dtype, device="npu"
    )
    descriptors = torch.tensor(ranges, dtype=torch.int64, device="npu")
    return key, value, slots, closing, descriptors, mapping, [row[1] for row in ranges]


def edge_checks(api):
    checks = []
    for tolerance in (0, 5e-5):
        key = torch.randn(256, 2, 128, device="npu", dtype=torch.float16)
        value = torch.randn_like(key)
        slots = torch.tensor(
            [3 * 128 + i for i in range(128)] + [128 + i for i in range(128)], dtype=torch.int64, device="npu"
        )
        ranges = torch.tensor([[0, 128], [128, 7]], dtype=torch.int64, device="npu")
        cache = [api.make_mixed_cache(4, 2, key.device) for _ in range(2)]
        policy = api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, tolerance)
        old_status = torch.empty(135, 2, 8, dtype=torch.int32, device="npu")
        new_status = torch.empty(2, 2, 8, dtype=torch.int32, device="npu")
        first_closed = torch.tensor([3 * 128 + 127], dtype=torch.int64, device="npu")
        api.mixed_write(key[:135], value[:135], slots[:135], first_closed, cache[0], old_status, policy)
        api.mixed_write_prefill(key[:135], value[:135], slots[:135], ranges, cache[1], new_status, policy)
        assert not old_status.cpu().any() and not new_status.cpu().any()
        for item in cache:
            status = torch.empty(121, 2, 8, dtype=torch.int32, device="npu")
            closing = torch.tensor([255], dtype=torch.int64, device="npu")
            api.mixed_write(key[135:], value[135:], slots[135:], closing, item, status, policy)
            assert not status.cpu().any()
        compare_payloads(cache[0], cache[1], [3, 1], [128, 128])
        checks.append(dict(kind="tail_completion_after_direct_prefill", tolerance=tolerance))
    for nonfinite in (float("nan"), float("inf"), -float("inf")):
        key, value, slots, closing, ranges, mapping, counts = fixture(api, [135], 2, torch.int64, True)
        key[5, 1, 3] = nonfinite
        cache = [api.make_mixed_cache(5, 2, key.device) for _ in range(2)]
        policy = api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, 5e-5)
        old_status = torch.empty(135, 2, 8, dtype=torch.int32, device="npu")
        new_status = torch.empty(2, 2, 8, dtype=torch.int32, device="npu")
        api.mixed_write(key, value, slots, closing, cache[0], old_status, policy)
        api.mixed_write_prefill(key, value, slots, ranges, cache[1], new_status, policy)
        assert not old_status.cpu().any() and not new_status.cpu().any()
        assert int(cache[1].formats[mapping[0], 1, 0].cpu()) == 0
        compare_payloads(cache[0], cache[1], mapping, counts)
        checks.append(dict(kind="lossless_nonfinite_fallback", value=str(nonfinite)))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--edges-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261127)
    _, api = load_apis(args.library)
    if args.edges_only:
        checks = edge_checks(api)
        args.output.write_text(json.dumps(dict(passed=True, edge_checks=checks), indent=2) + "\n")
        print("PREFILL_EDGE_CHECKS", len(checks), flush=True)
        return
    policies = [api.MixedPolicy(api.PrecisionPolicy.FP16), api.MixedPolicy(api.PrecisionPolicy.INT8)]
    policies += [api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, tol) for tol in (0, 1e-6, 5e-5, 1e-4)]
    checks = []
    for lengths in ([1], [127], [128], [135], [256, 129], [129, 0, 391], [512, 135]):
        for heads in (1, 2, 8):
            for dtype in (torch.int32, torch.int64):
                for strided in (False, True):
                    key, value, slots, closing, ranges, mapping, counts = fixture(api, lengths, heads, dtype, strided)
                    for policy in policies:
                        caches = [api.make_mixed_cache(len(mapping) + 3, heads, key.device) for _ in range(2)]
                        for cache in caches:
                            cache.key.fill_(0x5A)
                            cache.value.fill_(0x5A)
                            cache.formats.fill_(1)  # Reuse previously sealed physical pages.
                        old_status = torch.empty(key.shape[0], heads, 8, dtype=torch.int32, device="npu")
                        new_status = torch.empty(len(mapping), heads, 8, dtype=torch.int32, device="npu")
                        api.mixed_write(key, value, slots, closing, caches[0], old_status, policy)
                        api.mixed_write_prefill(key, value, slots, ranges, caches[1], new_status, policy)
                        assert not old_status.cpu().any() and not new_status.cpu().any()
                        compare_payloads(caches[0], caches[1], mapping, counts)
                        checks.append(
                            dict(
                                lengths=lengths,
                                heads=heads,
                                index_dtype=str(dtype),
                                strided=strided,
                                policy=int(policy.mode),
                                tolerance=policy.max_nmse,
                            )
                        )
        print("PASS", lengths, len(checks), flush=True)
    # Broken mappings must report device errors without touching any arena.
    guards = []
    for broken in ("slot", "interior", "range", "offset"):
        key, value, slots, _, ranges, _, _ = fixture(api, [128], 2, torch.int64, False)
        cache = api.make_mixed_cache(4, 2, key.device)
        cache.key.fill_(0x5A)
        cache.value.fill_(0x5A)
        if broken == "slot":
            slots[0] = -1
        if broken == "interior":
            slots[17] += 1
        if broken == "range":
            ranges[0, 0] = 99999
        if broken == "offset":
            cache.offsets.fill_(-1)
        status = torch.empty(1, 2, 8, dtype=torch.int32, device="npu")
        api.mixed_write_prefill(key, value, slots, ranges, cache, status, policies[-1])
        assert status[:, :, 0].cpu().ne(0).all()
        assert cache.key.cpu().eq(0x5A).all() and cache.value.cpu().eq(0x5A).all()
        guards.append(broken)
    key, value, slots, closing, ranges, _, _ = fixture(api, [32768], 8, torch.int32, True)
    timings = []
    for policy in (policies[0], policies[-2]):
        caches = [api.make_mixed_cache(260, 8, key.device) for _ in range(2)]
        old_status = torch.empty(key.shape[0], 8, 8, dtype=torch.int32, device="npu")
        new_status = torch.empty(ranges.shape[0], 8, 8, dtype=torch.int32, device="npu")
        old = measure(partial(api.mixed_write, key, value, slots, closing, caches[0], old_status, policy), 5, 10)
        new = measure(partial(api.mixed_write_prefill, key, value, slots, ranges, caches[1], new_status, policy), 5, 10)
        timings.append(dict(policy=int(policy.mode), legacy=old, direct=new))
        print("WRITER", json.dumps(timings[-1]), flush=True)
    result = dict(
        passed=True, checks=checks, mapping_guards=guards, writer_timings=timings, edge_checks=edge_checks(api)
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PREFILL_WRITE_CHECKS", len(checks), guards, flush=True)


if __name__ == "__main__":
    main()

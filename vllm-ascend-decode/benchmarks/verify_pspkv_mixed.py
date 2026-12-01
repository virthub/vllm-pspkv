# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""True NPU tests for FP16/INT8 page selection and mixed attention."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_decode_vllm import load_module


def load_apis(library):
    root = Path(__file__).resolve().parents[1]
    base = load_module("vllm_ascend.ops.pspkv_decode", root / "vllm_ascend/ops/pspkv_decode.py")
    api = load_module("vllm_ascend.ops.pspkv_mixed", root / "vllm_ascend/ops/pspkv_mixed.py")
    base.load_decode_extension(library)
    return base, api


def unpack(cache, page_tokens):
    result = {}
    codes, offsets = cache.formats[..., 0].cpu(), cache.offsets.cpu()
    k, v = cache.key.cpu(), cache.value.cpu()
    ks, vs = cache.key_scales.cpu(), cache.value_scales.cpu()
    for page, tokens in page_tokens.items():
        values = []
        for arena, scales in ((k, ks), (v, vs)):
            heads = []
            for head in range(cache.kv_heads):
                offset = int(offsets[page, head])
                if int(codes[page, head]) == 0:
                    row = arena[offset : offset + 32768].view(torch.float16).view(128, 128)[:tokens].double()
                else:
                    row = arena[offset : offset + 16384].view(torch.int8).view(128, 128)[:tokens].double()
                    row = row * scales[page, head].double()
                heads.append(row)
            values.append(torch.stack(heads, dim=1))
        result[page] = values
    return result


def reference(q, tables, lengths, data, group):
    out, lse = torch.zeros_like(q), torch.full(q.shape[:2], -torch.inf)
    for seq, length in enumerate(lengths):
        if length == 0:
            continue
        pages = tables[seq, : (length + 127) // 128].tolist()
        k, v = [
            torch.cat([data[page][which] for page in pages])[:length].repeat_interleave(group, dim=1).permute(1, 0, 2)
            for which in (0, 1)
        ]
        score = torch.einsum("hd,htd->ht", q[seq].double(), k) * 128**-0.5
        out[seq] = torch.einsum("ht,htd->hd", score.softmax(-1), v).half()
        lse[seq] = score.logsumexp(-1).float()
    return out, lse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(913)
    torch.set_num_threads(4)
    base, api = load_apis(args.library)
    records = []
    n, heads, group = 391, 2, 7
    keys = torch.randn(n, heads, 128).half()
    values = (torch.randn(n, heads, 128) * 0.5).half()
    keys[:128, 0].zero_()
    values[:128, 0].zero_()  # Exactly representable head; strict adaptive must choose INT8.
    mapping = [4, 1, 3, 5]
    slots = torch.tensor([mapping[t // 128] * 128 + t % 128 for t in range(n)], dtype=torch.int32).npu()
    closing = torch.tensor([page * 128 + 127 for page in mapping[:3]], dtype=torch.int32).npu()
    page_tokens = {4: 128, 1: 128, 3: 128, 5: 7}
    q = torch.randn(2, heads * group, 128).half()
    tables = torch.tensor([mapping, [4, -99, -99, -99]], dtype=torch.int32)
    lengths = [n, 128]
    policies = [api.MixedPolicy(api.PrecisionPolicy.FP16), api.MixedPolicy(api.PrecisionPolicy.INT8)]
    policies.extend(api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, tolerance) for tolerance in (0, 1e-6, 1e-5, 1e-4))
    for policy in policies:
        cache = api.make_mixed_cache(6, heads, torch.device("npu:0"))
        status = torch.empty(n, heads, 8, dtype=torch.int32, device="npu")
        api.mixed_write(keys.npu(), values.npu(), slots, closing, cache, status, policy)
        assert not status.cpu().any()
        formats = cache.formats[..., 0].cpu()
        errors = cache.errors.cpu()
        assert not formats[5].any(), "Incomplete tail must remain FP16"
        for logical, page in enumerate(mapping[:3]):
            for head in range(heads):
                code = int(formats[page, head])
                if policy.mode == api.PrecisionPolicy.FP16:
                    assert code == 0
                elif policy.mode == api.PrecisionPolicy.INT8:
                    assert code == 1
                else:
                    expected = int(max(float(errors[page, head, 0]), float(errors[page, head, 1])) <= policy.max_nmse)
                    assert code == expected
        if policy.mode == api.PrecisionPolicy.ADAPTIVE and policy.max_nmse == 0:
            assert int(formats[4, 0]) == 1 and int(formats[4, 1]) == 0
        data = unpack(cache, page_tokens)
        for logical, page in enumerate(mapping):
            tokens = page_tokens[page]
            for head in range(heads):
                for which, original in enumerate((keys, values)):
                    actual = data[page][which][:, head]
                    source = original[logical * 128 : logical * 128 + tokens, head].double()
                    if int(formats[page, head]) == 0:
                        assert torch.equal(actual, source), "FP16 fallback must be bitwise lossless"
                    else:
                        nmse = (actual - source).square().sum() / (source.square().sum() + 1e-20)
                        torch.testing.assert_close(nmse.float(), errors[page, head, which], atol=1e-7, rtol=0.002)
        ref, ref_lse = reference(q, tables, lengths, data, group)
        for splits in (1, 4, 8, 32):
            query = q.npu()
            workspace = base.make_decode_workspace(query, splits)
            actual = api.mixed_decode(
                query, torch.tensor(lengths, dtype=torch.int32).npu(), tables.npu(), cache, workspace
            ).cpu()
            torch.testing.assert_close(actual, ref, atol=0.002, rtol=0.005)
            torch.testing.assert_close(workspace.logsumexp[..., 0].cpu(), ref_lse, atol=0.002, rtol=0.0002)
            assert not workspace.status.cpu().any()
        packed = api.compact_snapshot(cache, mapping)
        packed_ws = base.make_decode_workspace(query, 8)
        packed_out = api.mixed_decode(
            query, torch.tensor(lengths, dtype=torch.int32).npu(), tables.npu(), packed, packed_ws
        )
        torch.testing.assert_close(packed_out.cpu(), ref, atol=0.002, rtol=0.005)
        record = dict(
            policy=policy.mode.name,
            tolerance=policy.max_nmse,
            statistics=api.snapshot_statistics(cache, page_tokens),
            compact_statistics=api.snapshot_statistics(packed, page_tokens),
            max_attention_abs=float((packed_out.cpu().float() - ref.float()).abs().max()),
        )
        records.append(record)
        print("PASS", json.dumps(record), flush=True)
    for extra_group in (1, 8):
        extra_q = torch.randn(2, heads * extra_group, 128).half()
        extra_lengths = [n, 0]
        extra_ref, _ = reference(extra_q, tables, extra_lengths, data, extra_group)
        extra_ws = base.make_decode_workspace(extra_q.npu(), 8)
        extra_out = api.mixed_decode(
            extra_q.npu(), torch.tensor(extra_lengths, dtype=torch.int32).npu(), tables.npu(), packed, extra_ws
        )
        torch.testing.assert_close(extra_out.cpu(), extra_ref, atol=0.002, rtol=0.005)
        assert not extra_ws.status.cpu().any()
        assert torch.isneginf(extra_ws.logsumexp[1, :, 0].cpu()).all()
    bad_tables = tables.clone()
    bad_tables[0, 0] = -1
    bad_out = api.mixed_decode(
        extra_q.npu(), torch.tensor(extra_lengths, dtype=torch.int32).npu(), bad_tables.npu(), packed, extra_ws
    )
    assert (extra_ws.status[0, :, 0].cpu() == 2).all()
    assert not bad_out[0].cpu().any()
    print("PASS GQA 1/8, empty sequence and invalid page guards", flush=True)
    # A growing tail stays FP16 until its final token; its scale must include
    # that final token, rather than defaulting to 1 or using prompt-only scales.
    cache = api.make_mixed_cache(2, heads, torch.device("npu:0"))
    tail_k, tail_v = keys[:127].npu(), values[:127].npu()
    status = torch.empty(127, heads, 8, dtype=torch.int32, device="npu")
    empty = torch.empty(0, dtype=torch.int64, device="npu")
    policy = api.MixedPolicy(api.PrecisionPolicy.INT8)
    api.mixed_write(tail_k, tail_v, torch.arange(127, dtype=torch.int64).npu(), empty, cache, status, policy)
    assert not cache.formats[..., 0].cpu().any()
    last_k, last_v = (
        torch.full((1, heads, 128), 40.0, device="npu").half(),
        torch.full((1, heads, 128), 3.0, device="npu").half(),
    )
    one_status = torch.empty(1, heads, 8, dtype=torch.int32, device="npu")
    api.mixed_write(
        last_k,
        last_v,
        torch.tensor([127], dtype=torch.int64).npu(),
        torch.tensor([127], dtype=torch.int64).npu(),
        cache,
        one_status,
        policy,
    )
    assert (cache.formats[0, :, 0].cpu() == 1).all()
    torch.testing.assert_close(cache.key_scales[0].cpu(), torch.full((heads, 128), 40 / 127), atol=1e-6, rtol=1e-6)
    before = cache.key.cpu().clone()
    api.mixed_write(last_k, last_v, torch.tensor([1], dtype=torch.int64).npu(), empty, cache, one_status, policy)
    assert (one_status[..., 0].cpu() == 4).all() and torch.equal(cache.key.cpu(), before)
    api.mixed_write(last_k, last_v, torch.tensor([128], dtype=torch.int64).npu(), empty, cache, one_status, policy)
    assert not one_status.cpu().any() and not cache.formats[1, :, 0].cpu().any()
    api.mixed_write(last_k, last_v, torch.tensor([0], dtype=torch.int64).npu(), empty, cache, one_status, policy)
    assert not one_status.cpu().any() and not cache.formats[0, :, 0].cpu().any()
    print("PASS tail completion, scale refresh, sealed-write rejection and physical page reuse", flush=True)
    args.output.write_text(
        json.dumps(
            dict(cases=records, tail_and_reuse=True, int64_slots=True, extra_gqa_empty_and_invalid_page=True), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

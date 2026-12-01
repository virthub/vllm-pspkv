# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device correctness and balanced microbenchmark for paged decode.

Run from the pinned Ascend container; source loading avoids replacing the
installed vllm-ascend plugin. No model is loaded by this operator benchmark.
"""

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def load_api(root):
    spec = importlib.util.spec_from_file_location("pspkv_decode_api", root / "vllm_ascend/ops/pspkv_decode.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pack(cache, layout):
    if layout == "nd":
        return cache.contiguous()
    p, s, h, d = cache.shape
    return cache.reshape(p, s, h, 4, 32).permute(0, 2, 3, 1, 4).contiguous().view(p, s, h, d)


def make_case(api, lengths, kv_heads=2, group=7, page=128, splits=4, quant=True, layout="nd", seed=42):
    generator = torch.Generator().manual_seed(seed)
    batch, heads = len(lengths), kv_heads * group
    pages = max(1, math.ceil(max(lengths) / page))
    physical_pages = batch * pages + 2
    # Random physical order; unused blocks contain invalid pointers on purpose.
    tables = torch.randperm(batch * pages, generator=generator).reshape(batch, pages).int()
    for i, length in enumerate(lengths):
        tables[i, math.ceil(length / page) :] = -77
    if batch > 1 and lengths[0] and lengths[1]:
        tables[1, 0] = tables[0, 0]  # Shared physical prefix page.
    q = torch.randn(batch, heads, 128, generator=generator).half()
    ks = torch.rand(kv_heads, 128, generator=generator) * 0.02 + 0.005
    vs = torch.rand(kv_heads, 128, generator=generator) * 0.03 + 0.003
    ko = torch.randn(kv_heads, 128, generator=generator) * 3
    vo = torch.randn(kv_heads, 128, generator=generator) * 2
    shape = (physical_pages, page, kv_heads, 128)
    if quant:
        k = torch.randint(-128, 128, shape, generator=generator, dtype=torch.int8)
        v = torch.randint(-128, 128, shape, generator=generator, dtype=torch.int8)
    else:
        k = torch.randn(shape, generator=generator).half()
        v = torch.randn(shape, generator=generator).half()
    output = torch.zeros_like(q)
    lse = torch.full((batch, heads), -torch.inf)
    for b, length in enumerate(lengths):
        if length == 0:
            continue
        index = tables[b, : math.ceil(length / page)].long()
        key = k[index].reshape(-1, kv_heads, 128)[:length].double()
        value = v[index].reshape(-1, kv_heads, 128)[:length].double()
        if quant:
            key = (key - ko.double()) * ks.double()
            value = (value - vo.double()) * vs.double()
        key = key.repeat_interleave(group, dim=1).permute(1, 0, 2)
        value = value.repeat_interleave(group, dim=1).permute(1, 0, 2)
        scores = torch.einsum("hd,htd->ht", q[b].double(), key) / math.sqrt(128)
        output[b] = torch.einsum("ht,htd->hd", scores.softmax(-1), value).half()
        lse[b] = scores.logsumexp(-1).float()
    query = q.npu()
    inputs = [query, pack(k, layout).npu(), pack(v, layout).npu()]
    inputs.extend(x.npu() for x in (ks, ko, vs, vo, torch.tensor(lengths, dtype=torch.int32), tables))
    workspace = api.make_decode_workspace(query, splits)

    def run():
        return api.paged_decode(*inputs, workspace, cache_layout=layout)

    return run, inputs, workspace, output, lse


def verify(api):
    records = []
    cases = [
        ([0, 1, 63, 64, 65, 127, 128, 135, 513], 2, 7, 128, 4),
        ([511, 1025], 4, 1, 64, 1),
        ([17, 255, 769], 1, 8, 256, 32),
        ([2049], 4, 4, 128, 8),
    ]
    for quant in (False, True):
        for layout in ("nd", "nz32"):
            for lengths, heads, group, page, splits in cases:
                run, inputs, ws, expected, lse = make_case(api, lengths, heads, group, page, splits, quant, layout)
                actual = run().cpu()
                error = (actual.float() - expected.float()).abs().max().item()
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.005)
                torch.testing.assert_close(ws.logsumexp[..., 0].cpu(), lse, atol=0.002, rtol=0.0002)
                assert not ws.status.cpu().any()
                record = dict(quant=quant, layout=layout, lengths=lengths, group=group, splits=splits, max_abs=error)
                records.append(record)
                print("PASS", record, flush=True)
    # Guards must not dereference invalid physical blocks or invalid lengths.
    run, inputs, ws, _, _ = make_case(api, [135, 135], group=2)
    inputs[7][0] = -1
    inputs[8][1, 0] = 999999
    assert not run().cpu().any()
    assert (ws.status[..., 0].cpu() == torch.tensor([[1] * 4, [2] * 4])).all()
    assert ws.logsumexp[..., 0].cpu().isneginf().all()
    print("PASS device bounds guards", flush=True)
    # Capture once; replay observes device-side lengths and tables updates.
    run, inputs, ws, expected, _ = make_case(api, [135], group=4)
    for _ in range(3):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(ws.output.cpu(), expected, atol=0.002, rtol=0.005)
    inputs[7].zero_()
    graph.replay()
    torch.npu.synchronize()
    assert not ws.output.cpu().any()
    print("PASS graph replay with changing device lengths", flush=True)
    return records


def benchmark(api, iterations, rounds):
    rows = []
    for batch, length in ((1, 512), (1, 8192), (8, 8192), (1, 32768)):
        runs = {}
        for quant in (False, True):
            run, inputs, _, _, _ = make_case(api, [length] * batch, kv_heads=4, group=7, splits=8, quant=quant)
            # Zero offsets remove vendor offset sign conventions from this
            # speed comparison. The correctness matrix above tests offsets.
            inputs[4].zero_()
            inputs[6].zero_()
            for index in (3, 5):
                inputs[index].copy_(inputs[index].half().float())
            runs["int8" if quant else "fp16"] = run
            vendor = make_vendor_run(inputs, quant, length)
            torch.testing.assert_close(run().cpu(), vendor().cpu(), atol=0.004, rtol=0.02)
            runs["fia_int8" if quant else "fia_fp16"] = vendor
            for _ in range(3):
                run()
                vendor()
        measured = {name: [] for name in runs}
        for round_id in range(rounds):
            order = list(runs) if round_id % 2 == 0 else list(reversed(runs))
            for name in order:
                torch.npu.synchronize()
                start = time.perf_counter()
                for _ in range(iterations):
                    runs[name]()
                torch.npu.synchronize()
                measured[name].append((time.perf_counter() - start) * 1000 / iterations)
        fp16, int8 = (statistics.median(measured[name]) for name in ("fp16", "int8"))
        row = dict(
            batch=batch,
            context=length,
            fp16_ms=fp16,
            int8_ms=int8,
            reduction_pct=100 * (1 - int8 / fp16),
            samples_ms=measured,
            fia_fp16_ms=statistics.median(measured["fia_fp16"]),
            fia_int8_ms=statistics.median(measured["fia_int8"]),
        )
        rows.append(row)
        print(
            f"B={batch:2} ctx={length:6} FP16={fp16:.4f}ms INT8={int8:.4f}ms reduction={row['reduction_pct']:+.2f}%",
            flush=True,
        )
        print(f"  stock FIA FP16={row['fia_fp16_ms']:.4f}ms INT8={row['fia_int8_ms']:.4f}ms", flush=True)
    return rows


def make_vendor_run(inputs, quant, length):
    query, keys, values, ks, _, vs, _, _, tables = inputs
    pages, page, heads, dim = keys.shape
    k, v = keys.view(pages, page, heads * dim), values.view(pages, page, heads * dim)
    scale_k, scale_v = (x.half().view(1, heads, 1, dim) for x in (ks, vs))
    extra = dict(key_antiquant_scale=scale_k, value_antiquant_scale=scale_v) if quant else {}
    lengths = [length] * query.shape[0]

    def run():
        result, _ = torch_npu.npu_fused_infer_attention_score(
            query.unsqueeze(2),
            k,
            v,
            block_table=tables,
            actual_seq_lengths_kv=lengths,
            num_heads=query.shape[1],
            num_key_value_heads=heads,
            input_layout="BNSD",
            scale=dim**-0.5,
            block_size=page,
            sparse_mode=0,
            **extra,
        )
        return result.squeeze(2)

    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(0)
    api = load_api(Path(__file__).resolve().parents[1])
    api.load_decode_extension(args.library)
    result = {"correctness": verify(api)}
    result["performance"] = [] if args.skip_benchmark else benchmark(api, args.iterations, args.rounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

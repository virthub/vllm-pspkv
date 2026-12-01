# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Isolate FP8 calibration, writer and consumer costs by scale granularity.

Synthetic per-layer graph timings, not whole-model throughput. Each library
must run in a separate process because its Torch operator namespace is fixed.
"""

# Callbacks complete before advancing to the next case.
# ruff: noqa: B023, F821

import argparse
import gc
import json
from pathlib import Path

import torch
import torch_npu
from analyze_attention_performance import measure

from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops
from vllm.v1.attention.backends.psp_kv_ascend_ops import packed_lookup_tables
from vllm.v1.attention.backends.psp_kv_ascend_strategy import strategy_tile_permutation


def graph_time(function, iterations):
    function()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        function()
    return measure(graph.replay, iterations, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--splits", default="4")
    parser.add_argument("--scale-group", type=int, choices=(0, 32, 64, 128), default=0)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--cases", default="8192:1,8192:32,32768:32,131072:1,131072:2")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261028)
    torch.npu.set_device(0)
    native = load_native_fp8_ops()
    torch.ops.load_library(str(args.cube_library))
    e4, e5, _ = packed_lookup_tables(torch.device("npu:0"))
    permutation = strategy_tile_permutation(torch.device("npu:0"))
    workspace = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="npu")
    report = {"scope": __doc__, "cases": [], "complete": False}
    for pair in args.cases.split(","):
        length, requested_batch = map(int, pair.split(":"))
        assert length % 128 == 0
        pages = length // 128
        for batch in (requested_batch,):
            gc.collect()
            torch.npu.empty_cache()
            count = pages * batch
            table = torch.arange(count, dtype=torch.int32, device="npu").view(
                batch, pages
            )
            lengths_cpu = torch.full((batch,), length, dtype=torch.int32)
            lengths = lengths_cpu.npu()
            query = torch.randn(batch, 28, 128, device="npu").bfloat16()
            # Chunk random generation to avoid an extra full FP32 allocation.
            dense_k = torch.empty(
                count, 128, 4, 128, dtype=torch.bfloat16, device="npu"
            )
            dense_v = torch.empty_like(dense_k)
            for first in range(0, count, 128):
                shape = dense_k[first : first + 128].shape
                dense_k[first : first + 128].copy_(
                    torch.randn(shape, device="npu") * 0.5 + 20
                )
                dense_v[first : first + 128].copy_(
                    torch.randn(shape, device="npu") * 0.5
                )
            out = torch.empty_like(query)

            def stock():
                torch_npu._npu_paged_attention(
                    query=query,
                    key_cache=dense_k,
                    value_cache=dense_v,
                    num_kv_heads=4,
                    num_heads=28,
                    scale_value=128**-0.5,
                    block_table=table,
                    context_lens=lengths_cpu,
                    out=out,
                )

            stock()
            expected = out.cpu().float()
            row = {
                "batch": batch,
                "context_tokens": length,
                "bf16_kv_bytes_per_layer": dense_k.numel() * 4,
                "bf16_graph": graph_time(stock, args.iterations),
                "fp8": [],
                "cube_bf16": [],
            }
            page_bytes = 128 * 4 * 128 * 2
            offsets = torch.arange(count, dtype=torch.int32, device="npu") * page_bytes
            codes = torch.zeros(count, dtype=torch.uint8, device="npu")
            scales = torch.ones(count, 4, dtype=torch.float32, device="npu")
            keys = torch.empty(count * page_bytes, dtype=torch.uint8, device="npu")
            values = torch.empty_like(keys)
            slots = torch.arange(count * 128, dtype=torch.int64, device="npu")
            native.strategy_scatter_prefill_vec(
                dense_k.view(-1, 4, 128),
                dense_v.view(-1, 4, 128),
                keys,
                values,
                slots,
                offsets,
                scales,
                0,
                False,
            )

            def candidate(splits, statistics=None):
                torch.ops.psp_kv_ascend_cube.attention(
                    query,
                    keys,
                    values,
                    table,
                    lengths,
                    codes,
                    offsets,
                    scales,
                    e4,
                    e5,
                    permutation,
                    out,
                    workspace,
                    splits,
                    128**-0.5,
                    statistics,
                )

            def profile(splits):
                stats = torch.empty(
                    batch * 4 * splits, 8, dtype=torch.int64, device="npu"
                )
                candidate(splits, stats)
                cycles = stats.cpu().double()
                # Intervals overlap: PV includes the next K tile prefetch.
                return dict(
                    zip(
                        (
                            "first_k",
                            "qk_transfer",
                            "softmax_transfer",
                            "pv_prefetch_transfer",
                            "job_total",
                            "tiles",
                            "k_prefetch",
                            "v_wait",
                        ),
                        cycles.mean(0).tolist(),
                    )
                )

            for splits in map(int, args.splits.split(",")):
                candidate(splits)
                actual = out.cpu().float()
                error = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                assert actual.isfinite().all() and error < 0.03, (batch, length, error)
                row["cube_bf16"].append(
                    {
                        "splits": splits,
                        "timing": graph_time(
                            lambda: candidate(splits), args.iterations
                        ),
                        "relative_l2_vs_bf16": error.item(),
                        "profile_mean_cycles": profile(splits),
                    }
                )
            del keys, values
            page_bytes //= 2
            offsets = torch.arange(count, dtype=torch.int32, device="npu") * page_bytes
            codes.fill_(1)
            keys = torch.empty(count * page_bytes, dtype=torch.uint8, device="npu")
            values = torch.empty_like(keys)
            if args.scale_group:
                scales = torch.zeros(
                    count, 4, 2, 128 // args.scale_group, 16, device="npu"
                )
            centers = torch.zeros(count, 4, 128, device="npu")
            sources = []
            sample = None
            for seq in range(batch):
                first = seq * pages
                k = dense_k[first : first + pages].view(length, 4, 128)
                v = dense_v[first : first + pages].view(length, 4, 128)
                center = k.mean(0, dtype=torch.float32)
                centers[first].copy_(center)
                slots = torch.arange(
                    seq * length, (seq + 1) * length, dtype=torch.int64, device="npu"
                )
                physical = torch.arange(
                    first, first + pages, dtype=torch.int64, device="npu"
                )
                sources.append((k, v, slots, center, physical))

            def producer():
                for k, v, slots, center, physical in sources:
                    if args.scale_group:
                        native.quant_prefill_scales(
                            k,
                            v,
                            slots,
                            scales,
                            center,
                            1,
                            args.scale_group,
                            not args.shared,
                        )
                    else:
                        sample = native.strategy_prefill_scales(k, v, slots, 1, center)
                        scales.index_copy_(0, physical, sample[:, :, 0])
                    native.strategy_scatter_prefill_vec(
                        k, v, keys, values, slots, offsets, scales, 1, False, center
                    )

            producer()
            row["scale_group"] = args.scale_group
            row["independent"] = not args.shared
            row["scale_metadata_bytes"] = scales.numel() * scales.element_size()
            row["quant_prefill_graph"] = graph_time(producer, 3)
            writer_k = dense_k.view(batch, length, 4, 128)[:, -1].contiguous()
            writer_v = dense_v.view(batch, length, 4, 128)[:, -1].contiguous()
            writer_slots = (
                torch.arange(batch, dtype=torch.int64, device="npu") * length
                + length
                - 1
            )
            first_pages = torch.arange(batch, dtype=torch.int32, device="npu") * pages
            current_pages = (writer_slots // 128).long()
            reset = torch.zeros(batch, 1, dtype=torch.bool, device="npu")

            def writer():
                if args.scale_group:
                    native.quant_decode_scatter(
                        writer_k,
                        writer_v,
                        keys,
                        values,
                        writer_slots,
                        offsets,
                        scales,
                        centers,
                        first_pages,
                        e4,
                        1,
                        args.scale_group,
                        not args.shared,
                    )
                else:
                    scales.index_copy_(
                        0,
                        current_pages,
                        torch.where(reset, 1.0, scales.index_select(0, current_pages)),
                    )
                    native.strategy_scatter_batch(
                        writer_k,
                        writer_v,
                        keys,
                        values,
                        writer_slots,
                        offsets,
                        scales,
                        centers,
                        first_pages,
                        1,
                    )

            row["quant_write_decode_graph"] = graph_time(writer, args.iterations)
            for splits in map(int, args.splits.split(",")):
                candidate(splits)
                actual = out.cpu().float()
                error = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                assert actual.isfinite().all()
                # Compare to original BF16, so this includes quantization error.
                assert error < 0.2, (batch, length, error)
                timing = graph_time(lambda: candidate(splits), args.iterations)
                row["fp8"].append(
                    {
                        "splits": splits,
                        "timing": timing,
                        "relative_l2_vs_bf16": error.item(),
                        "speedup_vs_bf16": row["bf16_graph"]["event_ms"]
                        / timing["event_ms"],
                        "profile_mean_cycles": profile(splits),
                    }
                )
            report["cases"].append(row)
            args.output.write_text(json.dumps(report, indent=2))
            print(
                batch,
                length,
                row["bf16_graph"]["event_ms"],
                [(r["splits"], r["timing"]["event_ms"]) for r in row["cube_bf16"]],
                [(r["splits"], r["timing"]["event_ms"]) for r in row["fp8"]],
                flush=True,
            )
            del dense_k, dense_v, keys, values, k, v, slots, scales, sample
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

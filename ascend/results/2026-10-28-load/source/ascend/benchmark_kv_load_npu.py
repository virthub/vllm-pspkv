# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Decode attention scaling; synthetic per-layer timings, not model throughput."""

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
    parser.add_argument("--lengths", default="8192,32768,65536,131072")
    parser.add_argument("--batches", default="1,4,8,16,32")
    parser.add_argument("--iterations", type=int, default=10)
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
    for length in map(int, args.lengths.split(",")):
        assert length % 128 == 0
        pages = length // 128
        for batch in map(int, args.batches.split(",")):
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
            }
            page_bytes = 128 * 4 * 128
            offsets = torch.arange(count, dtype=torch.int32, device="npu") * page_bytes
            codes = torch.ones(count, dtype=torch.uint8, device="npu")
            scales = torch.ones(count, 4, dtype=torch.float32, device="npu")
            keys = torch.empty(count * page_bytes, dtype=torch.uint8, device="npu")
            values = torch.empty_like(keys)
            for seq in range(batch):
                first = seq * pages
                k = dense_k[first : first + pages].view(length, 4, 128)
                v = dense_v[first : first + pages].view(length, 4, 128)
                center = k.mean(0, dtype=torch.float32)
                slots = torch.arange(
                    seq * length, (seq + 1) * length, dtype=torch.int64, device="npu"
                )
                sample = native.strategy_prefill_scales(k, v, slots, 1, center)
                scales[first : first + pages].copy_(sample[:, :, 0])
                native.strategy_scatter_prefill_vec(
                    k, v, keys, values, slots, offsets, scales, 1, False, center
                )
            for splits in (1, 4, 8, 16):

                def candidate():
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
                    )

                candidate()
                actual = out.cpu().float()
                error = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
                assert actual.isfinite().all()
                # Compare to original BF16, so this includes quantization error.
                assert error < 0.2, (batch, length, error)
                timing = graph_time(candidate, args.iterations)
                row["fp8"].append(
                    {
                        "splits": splits,
                        "timing": timing,
                        "relative_l2_vs_bf16": error.item(),
                        "speedup_vs_bf16": row["bf16_graph"]["event_ms"]
                        / timing["event_ms"],
                    }
                )
            report["cases"].append(row)
            args.output.write_text(json.dumps(report, indent=2))
            print(
                batch,
                length,
                row["bf16_graph"]["event_ms"],
                [(r["splits"], r["timing"]["event_ms"]) for r in row["fp8"]],
                flush=True,
            )
            del dense_k, dense_v, keys, values, k, v, slots, scales, sample
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

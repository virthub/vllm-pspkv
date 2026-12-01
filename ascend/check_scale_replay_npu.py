# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check that captured attention observes in-place scale metadata updates."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm.v1.attention.backends.psp_kv_ascend_ops import (
    _tile_permutation,
    packed_lookup_tables,
)
from vllm.v1.attention.backends.psp_kv_ascend_reference import decode_e2m1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261027)
    torch.npu.set_device(0)
    torch.ops.load_library(str(args.library))
    e4, e5, _ = packed_lookup_tables(torch.device("npu:0"))
    byte = torch.arange(256, dtype=torch.int32)
    nibble = torch.stack((byte & 15, byte >> 4), dim=-1).flatten().to(torch.uint8)
    permutation = torch.cat(
        (
            _tile_permutation(torch.device("cpu"), 128),
            decode_e2m1(nibble).view(torch.int32),
        )
    ).npu()
    length, heads, kv_heads, dim = 135, 28, 4, 128
    pages = (length + 127) // 128
    k = (torch.randn(pages, kv_heads, 128, dim) * 40).to(torch.float8_e4m3fn)
    v = (torch.randn(pages, kv_heads, 128, dim) * 40).to(torch.float8_e4m3fn)
    keys, values = (
        k.view(torch.uint8).flatten().npu(),
        v.view(torch.uint8).flatten().npu(),
    )
    codes = torch.ones(pages, dtype=torch.uint8, device="npu")
    offsets = (
        torch.arange(pages, dtype=torch.int32, device="npu") * kv_heads * 128 * dim
    )
    scales = torch.ones(pages, kv_heads, device="npu")
    tables = torch.arange(pages, dtype=torch.int32, device="npu")[None]
    lengths = torch.tensor([length], dtype=torch.int32, device="npu")
    query_cpu = torch.randn(1, heads, dim).bfloat16()
    query = query_cpu.npu()
    output = torch.empty_like(query)
    workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="npu")

    def call():
        torch.ops.psp_kv_ascend_cube.attention(
            query,
            keys,
            values,
            tables,
            lengths,
            codes,
            offsets,
            scales,
            e4,
            e5,
            permutation,
            output,
            workspace,
            4,
            dim**-0.5,
        )

    for _ in range(3):
        call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        call()
    records = []
    for number, factor in enumerate((0.001, 0.01, 0.1, 0.005)):
        cpu_scales = (torch.rand(pages, kv_heads) + 0.5) * factor
        scales.copy_(cpu_scales.npu())
        graph.replay()
        actual = output.cpu().float()[0]
        decoded_k = (k.float() * cpu_scales[:, :, None, None]).bfloat16().float()
        decoded_v = (v.float() * cpu_scales[:, :, None, None]).bfloat16().float()
        dk = decoded_k.permute(0, 2, 1, 3).reshape(-1, kv_heads, dim)[:length]
        dv = decoded_v.permute(0, 2, 1, 3).reshape(-1, kv_heads, dim)[:length]
        dk = dk.repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
        dv = dv.repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
        probability = torch.softmax(
            torch.einsum("hd,hld->hl", query_cpu[0].float(), dk) * dim**-0.5, -1
        )
        expected = torch.einsum("hl,hld->hd", probability, dv)
        error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        records.append(
            {"replay": number, "scale_factor": factor, "max_abs_error": error}
        )
    args.output.write_text(json.dumps({"passed": True, "cases": records}, indent=2))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check finite E2M1 scalar and SIMD writers against an independent CPU codec."""

# Timing callbacks are consumed before advancing to the next fixture.
# ruff: noqa: B023

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from analyze_attention_performance import measure

from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("finite_codec", args.reference_file)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    torch.set_num_threads(2)
    torch.manual_seed(20261027)
    torch.npu.set_device(0)
    native = load_native_fp8_ops()
    rows = []
    for length in (512, 3, 135, 8192):
        pages = (length + 127) // 128
        if length == 512:
            cpu = torch.arange(65536, dtype=torch.int32).to(torch.int16)
            cpu = cpu.view(torch.bfloat16).view(length, 1, 128)
        else:
            cpu = (torch.randn(length, 4, 128) * 3).bfloat16()
            cpu[:, :, 64] += 100
        heads = cpu.shape[1]
        scale_cpu = torch.ones(pages, heads)
        if length != 512:
            scale_cpu = (torch.rand(pages, heads) + 0.1) * 3
        physical = torch.randperm(pages)
        slots_cpu = (physical[:, None] * 128 + torch.arange(128)).flatten()[:length]
        slots = slots_cpu.npu()
        offsets = (
            torch.arange(pages, dtype=torch.int32, device="npu") * heads * 128 * 64
        )
        scales = scale_cpu.npu()
        projection = torch.empty(
            length, heads * 3, 128, dtype=torch.bfloat16, device="npu"
        )
        key, value = projection[:, heads : heads * 2], projection[:, heads * 2 :]
        key.copy_(cpu)
        value.copy_(cpu)
        a = torch.full((pages * heads * 128 * 64,), 85, dtype=torch.uint8, device="npu")
        b, c, d = a.clone(), a.clone(), a.clone()
        native.strategy_scatter_kv(key, value, a, b, slots, offsets, scales, 3, True)
        native.strategy_scatter_prefill_vec(
            key, value, c, d, slots, offsets, scales, 3, True
        )
        expected = torch.full((pages, heads, 128, 64), 85, dtype=torch.uint8)
        source_scales = scale_cpu[slots_cpu // 128]
        nibble = reference.encode_finite_e2m1(cpu.float() / source_scales[:, :, None])
        packed = nibble[:, :, ::2] | (nibble[:, :, 1::2] << 4)
        flat = expected.permute(0, 2, 1, 3).reshape(-1, heads, 64)
        flat[slots_cpu] = packed
        expected = (
            flat.reshape(pages, 128, heads, 64)
            .permute(0, 2, 1, 3)
            .contiguous()
            .flatten()
        )
        for actual in (a, b, c, d):
            torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
        torch.testing.assert_close(key.cpu(), cpu, atol=0, rtol=0, equal_nan=True)
        row = {"length": length, "passed": True, "all_bf16_patterns": length == 512}
        if length == 8192:
            row["scalar_ms"] = measure(
                lambda: native.strategy_scatter_kv(
                    key, value, a, b, slots, offsets, scales, 3, True
                ),
                10,
                5,
            )
            row["vector_ms"] = measure(
                lambda: native.strategy_scatter_prefill_vec(
                    key, value, c, d, slots, offsets, scales, 3, True
                ),
                10,
                5,
            )
        rows.append(row)
    args.output.write_text(json.dumps({"passed": True, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()

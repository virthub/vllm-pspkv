# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ensure the minimal repair preserves legacy prompt calibration and bytes."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(20261028)
    torch.npu.set_device(0)
    native = load_native_fp8_ops()
    cases = []
    for code in (1, 2):
        for length in (3, 135, 8192):
            pages = (length + 127) // 128
            mapping = torch.randperm(pages)
            slots = (
                (mapping[:, None] * 128 + torch.arange(128)).flatten()[:length].npu()
            )
            projection = torch.randn(length, 36, 128, device="npu").bfloat16()
            k, v = projection[:, 28:32], projection[:, 32:]
            center = k.mean(0, dtype=torch.float32)
            old = native.strategy_prefill_scales(k, v, slots, code, center)
            old_physical = torch.zeros(pages, 4, device="npu")
            old_physical.index_copy_(0, mapping.npu(), old[:, :, 0])
            new = torch.zeros(pages, 4, 2, 1, 16, device="npu")
            native.quant_prefill_scales(
                k, v, slots, new, center, code, 128, False, False
            )
            for stream in (0, 1):
                torch.testing.assert_close(
                    new[:, :, stream, 0, 0].cpu(), old_physical.cpu(), rtol=0, atol=0
                )
            offsets = torch.arange(pages, dtype=torch.int32, device="npu") * 65536
            outputs = []
            for scales in (old_physical, new):
                a = torch.full((pages * 65536,), 85, dtype=torch.uint8, device="npu")
                b = a.clone()
                native.strategy_scatter_prefill_vec(
                    k, v, a, b, slots, offsets, scales, code, False, center
                )
                outputs.append((a.cpu(), b.cpu()))
            for old_bytes, new_bytes in zip(*outputs):
                torch.testing.assert_close(old_bytes, new_bytes, rtol=0, atol=0)
            cases.append(
                {
                    "code": code,
                    "length": length,
                    "scales_exact": True,
                    "cache_bytes_exact": True,
                }
            )
    args.output.write_text(json.dumps({"complete": True, "cases": cases}, indent=2))


if __name__ == "__main__":
    main()

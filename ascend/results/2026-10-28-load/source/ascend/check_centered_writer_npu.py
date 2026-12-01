# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Verify sequence-wide key centering, calibration, strided writes and RoPE."""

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
    torch.manual_seed(20261027)
    torch.npu.set_device(0)
    native = load_native_fp8_ops()
    rows = []
    for length in (3, 135, 8192):
        pages = (length + 127) // 128
        data = torch.randn(length, 12, 128).bfloat16().npu()
        k, v = data[:, 4:8], data[:, 8:]
        center_cpu = torch.randn(4, 128) * 40
        center = center_cpu.npu()
        slots = torch.arange(length, dtype=torch.int64, device="npu")
        kc, vc = k.cpu().float() - center_cpu, v.cpu().float()
        for code in (1, 2):
            sample = native.strategy_prefill_scales(k, v, slots, code, center)
            limit = 240 if code == 1 else 57344
            expected_scales = torch.stack(
                [
                    torch.maximum(
                        kc[i : i + 128].abs().amax((0, 2)),
                        vc[i : i + 128].abs().amax((0, 2)),
                    )
                    / limit
                    for i in range(0, length, 128)
                ]
            )
            torch.testing.assert_close(sample[:, :, 0].cpu(), expected_scales)
            scales = sample[:, :, 0].contiguous()
            offsets = (
                torch.arange(pages, dtype=torch.int32, device="npu") * 4 * 128 * 128
            )
            a = torch.full(
                (pages * 4 * 128 * 128,), 85, dtype=torch.uint8, device="npu"
            )
            b, c, d = a.clone(), a.clone(), a.clone()
            native.strategy_scatter_kv(
                k, v, a, b, slots, offsets, scales, code, False, center
            )
            native.strategy_scatter_prefill_vec(
                k, v, c, d, slots, offsets, scales, code, False, center
            )
            torch.testing.assert_close(a.cpu(), c.cpu(), atol=0, rtol=0)
            torch.testing.assert_close(b.cpu(), d.cpu(), atol=0, rtol=0)
            dtype = torch.float8_e4m3fn if code == 1 else torch.float8_e5m2
            scale_cpu = scales.cpu().repeat_interleave(128, 0)[:length, :, None]
            for encoded, original in ((a, kc), (b, vc)):
                decoded = (
                    encoded.cpu()
                    .view(pages, 4, 128, 128)
                    .permute(0, 2, 1, 3)
                    .reshape(-1, 4, 128)[:length]
                )
                decoded = decoded.contiguous().view(dtype).float() * scale_cpu
                relative = (
                    (decoded - original).square().mean() / original.square().mean()
                ).sqrt()
                assert relative < 0.07
            rows.append({"length": length, "code": code, "passed": True})
    args.output.write_text(json.dumps({"passed": True, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()

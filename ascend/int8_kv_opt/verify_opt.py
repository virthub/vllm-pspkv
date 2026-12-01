# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check fused Q/P/restore against the unfused path and independent FP64 math."""

import json
from pathlib import Path
from types import SimpleNamespace

import runtime
import torch
import torch_npu


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261112)
    torch.ops.load_library("/assets/libint8-ops.so")
    torch.ops.load_library("/assets/libint8-dispatch.so")
    rows = []
    for b, h, hk, length, capacity in (
        (1, 16, 8, 135, 256),
        (1, 32, 8, 512, 640),
        (2, 28, 4, 513, 640),
        (8, 16, 8, 8192, 8320),
    ):
        rt = SimpleNamespace(
            mode="int8_cube",
            phase="prefill",
            capacity=capacity,
            positions=torch.arange(capacity, device="npu"),
            mm_scale=torch_npu.npu_trans_quant_param(
                torch.full((1,), 1 / 65536.0, device="npu")
            ),
        )
        k = torch.randn(b, hk, length, 128, device="npu", dtype=torch.float16)
        v = torch.randn_like(k)
        q = torch.randn(b, h, 1, 128, device="npu", dtype=torch.float16)
        layer = runtime.Int8Layer(rt)
        layer.update(k, v)
        runtime.prepare_workspace(rt, b, h, hk, q.device)
        reference = runtime.attend_cube(q, layer, 128**-0.5)
        actual = runtime.attend_cube_opt(q, layer, 128**-0.5).clone()
        dispatched = runtime.attend_dispatch(q, layer, 128**-0.5).clone()
        if not torch.equal(actual, dispatched):
            raise AssertionError("Host fusion changed numerical results")
        rmse = (
            (
                (actual.float() - reference.float()).square().mean()
                / reference.float().square().mean()
            )
            .sqrt()
            .item()
        )
        kg = k.cpu().double().repeat_interleave(h // hk, dim=1)
        vg = v.cpu().double().repeat_interleave(h // hk, dim=1)
        dense = ((q.cpu().double() @ kg.transpose(-1, -2)) * (128**-0.5)).softmax(
            -1
        ) @ vg
        derr = (
            ((actual.cpu().double() - dense).square().mean() / dense.square().mean())
            .sqrt()
            .item()
        )
        if not torch.isfinite(actual).all() or rmse > 0.01 or derr > 0.06:
            raise AssertionError(
                f"Fused mismatch shape={b, h, hk, length}: {rmse} {derr}"
            )
        # Padding is masked and the floating denominator remains positive.
        if not torch.equal(
            rt.p8[:, :, length:], torch.zeros_like(rt.p8[:, :, length:])
        ):
            raise AssertionError("Future cache slots contribute probability")
        if not (rt.denominator[:, 0] > 0).all():
            raise AssertionError("Invalid denominator")
        row = dict(
            batch=b,
            heads=h,
            kv_heads=hk,
            length=length,
            capacity=capacity,
            relative_rmse_vs_unfused=rmse,
            relative_rmse_vs_fp64=derr,
            dispatch_byte_equal=True,
            passed=True,
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
    Path("/results/verify-opt.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

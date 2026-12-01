# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Validate scale-folded FIA and compare reader-only timings."""

import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import runtime
import torch
import torch_npu
from micro import measure


def run_case(b, h, hk, length):
    rt = SimpleNamespace(mode="int8_folded", phase="prefill", capacity=length)
    k = torch.randn(b, hk, length, 128, device="npu", dtype=torch.float16)
    v = torch.randn_like(k)
    q = torch.randn(b, h, 1, 128, device="npu", dtype=torch.float16)
    layer = runtime.Int8Layer(rt)
    layer.update(k, v)
    rt.q16, rt.output = torch.empty_like(q), torch.empty_like(q)
    rt.one = torch.ones(1, device="npu", dtype=torch.float16)

    def reader(key, value, scales=False):
        opts = (
            dict(key_antiquant_scale=layer.ks_half, value_antiquant_scale=layer.vs_half)
            if scales
            else {}
        )
        return torch_npu.npu_fused_infer_attention_score(
            q,
            key,
            value,
            num_heads=h,
            num_key_value_heads=hk,
            input_layout="BNSD",
            scale=128**-0.5,
            actual_seq_lengths_kv=[length],
            **opts,
        )[0]

    calls = dict(
        baseline=lambda: reader(k, v),
        channel=lambda: reader(layer.keys, layer.values, True),
        folded=lambda: runtime.attend_folded(q, layer, 128**-0.5),
        folded_flat=lambda: runtime.attend_folded(q, layer, 128**-0.5, True),
    )
    ref = calls["channel"]()
    errors = {}
    for name, fn in calls.items():
        for _ in range(3):
            actual = fn()
        errors[name] = (
            (
                (actual.float() - ref.float()).square().mean()
                / ref.float().square().mean()
            )
            .sqrt()
            .item()
        )
    assert errors["folded"] < 0.002 and errors["folded_flat"] < 0.002
    times = {name: [] for name in calls}
    for repeat in range(6):
        names = list(calls)
        for name in names if repeat % 2 == 0 else reversed(names):
            times[name].append(measure(calls[name]))
    row = dict(
        shape=[b, h, hk, length],
        relative_rmse=errors,
        samples=times,
        median_wall_ms={
            name: statistics.median(t["wall_ms"] for t in ts)
            for name, ts in times.items()
        },
    )
    print(json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)
    return row


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261112)
    torch.ops.load_library("/assets/libint8-folded.so")
    rows = []
    for case in (
        (1, 16, 8, 512),
        (16, 16, 8, 16384),
        (8, 16, 8, 32768),
        (8, 28, 4, 16384),
    ):
        rows.append(run_case(*case))
        Path("/results/verify-folded.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

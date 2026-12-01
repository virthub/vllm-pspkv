# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Move channel scales from historical KV onto Q/output; screen GQA layouts."""

import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import runtime
import torch
import torch_npu
from micro import measure


def run_case(b, h, hk, length):
    d, group = 128, h // hk
    rt = SimpleNamespace(mode="int8_fused", phase="prefill", capacity=length)
    k = torch.randn(b, hk, length, d, device="npu", dtype=torch.float16)
    v = torch.randn_like(k)
    q = torch.randn(b, h, 1, d, device="npu", dtype=torch.float16)
    layer = runtime.Int8Layer(rt)
    layer.update(k, v)
    one = torch.ones(1, device="npu", dtype=torch.float16)

    def reader(query, key, value, heads, kvheads, ks=None, vs=None):
        options = (
            {} if ks is None else dict(key_antiquant_scale=ks, value_antiquant_scale=vs)
        )
        return torch_npu.npu_fused_infer_attention_score(
            query,
            key,
            value,
            num_heads=heads,
            num_key_value_heads=kvheads,
            input_layout="BNSD",
            scale=d**-0.5,
            actual_seq_lengths_kv=[length],
            **options,
        )[0]

    def baseline():
        return reader(q, k, v, h, hk)

    def channel():
        return reader(q, layer.keys, layer.values, h, hk, layer.ks_half, layer.vs_half)

    def folded(flat):
        qq = (q.reshape(b, hk, group, d).float() * layer.ks).half()
        if flat:
            yy = reader(
                qq.reshape(b * hk, group, 1, d),
                layer.keys.reshape(b * hk, 1, length, d),
                layer.values.reshape(b * hk, 1, length, d),
                group,
                1,
                one,
                one,
            )
        else:
            yy = reader(
                qq.reshape(b, h, 1, d), layer.keys, layer.values, h, hk, one, one
            )
        return (
            (yy.reshape(b, hk, group, d).float() * layer.vs).half().reshape(b, h, 1, d)
        )

    calls = dict(
        baseline=baseline,
        channel=channel,
        folded=lambda: folded(False),
        folded_flat=lambda: folded(True),
    )
    reference = channel()
    errors = {}
    for name, fn in calls.items():
        for _ in range(3):
            actual = fn()
        errors[name] = (
            (
                (actual.float() - reference.float()).square().mean()
                / reference.float().square().mean()
            )
            .sqrt()
            .item()
        )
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
    rows = []
    for case in (
        (1, 16, 8, 512),
        (16, 16, 8, 16384),
        (8, 16, 8, 32768),
        (8, 28, 4, 16384),
    ):
        rows.append(run_case(*case))
        Path("/results/fold-scales.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

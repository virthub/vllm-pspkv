# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Measure installed FIA scale modes before changing the model cache format."""

import json
import statistics
from pathlib import Path

import torch
import torch_npu
from micro import measure


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261112)
    b, h, hk, length = 16, 16, 8, 16384
    q = torch.randn(b, h, 1, 128, device="npu", dtype=torch.float16)
    k = torch.randn(b, hk, length, 128, device="npu", dtype=torch.float16)
    v = torch.randn_like(k)
    calls = {}
    for mode in (0, 2, 3):
        if mode == 0:
            ks = k.float().abs().amax((0, 2), keepdim=True).div(127).half()
            vs = v.float().abs().amax((0, 2), keepdim=True).div(127).half()
            sk, sv = ks, vs
        elif mode == 2:
            ks = k.float().abs().amax((0, 2, 3), keepdim=True).div(127).half()
            vs = v.float().abs().amax((0, 2, 3), keepdim=True).div(127).half()
            sk, sv = ks.flatten(), vs.flatten()
        else:
            ks = k.float().abs().amax(-1, keepdim=True).div(127)
            vs = v.float().abs().amax(-1, keepdim=True).div(127)
            sk, sv = ks.squeeze(-1), vs.squeeze(-1)
        k8 = (k.float() / ks).round().clamp(-127, 127).to(torch.int8)
        v8 = (v.float() / vs).round().clamp(-127, 127).to(torch.int8)

        def call(k8=k8, v8=v8, sk=sk, sv=sv, mode=mode):
            return torch_npu.npu_fused_infer_attention_score(
                q,
                k8,
                v8,
                num_heads=h,
                num_key_value_heads=hk,
                input_layout="BNSD",
                scale=128**-0.5,
                actual_seq_lengths_kv=[length] * b,
                key_antiquant_scale=sk,
                value_antiquant_scale=sv,
                key_antiquant_mode=mode,
                value_antiquant_mode=mode,
            )[0]

        for _ in range(3):
            call()
        calls[str(mode)] = call

    def baseline():
        return torch_npu.npu_fused_infer_attention_score(
            q,
            k,
            v,
            num_heads=h,
            num_key_value_heads=hk,
            input_layout="BNSD",
            scale=128**-0.5,
            actual_seq_lengths_kv=[length] * b,
        )[0]

    calls["baseline"] = baseline
    times = {name: [] for name in calls}
    for repeat in range(6):
        names = list(calls)
        for name in names if repeat % 2 == 0 else reversed(names):
            times[name].append(measure(calls[name]))
    result = dict(
        shape=[b, h, hk, length],
        samples=times,
        median_wall_ms={
            name: statistics.median(t["wall_ms"] for t in ts)
            for name, ts in times.items()
        },
    )
    print(json.dumps(result), flush=True)
    Path("/results/scale-modes.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

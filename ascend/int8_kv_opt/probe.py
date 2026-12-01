# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Probe actual installed INT8 attention APIs on 910B; no performance claim."""

import json
from pathlib import Path

import torch
import torch_npu

torch.set_num_threads(4)
torch.npu.set_device(0)
torch.manual_seed(20261112)
q = torch.randn(1, 16, 1, 128, device="npu", dtype=torch.float16)
k = torch.randn(1, 8, 512, 128, device="npu", dtype=torch.float16)
v = torch.randn_like(k)
kw = dict(
    num_heads=16,
    num_key_value_heads=8,
    input_layout="BNSD",
    scale=128**-0.5,
    actual_seq_lengths=[1],
    actual_seq_lengths_kv=[512],
)
ref = torch_npu.npu_fused_infer_attention_score(q, k, v, **kw)[0]
ks = k.float().abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-7) / 127
vs = v.float().abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-7) / 127
k8 = (k.float() / ks).round().clamp(-127, 127).to(torch.int8)
v8 = (v.float() / vs).round().clamp(-127, 127).to(torch.int8)
rows = []


def attempt(name, fn):
    row = dict(name=name)
    try:
        y = fn()
        torch.npu.synchronize()
        row.update(
            passed=True,
            dtype=str(y.dtype),
            max_abs=(y.float() - ref.float()).abs().max().item(),
            relative_rmse=(
                (y.float() - ref.float()).square().mean() / ref.float().square().mean()
            )
            .sqrt()
            .item(),
        )
    except Exception as exc:
        row.update(passed=False, error=str(exc)[:4000])
    print(json.dumps(row), flush=True)
    rows.append(row)


attempt(
    "kv8-channel",
    lambda: torch_npu.npu_fused_infer_attention_score(
        q, k8, v8, key_antiquant_scale=ks.half(), value_antiquant_scale=vs.half(), **kw
    )[0],
)
ks1 = k.float().abs().max().reshape(1) / 127
vs1 = v.float().abs().max().reshape(1) / 127
qs = q.float().abs().max().reshape(1) / 127
q8 = (q.float() / qs).round().clamp(-127, 127).to(torch.int8)
k81 = (k.float() / ks1).round().clamp(-127, 127).to(torch.int8)
v81 = (v.float() / vs1).round().clamp(-127, 127).to(torch.int8)
attempt(
    "qkv8-v1",
    lambda: torch_npu.npu_fused_infer_attention_score(
        q8,
        k81,
        v81,
        dequant_scale1=(qs * ks1),
        quant_scale1=torch.full((1,), 127.0, device="npu"),
        dequant_scale2=vs1 / 127,
        **kw,
    )[0],
)
qsh = q.float().abs().amax(-1, keepdim=True).clamp_min(1e-7) / 127
qh = (q.float() / qsh).round().clamp(-127, 127).to(torch.int8)
attempt(
    "qkv8-v2",
    lambda: torch_npu.npu_fused_infer_attention_score_v2(
        qh,
        k81,
        v81,
        dequant_scale_query=qsh.reshape(1, 16, 1),
        dequant_scale_key=ks1,
        dequant_scale_value=vs1,
        query_quant_mode=3,
        key_quant_mode=0,
        value_quant_mode=0,
        num_query_heads=16,
        num_key_value_heads=8,
        input_layout="BNSD",
        softmax_scale=128**-0.5,
        actual_seq_qlen=[1],
        actual_seq_kvlen=[512],
    )[0],
)
Path("/results/probe.json").write_text(json.dumps(rows, indent=2))

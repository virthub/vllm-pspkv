# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Independent FP64 attention check for INT8 KV and integer-QK/PV runtime."""

import json
from pathlib import Path
from types import SimpleNamespace

import runtime
import torch
import torch_npu

torch.set_num_threads(4)
torch.npu.set_device(0)
torch.manual_seed(20261112)
torch.ops.load_library("/assets/libint8-writer.so")
rows = []
for heads, kv_heads, length, capacity in (
    (16, 8, 135, 256),
    (32, 8, 512, 640),
    (28, 4, 512, 640),
):
    b, d = 1, 128
    rt = SimpleNamespace(
        mode="int8_cube",
        phase="prefill",
        capacity=capacity,
        positions=torch.arange(capacity, device="npu"),
        mm_scale=torch_npu.npu_trans_quant_param(
            torch.full((1,), 1 / 65536.0, device="npu")
        ),
    )
    k = torch.randn(b, kv_heads, length, d, device="npu", dtype=torch.float16)
    v = torch.randn_like(k)
    q = torch.randn(b, heads, 1, d, device="npu", dtype=torch.float16)
    layer = runtime.Int8Layer(rt)
    layer.update(k, v)
    kg = k.cpu().double().repeat_interleave(heads // kv_heads, dim=1)
    vg = v.cpu().double().repeat_interleave(heads // kv_heads, dim=1)
    ref = ((q.cpu().double() @ kg.transpose(-1, -2)) * (d**-0.5)).softmax(-1) @ vg
    y = runtime.attend_cube(q, layer, d**-0.5).cpu().double()
    err = ((y - ref).square().mean() / ref.square().mean()).sqrt().item()
    if not torch.isfinite(y).all() or err > 0.05:
        raise AssertionError(f"Integer attention inaccurate: {err}")
    fused = (
        torch_npu.npu_fused_infer_attention_score(
            q,
            layer.keys,
            layer.values,
            key_antiquant_scale=layer.ks_half,
            value_antiquant_scale=layer.vs_half,
            num_heads=heads,
            num_key_value_heads=kv_heads,
            input_layout="BNSD",
            scale=d**-0.5,
            actual_seq_lengths=[1],
            actual_seq_lengths_kv=[length],
        )[0]
        .cpu()
        .double()
    )
    ferr = ((fused - ref).square().mean() / ref.square().mean()).sqrt().item()
    if not torch.isfinite(fused).all() or ferr > 0.05:
        raise AssertionError(f"Fused KV inaccurate: {ferr}")
    row = dict(
        heads=heads,
        kv_heads=kv_heads,
        length=length,
        capacity=capacity,
        int8_cube_relative_rmse=err,
        int8_fused_relative_rmse=ferr,
        passed=True,
    )
    rows.append(row)
    print(json.dumps(row), flush=True)
writer_rows = []
for dtype in (torch.float16, torch.int8):
    for slot in (0, 8):
        source_k = torch.randn(2, 4, 1, 128, device="npu", dtype=torch.float16)
        source_v = torch.randn_like(source_k)
        cache_k = torch.zeros(2, 4, 9, 128, device="npu", dtype=dtype)
        cache_v = torch.zeros_like(cache_k)
        expected_k = cache_k.clone()
        expected_v = cache_v.clone()
        if dtype == torch.float16:
            torch.ops.pspkv_int8_kv.copy(source_k, source_v, cache_k, cache_v, slot)
            expected_k[:, :, slot : slot + 1] = source_k
            expected_v[:, :, slot : slot + 1] = source_v
        else:
            center = torch.zeros(1, 4, 1, 128, device="npu")
            ks = torch.ones_like(center) * 0.125
            vs = torch.ones_like(center) * 0.25
            torch.ops.pspkv_int8_kv.write(
                source_k, source_v, cache_k, cache_v, center, ks, vs, slot
            )
            expected_k[:, :, slot : slot + 1] = runtime.quantize(source_k, ks)
            expected_v[:, :, slot : slot + 1] = runtime.quantize(source_v, vs)
        if not torch.equal(cache_k, expected_k) or not torch.equal(cache_v, expected_v):
            raise AssertionError(
                "Native writer differs from reference or corrupts other slots"
            )
        writer_rows.append(dict(dtype=str(dtype), slot=slot, bit_exact=True))
Path("/results/verify.json").write_text(
    json.dumps(dict(attention=rows, writer=writer_rows), indent=2)
)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reader-only screening; no model speedup is inferred from these timings."""

import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import runtime
import torch
import torch_npu


def measure(fn, iterations=8):
    start, end = (
        torch.npu.Event(enable_timing=True),
        torch.npu.Event(enable_timing=True),
    )
    torch.npu.synchronize()
    wall = time.perf_counter()
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    torch.npu.synchronize()
    return dict(
        event_ms=start.elapsed_time(end) / iterations,
        wall_ms=(time.perf_counter() - wall) * 1000 / iterations,
    )


def run_case(b, h, hk, length):
    capacity = ((length + 64 + 127) // 128) * 128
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
    k16 = torch.zeros(b, hk, capacity, 128, device="npu", dtype=torch.float16)
    v16 = torch.zeros_like(k16)
    k16[:, :, :length] = k
    v16[:, :, :length] = v

    def baseline():
        return torch_npu.npu_fused_infer_attention_score(
            q,
            k16,
            v16,
            num_heads=h,
            num_key_value_heads=hk,
            input_layout="BNSD",
            scale=128**-0.5,
            actual_seq_lengths=[1] * b,
            actual_seq_lengths_kv=[length] * b,
        )[0]

    def fused():
        return torch_npu.npu_fused_infer_attention_score(
            q,
            layer.keys,
            layer.values,
            key_antiquant_scale=layer.ks_half,
            value_antiquant_scale=layer.vs_half,
            num_heads=h,
            num_key_value_heads=hk,
            input_layout="BNSD",
            scale=128**-0.5,
            actual_seq_lengths=[1] * b,
            actual_seq_lengths_kv=[length] * b,
        )[0]

    calls = dict(
        baseline=baseline,
        int8_fused=fused,
        int8_cube=lambda: runtime.attend_cube(q, layer, 128**-0.5),
        int8_cube_opt=lambda: runtime.attend_cube_opt(q, layer, 128**-0.5),
    )
    if hasattr(torch.ops.pspkv_int8_dispatch, "attend"):
        calls["int8_cube_dispatch"] = lambda: runtime.attend_dispatch(
            q, layer, 128**-0.5
        )
    for fn in calls.values():
        for _ in range(3):
            fn()
    times = {key: [] for key in calls}
    for repeat in range(4):
        keys = list(calls)
        for key in keys if repeat % 2 == 0 else reversed(keys):
            times[key].append(measure(calls[key]))
    summary = {
        key: statistics.median(t["wall_ms"] for t in samples)
        for key, samples in times.items()
    }
    stage = {}
    runtime.attend_cube_opt(q, layer, 128**-0.5)
    scores = torch_npu.npu_quant_matmul(
        rt.q8,
        layer.keys.reshape(b * hk, capacity, 128).transpose(1, 2),
        rt.mm_scale,
        output_dtype=torch.float16,
    )
    raw = torch_npu.npu_quant_matmul(
        rt.p8,
        layer.values.reshape(b * hk, capacity, 128),
        rt.mm_scale,
        output_dtype=torch.float16,
    )
    for key, fn in dict(
        q_prepare=lambda: torch.ops.pspkv_int8_opt.prepare_q(
            q, layer.ks, rt.q8, rt.qscale, hk
        ),
        qk=lambda: torch_npu.npu_quant_matmul(
            rt.q8,
            layer.keys.reshape(b * hk, capacity, 128).transpose(1, 2),
            rt.mm_scale,
            output_dtype=torch.float16,
        ),
        score_softmax_p=lambda: torch.ops.pspkv_int8_opt.softmax_p(
            scores, rt.qscale, rt.p8, rt.denominator, length, 128**-0.5
        ),
        pv=lambda: torch_npu.npu_quant_matmul(
            rt.p8,
            layer.values.reshape(b * hk, capacity, 128),
            rt.mm_scale,
            output_dtype=torch.float16,
        ),
        restore=lambda: torch.ops.pspkv_int8_opt.restore_out(
            raw, layer.vs, rt.denominator, rt.output, h, hk
        ),
    ).items():
        stage[key] = measure(fn)
    row = dict(
        batch=b,
        heads=h,
        kv_heads=hk,
        length=length,
        times=times,
        median_wall_ms=summary,
        optimized_stages=stage,
    )
    print(
        json.dumps(
            dict(
                batch=b,
                heads=h,
                kv_heads=hk,
                length=length,
                median_wall_ms=summary,
                stages=stage,
            )
        ),
        flush=True,
    )
    return row


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261112)
    torch.ops.load_library("/assets/libint8-ops.so")
    torch.ops.load_library("/assets/libint8-dispatch.so")
    rows = []
    for case in (
        (1, 16, 8, 512),
        (1, 32, 8, 512),
        (4, 32, 8, 8192),
        (8, 16, 8, 8192),
        (4, 32, 8, 16384),
        (8, 32, 8, 16384),
    ):
        rows.append(run_case(*case))
        Path("/results/micro.json").write_text(json.dumps(rows, indent=2))
    Path("/results/complete.json").write_text('{"complete":true}')


if __name__ == "__main__":
    main()

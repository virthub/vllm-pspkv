# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP16 Qwen3 prefill Q/K preparation experiments for Ascend 910B3."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu
from vllm_ascend.ops.rotary_embedding import rope_forward_oot
from vllm_ascend.ops.triton.triton_utils import (
    extract_slice,
    get_element,
    get_vectorcore_num,
    init_device_properties_triton,
    insert_slice,
)

from vllm.triton_utils import tl, triton


@triton.jit
def _qk_norm_rope(
    qkv,
    pos,
    table,
    wq,
    wk,
    out_q,
    out_k,
    token_count,
    TILE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
):
    heads: tl.constexpr = Q_HEADS + KV_HEADS
    input_width: tl.constexpr = (Q_HEADS + 2 * KV_HEADS) * D
    row = tl.arange(0, TILE)
    coord = tl.arange(0, D)
    rows = tl.arange(0, heads)
    weights_q = tl.load(wq + coord).to(tl.float32)
    weights_k = tl.load(wk + coord).to(tl.float32)
    weights = tl.where(rows[:, None] < Q_HEADS, weights_q[None, :], weights_k[None, :])
    for tile in tl.range(tl.program_id(0), tl.cdiv(token_count, TILE), tl.num_programs(0)):
        tokens = tile * TILE + row
        valid = tokens < token_count
        index = tl.arange(0, heads * D)
        raw = tl.load(qkv + tokens[:, None] * input_width + index[None, :], mask=valid[:, None], other=0)
        raw = raw.reshape(TILE, heads, D).to(tl.float32)
        mean_square = tl.sum(raw * raw, 2) * (1.0 / D)
        normalized = raw * tl.rsqrt(mean_square + EPS)[:, :, None] * weights[None, :, :]
        normalized = normalized.to(tl.float16).to(tl.float32)
        positions = tl.load(pos + tokens, mask=valid, other=0).to(tl.int32)
        cs = tl.zeros((TILE, D), tl.float32)
        for i in tl.static_range(TILE):
            position = get_element(positions, (i,))
            pair = tl.load(table + position * D + coord).reshape(1, D).to(tl.float32)
            cs = insert_slice(cs, pair, offsets=(i, 0), sizes=(1, D), strides=(1, 1))

        lo = extract_slice(normalized, (0, 0, 0), (TILE, heads, D // 2), (1, 1, 1))
        hi = extract_slice(normalized, (0, 0, D // 2), (TILE, heads, D // 2), (1, 1, 1))
        cos = extract_slice(cs, (0, 0), (TILE, D // 2), (1, 1))
        sin = extract_slice(cs, (0, D // 2), (TILE, D // 2), (1, 1))
        first = lo * cos[:, None, :] - hi * sin[:, None, :]
        second = hi * cos[:, None, :] + lo * sin[:, None, :]
        rotated = insert_slice(normalized, first, (0, 0, 0), (TILE, heads, D // 2), (1, 1, 1))
        rotated = insert_slice(rotated, second, (0, 0, D // 2), (TILE, heads, D // 2), (1, 1, 1))
        q = extract_slice(rotated, (0, 0, 0), (TILE, Q_HEADS, D), (1, 1, 1)).reshape(TILE, Q_HEADS * D)
        k = extract_slice(rotated, (0, Q_HEADS, 0), (TILE, KV_HEADS, D), (1, 1, 1)).reshape(TILE, KV_HEADS * D)
        q_index = tokens[:, None] * (Q_HEADS * D) + tl.arange(0, Q_HEADS * D)[None, :]
        k_index = tokens[:, None] * (KV_HEADS * D) + tl.arange(0, KV_HEADS * D)[None, :]
        tl.store(out_q + q_index, q, mask=valid[:, None])
        tl.store(out_k + k_index, k, mask=valid[:, None])


def qk_norm_rope(qkv, positions, cos_sin, q_weight, k_weight, eps, q_size, kv_size, tile=4):
    dim = q_weight.numel()
    q = torch.empty((qkv.shape[0], q_size), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty((qkv.shape[0], kv_size), device=qkv.device, dtype=qkv.dtype)
    _qk_norm_rope[(get_vectorcore_num(),)](
        qkv, positions, cos_sin, q_weight, k_weight, q, k, qkv.shape[0], tile, q_size // dim, kv_size // dim, dim, eps
    )
    return q, k


def native_qk(qkv, positions, cos_sin, q_weight, k_weight, eps, q_size, kv_size, vendor_rope=False):
    dim = q_weight.numel()
    q, k, _ = qkv.split((q_size, kv_size, kv_size), dim=-1)
    q = torch_npu.npu_rms_norm(q.view(q.shape[0], -1, dim), q_weight, eps)[0].view(q.shape)
    k = torch_npu.npu_rms_norm(k.view(k.shape[0], -1, dim), k_weight, eps)[0].view(k.shape)
    if vendor_rope:
        torch_npu._npu_rotary_embedding(positions, q, k, dim, cos_sin, True)
        return q, k
    return rope_forward_oot(positions, q, k, cos_sin, dim, dim, True)


def measure(fn, iterations=8):
    start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tiles", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--shapes", default="1x135,1x32768,8x32768")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    init_device_properties_triton()
    torch.manual_seed(3061226)
    dim, q_width, kv_width = 128, 2048, 1024
    eps = 1e-6
    inv_freq = 1000000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    theta = torch.arange(32768, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos_sin = torch.cat((theta.cos(), theta.sin()), dim=-1).half().npu()
    weights = [torch.linspace(0.25, 2.5, dim).half().npu(), torch.linspace(2.0, 0.5, dim).half().npu()]
    records = []
    for shape in args.shapes.split(","):
        batch, length = map(int, shape.split("x"))
        qkv = torch.randn((batch * length, q_width + 2 * kv_width), device="npu", dtype=torch.float16)
        positions = torch.arange(length, device="npu").repeat(batch)
        if length == 135:
            positions = positions.flip(0).contiguous()
        params = (qkv, positions, cos_sin, *weights, eps, q_width, kv_width)
        reference = native_qk(*params)
        variants = {
            "reference": lambda params=params: native_qk(*params),
            "vendor_rope": lambda params=params: native_qk(*params, vendor_rope=True),
        }
        variants.update(
            {
                f"fused_tile{tile}": lambda tile=tile, params=params: qk_norm_rope(*params, tile=tile)
                for tile in args.tiles
            }
        )
        samples = {}
        row = dict(batch=batch, length=length, variants={})
        for name, fn in variants.items():
            try:
                result = fn()
                stats = []
                for candidate, expected in zip(result, reference, strict=True):
                    delta = candidate.float() - expected.float()
                    stats.append(
                        dict(
                            max_abs=float(delta.abs().max()),
                            nmse=float(delta.square().sum() / expected.float().square().sum()),
                            different=int((candidate != expected).sum()),
                            elements=expected.numel(),
                        )
                    )
                samples[name] = []
                row["variants"][name] = {"accuracy": stats}
                del result
            except Exception as exc:
                row["variants"][name] = {"error": repr(exc)}
                print("PREFILL_QK_ERROR", batch, length, name, repr(exc), flush=True)
        for rnd in range(7):
            order = list(samples)
            offset = rnd % len(order)
            for name in order[offset:] + order[:offset]:
                samples[name].append(measure(variants[name], 5 if batch > 1 else 8))
        for name, times in samples.items():
            row["variants"][name].update(ms=statistics.median(times), samples_ms=times)
        records.append(row)
        args.output.write_text(json.dumps(records, indent=2) + "\n")
        print("PREFILL_QK", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

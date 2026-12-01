# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Probe installed vendor INT8 prefill contracts; no deployment quality claim."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu
from bench_pspkv_prefill_operators import measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=135)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--scale-mode", choices=("tensor", "head"), default="tensor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(20261127)
    length = args.length
    if args.fixture:
        fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
        tensors = [fixture[name].transpose(0, 1).unsqueeze(0).contiguous().npu() for name in ("query", "key", "value")]
        length = tensors[0].shape[2]
    else:
        tensors = [torch.randn(1, heads, length, 128, device="npu", dtype=torch.float16) * 0.5 for heads in (16, 8, 8)]
    scales = [
        t.float().abs().amax(dim=(0, 2, 3), keepdim=True).clamp_min(1e-7) / 127
        if args.scale_mode == "head"
        else t.float().abs().amax().reshape(1).clamp_min(1e-7) / 127
        for t in tensors
    ]
    quantized = [(t.float() / s).round().clamp(-127, 127).to(torch.int8) for t, s in zip(tensors, scales)]
    mask = torch.triu(torch.ones(2048, 2048, device="npu", dtype=torch.bool), diagonal=1)
    common = dict(
        num_heads=16,
        num_key_value_heads=8,
        input_layout="BNSD",
        scale=128**-0.5,
        actual_seq_lengths=[length],
        actual_seq_lengths_kv=[length],
        atten_mask=mask,
        sparse_mode=3,
    )
    ref = torch_npu.npu_fused_infer_attention_score(*tensors, **common)[0].float()
    records = []
    quantization_nmse = [
        float(((q.float() * s - t.float()).square().sum() / t.float().square().sum().clamp_min(1e-20)).cpu())
        for t, q, s in zip(tensors, quantized, scales)
    ]
    for packed in (False, True):
        if args.scale_mode == "head":
            first = (scales[0] * scales[1].repeat_interleave(2, dim=1)).reshape(-1)
            second = scales[2].repeat_interleave(2, dim=1).reshape(-1) / 127
        else:
            first, second = scales[0] * scales[1], scales[2] / 127
        if packed:
            first, second = [torch_npu.npu_trans_quant_param(s) for s in (first, second)]
        fn = partial(
            torch_npu.npu_fused_infer_attention_score,
            *quantized,
            dequant_scale1=first,
            dequant_scale2=second,
            quant_scale1=torch.full((1,), 127.0, device="npu"),
            **common,
        )
        row = dict(
            length=length,
            packed_dequant_scales=packed,
            scale_mode=args.scale_mode,
            fixture=str(args.fixture),
            input_quantization_nmse=quantization_nmse,
        )
        try:
            actual = fn()[0]
            error = actual.float() - ref
            row.update(
                accepted=True,
                dtype=str(actual.dtype),
                max_abs=float(error.abs().max().cpu()),
                output_nmse=float((error.square().sum() / ref.square().sum().clamp_min(1e-20)).cpu()),
                **measure(fn, 3, 3),
            )
        except Exception as exc:
            row.update(accepted=False, error=str(exc)[:4000])
        records.append(row)
        print(json.dumps(row), flush=True)
    args.output.write_text(
        json.dumps(dict(diagnostic_only=True, prequantization_not_timed=True, records=records), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

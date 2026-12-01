# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Screen causal FP16 prefill operators on the selected NPU, including copies."""

# Each closure is evaluated before advancing to the next shape.
# ruff: noqa: B023

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu


def measure(fn, rounds, iterations):
    for _ in range(2):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        begin = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - begin) * 1000 / iterations)
    return dict(ms=statistics.median(samples), samples_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", default="1x135,1x512,1x32768,8x32768")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--operators", help="Comma-separated subset; default screens every operator")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.manual_seed(20261127)
    mask = torch.triu(torch.ones(2048, 2048, device="npu", dtype=torch.bool), diagonal=1)
    fixtures = torch.load(args.fixture, map_location="cpu", weights_only=True) if args.fixture else None
    records = []
    for shape in args.shapes.split(","):
        batch, length = map(int, shape.split("x"))
        if fixtures is None:
            query = torch.randn(batch * length, 16, 128, dtype=torch.float16, device="npu") * 0.5
            key = torch.randn(batch * length, 8, 128, dtype=torch.float16, device="npu") * 0.5
            value = torch.randn_like(key)
        else:
            query, key, value = [fixtures[name].npu() for name in ("query", "key", "value")]
            assert query.shape[0] == batch * length
        ends = [length * (index + 1) for index in range(batch)]
        scale = query.shape[-1] ** -0.5
        heads, kv_heads = query.shape[1], key.shape[1]

        def infer(inner=0):
            return torch_npu.npu_fused_infer_attention_score(
                query,
                key,
                value,
                num_heads=heads,
                num_key_value_heads=kv_heads,
                input_layout="TND",
                actual_seq_lengths=ends,
                actual_seq_lengths_kv=ends,
                atten_mask=mask,
                sparse_mode=3,
                scale=scale,
                inner_precise=inner,
            )[0]

        def fusion(inner):
            return torch_npu.npu_fusion_attention(
                query,
                key,
                value,
                heads,
                "TND",
                scale=scale,
                keep_prob=1.0,
                atten_mask=mask,
                sparse_mode=3,
                actual_seq_qlen=ends,
                actual_seq_kvlen=ends,
                pre_tockens=2147483647,
                next_tockens=0,
                inner_precise=inner,
            )[0]

        def prompt(center_key=False):
            q, k, v = [
                tensor.reshape(batch, length, tensor.shape[1], 128).transpose(1, 2).contiguous()
                for tensor in (query, key, value)
            ]
            if center_key:
                k = k - k.mean(dim=2, keepdim=True, dtype=torch.float32).to(k.dtype)
            result = torch_npu.npu_prompt_flash_attention(
                q,
                k,
                v,
                num_heads=heads,
                num_key_value_heads=kv_heads,
                input_layout="BNSD",
                actual_seq_lengths=[length] * batch,
                actual_seq_lengths_kv=[length] * batch,
                atten_mask=mask,
                sparse_mode=3,
                scale_value=scale,
            )
            return result.transpose(1, 2).contiguous().reshape_as(query)

        def infer_bnsd():
            q, k, v = [
                tensor.reshape(batch, length, tensor.shape[1], 128).transpose(1, 2).contiguous()
                for tensor in (query, key, value)
            ]
            result = torch_npu.npu_fused_infer_attention_score(
                q,
                k,
                v,
                num_heads=heads,
                num_key_value_heads=kv_heads,
                input_layout="BNSD",
                actual_seq_lengths=[length] * batch,
                actual_seq_lengths_kv=[length] * batch,
                atten_mask=mask,
                sparse_mode=3,
                scale=scale,
            )[0]
            return result.transpose(1, 2).contiguous().reshape_as(query)

        def prompt_bsh():
            q, k, v = [tensor.reshape(batch, length, -1).contiguous() for tensor in (query, key, value)]
            return torch_npu.npu_prompt_flash_attention(
                q,
                k,
                v,
                num_heads=heads,
                num_key_value_heads=kv_heads,
                input_layout="BSH",
                actual_seq_lengths=[length] * batch,
                actual_seq_lengths_kv=[length] * batch,
                atten_mask=mask,
                sparse_mode=3,
                scale_value=scale,
            ).reshape_as(query)

        def chunked(tile):
            if batch != 1:
                raise ValueError("Query-chunk screening currently supports B1 only")
            out = torch.empty_like(query)
            for begin in range(0, length, tile):
                end = min(begin + tile, length)
                part = torch_npu.npu_fused_infer_attention_score(
                    query[begin:end],
                    key[:end],
                    value[:end],
                    num_heads=heads,
                    num_key_value_heads=kv_heads,
                    input_layout="TND",
                    actual_seq_lengths=[end - begin],
                    actual_seq_lengths_kv=[end],
                    atten_mask=mask,
                    sparse_mode=3,
                    scale=scale,
                )[0]
                out[begin:end] = part.reshape(end - begin, heads, 128)
            return out

        expected = infer().reshape_as(query).float()
        torch.npu.synchronize()
        operators = [
            ("infer", infer),
            ("infer_fast1", lambda: infer(1)),
            ("infer_fast2", lambda: infer(2)),
            ("fusion0", lambda: fusion(0)),
            ("fusion1", lambda: fusion(1)),
            ("fusion2", lambda: fusion(2)),
            ("prompt_bnsd_copies_included", prompt),
            ("prompt_centered", lambda: prompt(True)),
            ("infer_bnsd_copies_included", infer_bnsd),
            ("prompt_bsh", prompt_bsh),
            ("chunk1024", lambda: chunked(1024)),
            ("chunk4096", lambda: chunked(4096)),
        ]
        if args.operators:
            selected = set(args.operators.split(","))
            operators = [(name, fn) for name, fn in operators if name in selected]
        for name, operator in operators:
            row = dict(
                batch=batch,
                length=length,
                operator=name,
                fixture=str(args.fixture),
                key_centering=name == "prompt_centered",
            )
            try:
                actual = operator().reshape_as(query).float()
                delta = actual - expected
                row.update(
                    max_abs=float(delta.abs().max().cpu()),
                    nmse=float((delta.square().sum() / expected.square().sum().clamp_min(1e-20)).cpu()),
                    finite=bool(actual.isfinite().all().cpu()),
                )
                try:
                    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.01)
                    row["elementwise_close"] = True
                except AssertionError as exc:
                    row.update(elementwise_close=False, accuracy_error=str(exc)[:1500])
                row.update(
                    passed=row["elementwise_close"] and row["finite"], **measure(operator, args.rounds, args.iterations)
                )
            except Exception as exc:
                row.update(passed=False, error=str(exc)[:3000])
            records.append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(records=records), indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

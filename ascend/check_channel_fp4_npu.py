# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Finite FP4 with sequence-wide independent K/V channel calibration."""

# Each callback is consumed before advancing to the next fixture.
# ruff: noqa: B023

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops
from vllm.v1.attention.backends.psp_kv_ascend_ops import (
    _tile_permutation,
    packed_lookup_tables,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-file", type=Path, required=True)
    parser.add_argument("--cube-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument("--tail-tokens", type=int, default=128, choices=(128, 256, 512))
    parser.add_argument("--lengths", default="3,135,8192")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--query-heads", type=int, default=28)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("finite_codec", args.reference_file)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    torch.set_num_threads(2)
    torch.manual_seed(20261027)
    torch.npu.set_device(0)
    native = load_native_fp8_ops()
    torch.ops.load_library(str(args.cube_library))
    byte = torch.arange(256, dtype=torch.int32)
    nibble = torch.stack((byte & 15, byte >> 4), -1).flatten().to(torch.uint8)
    permutation = torch.cat(
        (
            _tile_permutation(torch.device("cpu"), 128),
            reference.decode_finite_e2m1(nibble).view(torch.int32),
        )
    ).npu()
    e4, e5, _ = packed_lookup_tables(torch.device("npu:0"))
    rows = []
    assert args.query_heads % 4 == 0
    group = args.query_heads // 4
    for length in map(int, args.lengths.split(",")):
        pages = (length + 127) // 128
        physical = torch.randperm(pages)
        slots_cpu = (physical[:, None] * 128 + torch.arange(128)).flatten()[:length]
        projection = torch.randn(length, 36, 128).bfloat16()
        projection[:, 28:32] += 40
        projection[:, 32:, 64] += 100
        data = projection.npu()
        k, v = data[:, 28:32], data[:, 32:]
        center_cpu = projection[:, 28:32].float().mean(0)
        center = center_cpu.npu()
        kc = projection[:, 28:32].float() - center_cpu
        vc = projection[:, 32:].float()
        scales_cpu = (
            torch.stack((kc.abs().amax(0), vc.abs().amax(0)), 1).clamp_min(1e-7) / 6
        )
        scales = scales_cpu.npu()
        offsets = torch.arange(pages, dtype=torch.int32, device="npu") * 4 * 128 * 64
        codes = torch.full((pages,), 3, dtype=torch.uint8, device="npu")
        slots = slots_cpu.npu()
        keys = torch.full((pages * 4 * 128 * 64,), 85, dtype=torch.uint8, device="npu")
        values = keys.clone()
        native.strategy_scatter_prefill_vec(
            k, v, keys, values, slots, offsets, scales, 3, True, center
        )
        restored, normalized_values = [], []
        for original, scale, cache in (
            (kc, scales_cpu[:, 0], keys),
            (vc, scales_cpu[:, 1], values),
        ):
            expected = reference.encode_finite_e2m1(original / scale)
            actual = (
                cache.cpu()
                .view(pages, 4, 128, 64)
                .permute(0, 2, 1, 3)
                .reshape(-1, 4, 64)[slots_cpu]
            )
            # A2 vector division may differ from CPU FP32 division by 1 ulp
            # at an E2M1 midpoint. The codec itself has a separate exhaustive
            # RNE test. Here allow only that midpoint ambiguity, not arbitrary
            # adjacent codes or a relaxed attention tolerance.
            actual_nibbles = torch.stack((actual & 15, actual >> 4), -1).flatten(-2)
            actual_values = reference.decode_finite_e2m1(actual_nibbles)
            normalized_values.append(actual_values)
            nearest = reference.decode_finite_e2m1(expected)
            normalized = original / scale
            tolerance = (
                2 * torch.finfo(torch.float32).eps * normalized.abs().clamp_min(1)
            )
            assert torch.all(
                (actual_values - normalized).abs()
                <= (nearest - normalized).abs() + tolerance
            )
            decoded = actual_values * scale
            if args.residual and len(restored) == 0:
                decoded = decoded + center_cpu
            restored.append(decoded.bfloat16().float())
        tail_keys = tail_values = None
        if args.residual:
            cpu_tails = []
            window = args.tail_tokens
            logical_positions = torch.arange(max(0, length - window), length)
            positions = logical_positions % window
            for raw in (projection[:, 28:32], projection[:, 32:]):
                tail = torch.zeros(4, window, 128, dtype=torch.bfloat16)
                tail[:, positions] = raw[-len(positions) :].transpose(0, 1)
                cpu_tails.append(tail)
            tail_keys, tail_values = (
                torch.zeros_like(x, device="npu") for x in cpu_tails
            )
            native.quant_store_tail(
                k[-len(positions) :],
                v[-len(positions) :],
                logical_positions.npu(),
                tail_keys,
                tail_values,
            )
            for actual, previous in zip((tail_keys, tail_values), cpu_tails):
                torch.testing.assert_close(actual.cpu(), previous, atol=0, rtol=0)
            restored[0][-len(positions) :] = projection[
                -len(positions) :, 28:32
            ].float()
            restored[1][-len(positions) :] = projection[-len(positions) :, 32:].float()
        q = torch.randn(1, args.query_heads, 128).bfloat16()
        query, output = q.npu(), torch.empty_like(q, device="npu")
        table = physical.int().npu()[None]
        lengths = torch.tensor([length], dtype=torch.int32, device="npu")
        workspace = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="npu")

        def call():
            torch.ops.psp_kv_ascend_cube.attention(
                query,
                keys,
                values,
                table,
                lengths,
                codes,
                offsets,
                scales,
                e4,
                e5,
                permutation,
                output,
                workspace,
                4,
                128**-0.5,
                *((None, center, tail_keys, tail_values) if args.residual else ()),
            )

        for _ in range(3):
            call()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            call()
        graph.replay()
        rk, rv = (x.repeat_interleave(group, 1) for x in restored)
        prob = torch.einsum("hd,lhd->hl", q[0].float(), rk).mul(128**-0.5).softmax(-1)
        expected = torch.einsum("hl,lhd->hd", prob, rv)
        error = (output.cpu().float()[0] - expected).abs().max().item()
        torch.testing.assert_close(
            output.cpu().float()[0], expected, atol=0.03, rtol=0.02
        )
        rows.append({"length": length, "max_abs_error": error, "passed": True})
        if args.profile and length == 8192:
            from check_nvidia_strategies_npu import measure_graph

            rows[-1]["decode_graph"] = measure_graph(call, 10)
        if args.residual:
            # Identity RoPE isolates the fused writer's original BF16 tail
            # from its centered/quantized historical payload.
            pos = torch.tensor([length - 1], dtype=torch.int64, device="npu")
            rotation = torch.cat(
                (torch.ones(length, 64), torch.zeros(length, 64)), -1
            ).npu()
            new_k = (projection[-1:, 28:32].float() + 0.5).bfloat16().npu()
            new_v = (projection[-1:, 32:].float() - 0.125).bfloat16().npu()
            native.strategy_rope_scatter(
                query,
                new_k,
                new_v,
                pos,
                rotation,
                keys,
                values,
                slots[-1:],
                codes,
                offsets,
                scales,
                True,
                center,
                tail_keys,
                tail_values,
            )
            if args.profile and length == 8192:

                def write(tail_args):
                    native.strategy_rope_scatter(
                        query,
                        new_k,
                        new_v,
                        pos,
                        rotation,
                        keys,
                        values,
                        slots[-1:],
                        codes,
                        offsets,
                        scales,
                        True,
                        center,
                        *tail_args,
                    )

                rows[-1]["writer_with_tail_graph"] = measure_graph(
                    lambda: write((tail_keys, tail_values)), 10
                )
                rows[-1]["writer_without_tail_graph"] = measure_graph(
                    lambda: write(()), 10
                )
            for actual, previous, new in zip(
                (tail_keys, tail_values), cpu_tails, (new_k, new_v)
            ):
                previous[:, (length - 1) % window] = new[0].cpu()
                torch.testing.assert_close(actual.cpu(), previous, atol=0, rtol=0)
            restored[0][-1] = new_k[0].cpu().float()
            restored[1][-1] = new_v[0].cpu().float()
            graph.replay()
            rk, rv = (x.repeat_interleave(group, 1) for x in restored)
            prob = (
                torch.einsum("hd,lhd->hl", q[0].float(), rk).mul(128**-0.5).softmax(-1)
            )
            expected = torch.einsum("hl,lhd->hd", prob, rv)
            torch.testing.assert_close(
                output.cpu().float()[0], expected, atol=0.03, rtol=0.02
            )
            # Metadata caches are private to one invocation, not one captured
            # graph. A new request can update scales in place before replay.
            scales.mul_(0.5)
            refreshed = []
            for stream in (0, 1):
                decoded = normalized_values[stream] * (scales_cpu[:, stream] * 0.5)
                if stream == 0:
                    decoded += center_cpu
                decoded = decoded.bfloat16().float()
                decoded[-len(positions) :] = (
                    cpu_tails[stream][:, positions].transpose(0, 1).float()
                )
                refreshed.append(decoded.repeat_interleave(group, 1))
            graph.replay()
            prob = (
                torch.einsum("hd,lhd->hl", q[0].float(), refreshed[0])
                .mul(128**-0.5)
                .softmax(-1)
            )
            expected = torch.einsum("hl,lhd->hd", prob, refreshed[1])
            torch.testing.assert_close(
                output.cpu().float()[0], expected, atol=0.03, rtol=0.02
            )
    args.output.write_text(
        json.dumps(
            {"passed": True, "tail_tokens": args.tail_tokens, "cases": rows}, indent=2
        )
    )


if __name__ == "__main__":
    main()

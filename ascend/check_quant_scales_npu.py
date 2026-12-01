# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU byte oracle for live FP8 scale growth, grouping and graph replay."""

# Callbacks complete before advancing to the next precision/group.
# ruff: noqa: B023

import argparse
import json
import math
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops
from vllm.v1.attention.backends.psp_kv_ascend_ops import packed_lookup_tables
from vllm.v1.attention.backends.psp_kv_ascend_strategy import strategy_tile_permutation


def power_scale(maximum, code):
    if maximum <= 0:
        return 1.0
    return 2.0 ** math.ceil(
        math.log2(max(maximum / (57344 if code == 2 else 240), 1e-12))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=259, type=int)
    parser.add_argument("--exact-scale", action="store_true")
    parser.add_argument("--cube-library", required=True, type=Path)
    args = parser.parse_args()
    options = (False,) if args.exact_scale else ()

    def f32(value):
        return torch.tensor(value, dtype=torch.float32).item()

    def choose_scale(maximum, code):
        if not args.exact_scale:
            return power_scale(maximum, code)
        return (
            max(f32(maximum / (57344 if code == 2 else 240)), 1e-12)
            if maximum > 0
            else 1.0
        )

    def normalize(source, chosen):
        # The production encoder multiplies by an FP32 scalar reciprocal.
        # Division can select the other neighbour at FP8 midpoint ties.
        return source * f32(1.0 / chosen)

    torch.set_num_threads(2)
    torch.manual_seed(20261028)
    torch.npu.set_device(0)
    native = load_native_fp8_ops()
    torch.ops.load_library(str(args.cube_library))
    e4, e5, _ = packed_lookup_tables(torch.device("npu:0"))
    tables = torch.tensor([[7, 1, 9, 3, 11, 13], [2, 6, 0, 5, 8, 14]])
    pages, heads, dim = 16, 4, 128
    results = []
    permutation = strategy_tile_permutation(torch.device("npu:0"))
    workspace = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="npu")
    table_npu = tables.int().npu()
    for code in (1, 2):
        dtype = torch.float8_e4m3fn if code == 1 else torch.float8_e5m2
        limit = 448 if code == 1 else 57344

        def encode(real):
            return real.clamp(-limit, limit).to(dtype).view(torch.uint8)

        for group in (128, 64, 32):
            for independent in (False, True):
                groups = 128 // group
                scales = torch.zeros(pages, heads, 2, groups, 16, device="npu")
                centers = torch.zeros(pages, heads, dim, device="npu")
                offsets = torch.arange(pages, dtype=torch.int32, device="npu") * 65536
                caches = [
                    torch.full((pages * 65536,), 85, dtype=torch.uint8, device="npu")
                    for _ in range(2)
                ]
                expected = [x.cpu().view(pages, heads, 128, dim) for x in caches]
                scale_cpu = torch.zeros(pages, heads, 2, groups)
                center_cpu = []
                current_lengths = [3, 135]
                attention_errors = []
                for seq, count in enumerate((3, 135)):
                    k = (torch.randn(count, heads, dim) * 0.125 + seq * 0.5).bfloat16()
                    v = (
                        torch.randn(count, heads, dim)
                        * torch.tensor([0.001, 0.1, 1.0, 10.0])[None, :, None]
                    ).bfloat16()
                    center = k.float().mean(0)
                    center_cpu.append(center)
                    centers[int(tables[seq, 0])].copy_(center)
                    slots_cpu = (
                        tables[seq, : (count + 127) // 128, None] * 128
                        + torch.arange(128)
                    ).flatten()[:count]
                    slots = slots_cpu.npu()
                    kn, vn = k.npu(), v.npu()
                    native.quant_prefill_scales(
                        kn,
                        vn,
                        slots,
                        scales,
                        center.npu(),
                        code,
                        group,
                        independent,
                        *options,
                    )
                    native.strategy_scatter_prefill_vec(
                        kn,
                        vn,
                        *caches,
                        slots,
                        offsets,
                        scales,
                        code,
                        False,
                        center.npu(),
                    )
                    for first in range(0, count, group):
                        page, row = divmod(int(slots_cpu[first]), 128)
                        length = min(group, count - first)
                        sources = (
                            k[first : first + length].float() - center,
                            v[first : first + length].float(),
                        )
                        maxima = [x.abs().amax((0, 2)) for x in sources]
                        for stream, source in enumerate(sources):
                            for head in range(heads):
                                maximum = (
                                    maxima[stream][head]
                                    if independent
                                    else max(x[head] for x in maxima)
                                )
                                chosen = choose_scale(float(maximum), code)
                                scale_cpu[page, head, stream, row // group] = chosen
                                expected[stream][page, head, row : row + length] = (
                                    encode(normalize(source[:, head], chosen))
                                )

                def check():
                    torch.testing.assert_close(
                        scales[..., 0].cpu(), scale_cpu, rtol=0, atol=0
                    )
                    for actual, oracle in zip(caches, expected):
                        torch.testing.assert_close(
                            actual.cpu().view_as(oracle), oracle, rtol=0, atol=0
                        )
                    query_cpu = torch.randn(2, 28, dim).bfloat16()
                    query = query_cpu.npu()
                    output = torch.empty_like(query)
                    torch.ops.psp_kv_ascend_cube.attention(
                        query,
                        *caches,
                        table_npu,
                        torch.tensor(current_lengths, dtype=torch.int32, device="npu"),
                        torch.full((pages,), code, dtype=torch.uint8, device="npu"),
                        offsets,
                        scales,
                        e4,
                        e5,
                        permutation,
                        output,
                        workspace,
                        4,
                        dim**-0.5,
                    )
                    reference, magnitudes = [], []
                    for seq, length in enumerate(current_lengths):
                        decoded = []
                        for stream in (0, 1):
                            scale = scale_cpu[:, :, stream].repeat_interleave(
                                group, dim=2
                            )
                            dense = (
                                (
                                    expected[stream].view(dtype).float()
                                    * scale[..., None]
                                )
                                .bfloat16()
                                .float()
                            )
                            dense = (
                                dense[tables[seq]]
                                .permute(0, 2, 1, 3)
                                .reshape(-1, heads, dim)[:length]
                            )
                            decoded.append(dense.repeat_interleave(7, dim=1))
                        scores = (
                            torch.einsum(
                                "hd,thd->ht", query_cpu[seq].float(), decoded[0]
                            )
                            * dim**-0.5
                        )
                        reference.append(
                            torch.einsum("ht,thd->hd", scores.softmax(-1), decoded[1])
                        )
                        magnitudes.append(
                            torch.einsum(
                                "ht,thd->hd", scores.softmax(-1), decoded[1].abs()
                            )
                        )
                    reference = torch.stack(reference)
                    actual = output.cpu().float()
                    # The common Cube path uses BF16 unnormalized P and BF16
                    # output. A fixed 0.02 absolute tolerance is inappropriate
                    # for adversarial V outliers in the hundreds/thousands.
                    # Bound error by weighted |V|, including cancellation, and
                    # separately require small aggregate relative error.
                    bound = 4 * 2**-8 * torch.stack(magnitudes) + 0.002
                    error = (actual - reference).abs()
                    relative = (actual - reference).norm() / reference.norm().clamp_min(
                        1e-12
                    )
                    assert actual.isfinite().all() and relative < 0.01, float(relative)
                    assert (error <= bound).all(), float((error / bound).max())
                    attention_errors.append(float(relative))

                check()
                keys = torch.zeros(2, heads, dim, dtype=torch.bfloat16, device="npu")
                values = torch.zeros_like(keys)
                slots = torch.full((2,), -1, dtype=torch.int64, device="npu")
                owners = torch.zeros(2, dtype=torch.int32, device="npu")
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    native.quant_decode_scatter(
                        keys,
                        values,
                        *caches,
                        slots,
                        offsets,
                        scales,
                        centers,
                        owners,
                        e4 if code == 1 else e5,
                        code,
                        group,
                        independent,
                        *options,
                    )
                growths = 0
                for step in range(args.steps):
                    order = [0, 1] if step % 2 == 0 else [1, 0]
                    ks, vs, positions, firsts = [], [], [], []
                    for seq in order:
                        position = (3 if seq == 0 else 135) + step
                        current_lengths[seq] = position + 1
                        physical = int(tables[seq, position // 128])
                        within = position % 128
                        # Very different K/V ranges and sudden late outliers.
                        amplitude = (
                            16.0
                            if within % group == group - 1
                            else (0.001 if within % group < 4 else 0.125)
                        )
                        k = (
                            center_cpu[seq] + torch.randn(heads, dim) * amplitude
                        ).bfloat16()
                        v = (
                            torch.randn(heads, dim)
                            * amplitude
                            * torch.tensor([0.01, 0.1, 1.0, 10.0])[:, None]
                        ).bfloat16()
                        sources = (k.float() - center_cpu[seq], v.float())
                        maxima = [x.abs().amax(1) for x in sources]
                        for stream, source in enumerate(sources):
                            for head in range(heads):
                                old = (
                                    0
                                    if within % group == 0
                                    else float(
                                        scale_cpu[
                                            physical, head, stream, within // group
                                        ]
                                    )
                                )
                                maximum = (
                                    maxima[stream][head]
                                    if independent
                                    else max(x[head] for x in maxima)
                                )
                                chosen = old
                                if old <= 0:
                                    chosen = choose_scale(float(maximum), code)
                                elif maximum > old * limit:
                                    ratio = f32(
                                        choose_scale(float(maximum), code) / old
                                    )
                                    chosen = f32(
                                        old * 2.0 ** math.ceil(math.log2(ratio))
                                    )
                                if old > 0 and chosen != old:
                                    lo = within // group * group
                                    previous = expected[stream][
                                        physical, head, lo:within
                                    ]
                                    restored = previous.view(dtype).float() * (
                                        old / chosen
                                    )
                                    expected[stream][physical, head, lo:within] = (
                                        encode(restored)
                                    )
                                    growths += 1
                                scale_cpu[physical, head, stream, within // group] = (
                                    chosen
                                )
                                expected[stream][physical, head, within] = encode(
                                    normalize(source[head], chosen)
                                )
                        ks.append(k)
                        vs.append(v)
                        positions.append(physical * 128 + within)
                        firsts.append(int(tables[seq, 0]))
                    keys.copy_(torch.stack(ks))
                    values.copy_(torch.stack(vs))
                    slots.copy_(torch.tensor(positions, device="npu"))
                    owners.copy_(torch.tensor(firsts, dtype=torch.int32, device="npu"))
                    graph.replay()
                    if (
                        step in (0, 1, 15, 31, 63, 127, 128, 255, 258)
                        or step == args.steps - 1
                    ):
                        check()
                # Invalid rows must not change a live request's metadata.
                previous = scales.cpu()
                slots.fill_(-1)
                owners.fill_(int(tables[0, 0]))
                graph.replay()
                torch.testing.assert_close(scales.cpu(), previous, rtol=0, atol=0)
                check()
                row = {
                    "code": code,
                    "group": group,
                    "independent": independent,
                    "exact_scale": args.exact_scale,
                    "decode_steps": args.steps,
                    "scale_growths": growths,
                    "byte_exact": True,
                    "padded_row_isolation": True,
                    "max_attention_relative_l2": max(attention_errors),
                }
                results.append(row)
                print(row, flush=True)
                args.output.write_text(
                    json.dumps({"complete": False, "cases": results}, indent=2)
                )
    args.output.write_text(json.dumps({"complete": True, "cases": results}, indent=2))


if __name__ == "__main__":
    main()

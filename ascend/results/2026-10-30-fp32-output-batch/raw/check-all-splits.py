# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check and time fused FP16-storage/FP32-compute Vector attention."""

# Callbacks are captured and consumed before advancing the fixture.
# ruff: noqa: B023

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def measure(function, eager=False):
    for _ in range(3):
        function()
    torch.npu.synchronize()
    replay = function
    if not eager:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            function()
        replay = graph.replay
    samples = []
    for _ in range(5):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        start.record()
        for _ in range(10):
            replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 10)
    return {"median_ms": statistics.median(samples), "rounds_ms": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--benchmark-cases",
        default="8192:1,8192:16,32768:4,131072:1",
        help="Comma-separated length:batch pairs for --benchmark",
    )
    parser.add_argument("--benchmark-extra-capacity", type=int, default=0)
    parser.add_argument("--benchmark-splits", default="1,4,16,32")
    parser.add_argument("--check-splits", default="1,4")
    parser.add_argument("--backend", choices=("vector", "cube"), default="vector")
    parser.add_argument("--cube-partials-mib", type=int, default=96)
    parser.add_argument("--vendor-baselines", action="store_true")
    parser.add_argument("--eager-benchmark", action="store_true")
    args = parser.parse_args()
    benchmark_splits = [int(n) for n in args.benchmark_splits.split(",")]
    check_splits = [int(n) for n in args.check_splits.split(",")]
    if any(n < 1 or n > 32 for n in benchmark_splits + check_splits):
        parser.error("splits must be in [1,32]")
    if args.benchmark_extra_capacity < 0:
        parser.error("extra capacity must be nonnegative")
    if args.benchmark_extra_capacity and (not args.benchmark or args.vendor_baselines):
        parser.error("extra capacity requires a benchmark without vendor baselines")
    if args.vendor_baselines and not args.eager_benchmark:
        parser.error("vendor baselines require --eager-benchmark on this toolchain")
    torch.set_num_threads(2)
    torch.manual_seed(20261029)
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.ops.load_library(str(args.library))
    operator = getattr(torch.ops, f"psp_kv_fp32_{args.backend}").attention
    sensitive_q = torch.zeros(1, 4, 128, device="npu")
    sensitive_k = torch.zeros(1, 128, 16, device="npu")
    sensitive_q[:, :, :2] = 1
    sensitive_k[:, 0] = 1 + 2**-12
    sensitive_k[:, 1] = -1
    sensitive_output = torch.bmm(sensitive_q, sensitive_k).cpu()
    assert torch.equal(sensitive_output, torch.full_like(sensitive_output, 2**-12))
    cases = []
    report = {"cases": cases, "passed": False, "eager": args.eager_benchmark}
    fixtures = [(n, 2) for n in (3, 31, 32, 33, 63, 64, 65, 127, 128, 135, 4096)]
    if args.benchmark:
        fixtures = [
            tuple(map(int, case.split(":"))) for case in args.benchmark_cases.split(",")
        ]
        if any(len(case) != 2 or min(case) < 1 for case in fixtures):
            parser.error("benchmark cases must have positive length:batch pairs")
    else:
        fixtures.append((131072, 1))
    for length, batch in fixtures:
        cap = (length + args.benchmark_extra_capacity + 127) // 128 * 128
        q = torch.randn(batch, 32, 128, device="npu")
        k = torch.randn(batch, 8, cap, 128, device="npu")
        v = torch.randn(batch, 8, 128, cap, device="npu")
        if args.backend == "cube":
            v = v.transpose(-1, -2).contiguous()
        counts = [length] * batch
        if not args.benchmark and batch > 1:
            counts[-1] = max(1, length // 3)
        lengths = torch.tensor(counts, dtype=torch.int32, device="npu")
        output = torch.empty_like(q)
        row = {"length": length, "batch": batch, "capacity": cap, "modes": []}
        if args.benchmark:
            # Keep the original layout for the efficient Torch baseline.
            v_original = (
                v.transpose(-1, -2).contiguous() if args.backend == "vector" else v
            )

            def grouped_bmm():
                query = q.reshape(batch * 8, 4, 128)
                keys = k.reshape(batch * 8, cap, 128)
                values = v_original.reshape(batch * 8, cap, 128)
                scores = torch.bmm(query, keys.transpose(1, 2)) * 128**-0.5
                if length < cap:
                    scores[:, :, length:] = -torch.inf
                probabilities = scores.softmax(-1)
                return torch.bmm(probabilities, values)

            row["torch_fp32_grouped_bmm"] = measure(grouped_bmm, args.eager_benchmark)
            if args.vendor_baselines:
                import torch_npu

                def vendor_attention():
                    return torch_npu.npu_fusion_attention(
                        q.unsqueeze(2),
                        k,
                        v_original,
                        32,
                        "BNSD",
                        scale=128**-0.5,
                        keep_prob=1.0,
                    )[0]

                try:
                    row["vendor_fp32_fusion_attention"] = measure(
                        vendor_attention, args.eager_benchmark
                    )
                except RuntimeError as exc:
                    row["vendor_fp32_fusion_attention_error"] = str(exc)
        for dtype in (torch.float32, torch.float16):
            kk, vv = k.to(dtype), v.to(dtype)
            if args.benchmark and dtype == torch.float16:
                v_half_original = v_original.half()

                def materialized_bmm():
                    query = q.reshape(batch * 8, 4, 128)
                    keys = kk.float().reshape(batch * 8, cap, 128)
                    values = v_half_original.float().reshape(batch * 8, cap, 128)
                    scores = torch.bmm(query, keys.transpose(1, 2)) * 128**-0.5
                    if length < cap:
                        scores[:, :, length:] = -torch.inf
                    probabilities = scores.softmax(-1)
                    return torch.bmm(probabilities, values)

                row["torch_fp16_materialized_bmm"] = measure(
                    materialized_bmm, args.eager_benchmark
                )
            if not args.benchmark:
                for i, count in enumerate(counts):
                    kk[i, :, count:].fill_(float("nan"))
                    if args.backend == "vector":
                        vv[i, :, :, count:].fill_(float("nan"))
                    else:
                        vv[i, :, count:].fill_(float("nan"))
            reference = None
            if not args.benchmark:
                qcpu = q.cpu().double().view(batch, 8, 4, 128)
                kc = kk[:, :, :length].cpu().double()
                vc = (
                    (
                        vv[:, :, :, :length].transpose(-1, -2)
                        if args.backend == "vector"
                        else vv[:, :, :length]
                    )
                    .cpu()
                    .double()
                )
                references = []
                for i, count in enumerate(counts):
                    logits = (
                        torch.einsum("hgd,htd->hgt", qcpu[i], kc[i, :, :count])
                        * 128**-0.5
                    )
                    references.append(
                        torch.einsum(
                            "hgt,htd->hgd", logits.softmax(-1), vc[i, :, :count]
                        ).reshape(32, 128)
                    )
                reference = torch.stack(references)
            for splits in benchmark_splits if args.benchmark else check_splits:
                partial_count = batch * 32 * splits * 144
                scratch = torch.empty(
                    max(partial_count, 128 * 1024 * 1024 // 4)
                    if args.backend == "cube"
                    else partial_count,
                    device="npu",
                )

                def call():
                    operator(q, kk, vv, lengths, output, scratch, splits, 128**-0.5)

                call()
                actual = output.cpu().double()
                error = (
                    (actual - reference).abs().max().item()
                    if reference is not None
                    else None
                )
                if reference is not None:
                    if not torch.allclose(actual, reference, atol=3e-6, rtol=3e-5):
                        args.output.with_suffix(".debug.json").write_text(
                            json.dumps(
                                {
                                    "length": length,
                                    "dtype": str(dtype),
                                    "splits": splits,
                                    "errors": (actual - reference)
                                    .abs()
                                    .amax(-1)
                                    .tolist(),
                                    "actual": actual[0, :4, :8].tolist(),
                                    "expected": reference[0, :4, :8].tolist(),
                                    "partials": scratch[
                                        args.cube_partials_mib
                                        * 1024
                                        * 1024
                                        // 4 : args.cube_partials_mib * 1024 * 1024 // 4
                                        + partial_count
                                    ]
                                    .cpu()
                                    .reshape(batch, 32, splits, 144)[0, :4, :, :20]
                                    .tolist()
                                    if args.backend == "cube"
                                    else scratch.cpu()
                                    .reshape(batch, 32, splits, 144)[0, :4, :, :20]
                                    .tolist(),
                                },
                                indent=2,
                            )
                        )
                    torch.testing.assert_close(actual, reference, atol=3e-6, rtol=3e-5)
                assert actual.isfinite().all()
                entry = {"dtype": str(dtype), "splits": splits, "max_abs_error": error}
                if args.benchmark:
                    entry["timing"] = measure(call, args.eager_benchmark)
                row["modes"].append(entry)
        cases.append(row)
        args.output.write_text(json.dumps(report, indent=2))
        print(length, batch, row["modes"], flush=True)
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

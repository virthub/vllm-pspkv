# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Matched Cube storage/compute ablation with real per-page precision selection."""

import argparse
import gc
import hashlib
import json
import statistics
import time
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture, elapsed
from bench_pspkv_decode import make_vendor_run
from verify_pspkv_mixed import load_apis


def reconstruct(api, cache):
    """Untimed reference: exact selected cache values rounded to FP16."""
    half = api.make_mixed_cache(cache.pages, cache.kv_heads, cache.key.device)
    values = []
    quantized = cache.formats[..., 0, None, None] == 1
    for source, scales, target in (
        (cache.key, cache.key_scales, half.key),
        (cache.value, cache.value_scales, half.value),
    ):
        dense_half = source.view(torch.float16).view(cache.pages, cache.kv_heads, 128, 128)
        raw = source.view(torch.int8).view(cache.pages, cache.kv_heads, 32768)[..., :16384]
        dense_quant = (raw.reshape_as(dense_half).float() * scales[:, :, None, :]).half()
        result = torch.where(quantized, dense_quant, dense_half).contiguous()
        target.copy_(result.view(torch.uint8).reshape(-1))
        values.append(result.permute(0, 2, 1, 3).contiguous())
    return half, values


def one_case(args, base, api, batch, length):
    torch.manual_seed(513)
    heads, group = args.kv_heads, args.group
    pages_per_request = (length + 127) // 128
    pages = batch * pages_per_request
    cache = api.make_mixed_cache(pages, heads, torch.device("npu:0"))
    key = torch.randn(batch * length, heads, 128, dtype=torch.float16, device="npu")
    value = torch.randn_like(key) * 0.5
    if args.synthetic_mixture:
        # Explicit synthetic fixture: one quarter of page/heads are exactly
        # representable. The other half remain subject to the same NMSE gate.
        for which, data in enumerate((key, value)):
            view = data.view(batch, pages_per_request, 128, heads, 128)
            view[:, ::2, :, ::2, :].fill_(1.0 if which == 0 else 0.5)
    tables = torch.randperm(pages, device="npu").view(batch, pages_per_request).int()
    slots = (tables.reshape(-1, 1) * 128 + torch.arange(128, device="npu")).reshape(-1).int()
    closing = slots[127::128].contiguous()
    write_status = torch.empty(batch * length, heads, 8, dtype=torch.int32, device="npu")
    policy = api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, args.kv_nmse)
    torch.npu.synchronize()
    start = time.perf_counter()
    api.mixed_write(key, value, slots, closing, cache, write_status, policy)
    torch.npu.synchronize()
    writer_seconds = time.perf_counter() - start
    assert not write_status.cpu().any()
    stats = api.snapshot_statistics(cache, dict.fromkeys(range(pages), 128))
    assert stats["int8_page_heads"] + stats["fp16_page_heads"] == pages * heads
    if args.synthetic_mixture and args.kv_nmse >= 1e-7:
        minimum_int8 = batch * ((pages_per_request + 1) // 2) * ((heads + 1) // 2)
        assert stats["int8_page_heads"] >= minimum_int8, "Exactly representable fixture failed KV selection"
    half_cache, dense = reconstruct(api, cache)
    q = torch.randn(batch, heads * group, 128, dtype=torch.float16, device="npu")
    lengths = torch.full((batch,), length, dtype=torch.int32, device="npu")
    resources, runs, workspaces, eager_runs = [], {}, {}, {}
    configs = [
        ("same_cube_fp16", half_cache, api.MixedComputePolicy(False)),
        ("selected_int8_fp16_math", cache, api.MixedComputePolicy(False)),
        ("selected_int8_native_qk", cache, api.MixedComputePolicy(True, args.q_nmse)),
    ]
    if args.int8_pv:
        configs.append(
            ("selected_int8_native_qk_pv", cache, api.MixedComputePolicy(True, args.q_nmse, True, args.p_nmse))
        )
    if args.int8_pair:
        configs.append(
            ("selected_int8_pair_qk", cache, api.MixedComputePolicy(True, args.q_nmse, False, args.p_nmse, 2))
        )
        if args.int8_pv:
            configs.append(
                ("selected_int8_pair_qk_pv", cache, api.MixedComputePolicy(True, args.q_nmse, True, args.p_nmse, 2))
            )
    packed_cache = None
    for optimization in args.optimizations.split(",") if args.optimizations else ():
        compute = api.MixedComputePolicy(True, args.q_nmse, True, args.p_nmse, 2, optimization)
        quad_trace_mask = api.MIXED_QUAD_FLAG | api.MIXED_CUBE_STAGE_FLAG
        # Pure FP16 dispatches to a different grouped kernel, which has no
        # Quad trace records. Untraced baseline controls remain in configs.
        if compute.optimization_flags & quad_trace_mask != quad_trace_mask:
            configs.append(
                (
                    f"same_cube_fp16_{optimization}",
                    half_cache,
                    api.MixedComputePolicy(False, args.q_nmse, False, args.p_nmse, 2, optimization),
                )
            )
        current = cache
        if compute.packed_value:
            if packed_cache is None:
                packed_cache = api.make_mixed_cache(pages, heads, cache.key.device, packed_value=True)
                api.mixed_write(key, value, slots, closing, packed_cache, write_status, policy)
                assert not write_status.cpu().any()
                assert torch.equal(cache.formats.cpu(), packed_cache.formats.cpu())
            current = packed_cache
        configs.append((f"selected_int8_pair_qk_pv_{optimization}", current, compute))
    for label, current, compute in configs:
        ws = api.make_mixed_cube_workspace(q, heads, args.splits, policy=compute, max_pages=tables.shape[1])
        run = lambda ws=ws, current=current, compute=compute: api.mixed_cube_decode(
            q, lengths, tables, current, ws, compute
        )
        graph = capture(run)
        eager_runs[label] = run
        resources.append(graph)
        workspaces[label] = ws
        runs[label] = graph.replay
    plain_ws = base.make_decode_workspace(q, args.splits)
    vector = lambda: api.mixed_decode(q, lengths, tables, cache, plain_ws)
    graph = capture(vector)
    resources.append(graph)
    runs["selected_vector"] = graph.replay
    ones = torch.ones(heads, 128, device="npu")
    zeros = torch.zeros_like(ones)
    vendor_inputs = [q, *dense, ones, zeros, ones, zeros, lengths, tables]
    vendor = make_vendor_run(vendor_inputs, False, length)
    graph = capture(vendor)
    resources.append(graph)
    runs["stock_fia_fp16"] = graph.replay
    reference = vendor().cpu()
    errors = {}
    for label, run in runs.items():
        run()
        torch.npu.synchronize()
        output = (
            plain_ws.output
            if label == "selected_vector"
            else (workspaces[label].decode.output if label != "stock_fia_fp16" else vendor())
        )
        errors[label] = float((output.cpu().float() - reference.float()).abs().max())
        torch.testing.assert_close(output.cpu(), reference, atol=0.04, rtol=0.04, msg=label)
    diagnostics = {name: api.cube_diagnostics(ws) for name, ws in workspaces.items()}
    layout_control = "selected_int8_pair_qk_pv_group4_q_publish_row_bounds"
    if layout_control in workspaces:
        for name in (f"{layout_control}_packed_v", f"{layout_control}_q_batch", f"{layout_control}_q_batch_trace"):
            if name in workspaces:
                old = workspaces[layout_control].decode
                new = workspaces[name].decode
                assert torch.equal(old.output.cpu().view(torch.int16), new.output.cpu().view(torch.int16)), name
                assert torch.equal(old.logsumexp.cpu()[..., 0], new.logsumexp.cpu()[..., 0]), name
    query_batch = f"{layout_control}_q_batch"
    if query_batch in workspaces:
        reference_decode = workspaces[query_batch].decode
        for preset in ("group4_q_double_buffer", "group4_kv_lookahead", "group4_p_direct_publish"):
            for suffix in ("", "_trace"):
                label = f"selected_int8_pair_qk_pv_{preset}{suffix}"
                if label in workspaces:
                    trial = workspaces[label].decode
                    assert torch.equal(trial.output.cpu().view(torch.int16), reference_decode.output.cpu().view(torch.int16)), label
                    assert torch.equal(trial.logsumexp.cpu()[..., 0], reference_decode.logsumexp.cpu()[..., 0]), label
    for label, audit in diagnostics.items():
        if audit["status_nonzero"] or audit["budget_violation"]:
            raise RuntimeError(f"{label}: device bounds or probability-budget error")
    assert not plain_ws.status.cpu().any(), "Vector reference returned a device bounds error"
    samples = {label: [] for label in runs}
    for rnd in range(args.rounds):
        order = list(runs)
        for label in order[rnd % len(order) :] + order[: rnd % len(order)]:
            samples[label].append(elapsed(runs[label], args.iterations))
    ms = {label: statistics.median(values) for label, values in samples.items()}
    writer_samples = {}
    if packed_cache is not None:
        starts = torch.arange(0, batch * length, 128, dtype=torch.int64, device=key.device)
        descriptors = torch.stack((starts, torch.full_like(starts, 128)), dim=1)
        status = torch.empty(pages, heads, 8, dtype=torch.int32, device=key.device)
        writers = {
            name: partial(api.mixed_write_prefill, key, value, slots, descriptors, current, status, policy)
            for name, current in (("nd", cache), ("packed_v", packed_cache))
        }
        for run in writers.values():
            run()
            assert not status.cpu().any()
        writer_samples = {name: [] for name in writers}
        for rnd in range(args.rounds):
            order = tuple(writers) if rnd % 2 == 0 else tuple(reversed(writers))
            for name in order:
                writer_samples[name].append(elapsed(writers[name], args.iterations))
    stage_profiles = {
        label: api.cube_stage_statistics(workspaces[label], compute)
        for label, _, compute in configs
        if compute.optimization_flags & api.MIXED_CUBE_STAGE_FLAG
    }
    if args.profile_dir:
        # Attribute the same device kernels in eager. Graph wall times above
        # remain untraced; pinned CANN cannot reliably export graph ACL flows.
        eager_runs["stock_fia_fp16"] = vendor
        for label, run in eager_runs.items():
            if args.profile_modes and label not in args.profile_modes.split(","):
                continue
            trace = args.profile_dir / f"b{batch}-ctx{length}" / label
            experiment = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=getattr(torch_npu.profiler.AiCMetrics, args.profile_metric),
            )
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=3, repeat=1),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace)),
                experimental_config=experiment,
            ) as profiler:
                for _ in range(4):
                    run()
                    torch.npu.synchronize()
                    profiler.step()
            print("PROFILE", trace, flush=True)
    result = dict(
        batch=batch,
        input_tokens=length,
        group=group,
        kv_heads=heads,
        splits=args.splits,
        kv_nmse=args.kv_nmse,
        q_nmse=args.q_nmse,
        int8_pv=args.int8_pv,
        int8_pair=args.int8_pair,
        p_nmse=args.p_nmse,
        optimizations=args.optimizations,
        synthetic_mixture=args.synthetic_mixture,
        writer_seconds=writer_seconds,
        direct_writer_samples_ms=writer_samples,
        cache_statistics=stats,
        diagnostics=diagnostics,
        max_abs_vs_fp16_reference=errors,
        ms=ms,
        samples_ms=samples,
        stage_profiles=stage_profiles,
        native_qk_reduction_vs_fp16_math_pct=100 * (1 - ms["selected_int8_native_qk"] / ms["selected_int8_fp16_math"]),
        native_qk_reduction_vs_same_cube_fp16_pct=100 * (1 - ms["selected_int8_native_qk"] / ms["same_cube_fp16"]),
        native_qk_reduction_vs_stock_fp16_pct=100 * (1 - ms["selected_int8_native_qk"] / ms["stock_fia_fp16"]),
    )
    print("MIXED PERFORMANCE", json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", default="1x512,1x32768,1x131072,16x512,16x32768")
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--group", type=int, default=7)
    parser.add_argument("--splits", type=int, default=8)
    parser.add_argument("--kv-nmse", type=float, default=1e-5)
    parser.add_argument("--q-nmse", type=float, default=1e-4)
    parser.add_argument("--synthetic-mixture", action="store_true")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--profile-dir", type=Path)
    parser.add_argument("--profile-modes", default="", help="Optional comma-separated profiler labels")
    parser.add_argument("--profile-metric", choices=("PipeUtilization", "Memory"), default="PipeUtilization")
    parser.add_argument("--int8-pv", action="store_true")
    parser.add_argument("--int8-pair", action="store_true")
    parser.add_argument("--p-nmse", type=float, default=1e-5)
    parser.add_argument(
        "--optimizations", default="", help="Comma-separated presets, including rows,adaptive,rows_adaptive"
    )
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    base, api = load_apis(args.library)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for shape in args.shapes.split(","):
        records.append(one_case(args, base, api, *map(int, shape.split("x"))))
        gc.collect()
        torch.npu.empty_cache()
        args.output.write_text(
            json.dumps(
                dict(
                    kind="mixed_attention_only",
                    records=records,
                    library=str(args.library),
                    library_sha256=hashlib.sha256(Path(args.library).read_bytes()).hexdigest(),
                ),
                indent=2,
            )
        )
    print("B | Input | FP16 Cube | Selected KV / FP16 QK | Selected KV / INT8 QK | Stock FP16 | INT8 QK tile count")
    for row in records:
        ms = row["ms"]
        print(
            f"{row['batch']} | {row['input_tokens']} | {ms['same_cube_fp16']:.4f} | "
            f"{ms['selected_int8_fp16_math']:.4f} | {ms['selected_int8_native_qk']:.4f} | "
            f"{ms['stock_fia_fp16']:.4f} | {row['diagnostics']['selected_int8_native_qk']['int8_qk_tiles']}"
        )
        if args.int8_pv:
            both = row["ms"]["selected_int8_native_qk_pv"]
            print(
                "INT8 QK+PV",
                row["batch"],
                row["input_tokens"],
                f"{both:.4f} ms",
                "vs FP16 Cube",
                f"{100 * (1 - both / row['ms']['same_cube_fp16']):+.2f}%",
                row["diagnostics"]["selected_int8_native_qk_pv"],
            )
        if args.int8_pair:
            labels = ["selected_int8_pair_qk"]
            if args.int8_pv:
                labels.append("selected_int8_pair_qk_pv")
            for label in labels:
                print(
                    label,
                    row["batch"],
                    row["input_tokens"],
                    f"{ms[label]:.4f} ms",
                    "vs FP16 Cube",
                    f"{100 * (1 - ms[label] / ms['same_cube_fp16']):+.2f}%",
                    row["diagnostics"][label],
                )


if __name__ == "__main__":
    main()

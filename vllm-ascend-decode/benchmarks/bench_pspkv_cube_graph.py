# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness, mutable ACL-graph replay, and four-quadrant decode benchmark.

These are attention-only measurements, not full-model TTFT/throughput.
Run with the pinned environment's .venv/bin/python; no shared installation changes.
"""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_decode import load_api, make_case, make_vendor_run


def custom_run(inputs, workspace, scratch, cube):
    if cube:
        torch.ops.pspkv_ascend_decode.cube(
            *inputs,
            workspace.output,
            workspace.partials,
            workspace.logsumexp,
            workspace.status,
            scratch,
            workspace.splits,
            128**-0.5,
        )
    else:
        torch.ops.pspkv_ascend_decode.paged(
            *inputs,
            workspace.output,
            workspace.partials,
            workspace.logsumexp,
            workspace.status,
            workspace.splits,
            128**-0.5,
            0,
        )
    return workspace.output


def capture(run):
    for _ in range(2):
        run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    # ACL capture can execute work on its side stream. Complete it before
    # another eager call or graph reuses mutable attention scratch storage.
    torch.npu.synchronize()
    return graph


def verify(api):
    checks = []
    for quant in (False, True):
        for group in (1, 2, 4, 8):
            _, inputs, ws, expected, lse = make_case(
                api,
                [0, 1, 127, 128, 135, 513],
                kv_heads=2,
                group=group,
                splits=4,
                quant=quant,
            )
            scratch = torch.empty(20 * 1024**2, dtype=torch.uint8, device="npu")
            run = lambda inputs=inputs, ws=ws, scratch=scratch: custom_run(inputs, ws, scratch, True)
            actual = run().cpu()
            torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.015)
            torch.testing.assert_close(ws.logsumexp[..., 0].cpu(), lse, atol=0.008, rtol=0.001)
            assert not ws.status.cpu().any()
            graph = capture(run)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(ws.output.cpu(), expected, atol=0.004, rtol=0.015)
            # Update lengths, physical page addresses, Q and scale in place.
            # The eager vector path is an independent reference after each update.
            for mutation in ("length", "table", "query", "key_scale", "value_scale"):
                if mutation == "length":
                    inputs[7].fill_(1)
                elif mutation == "table":
                    inputs[8][:, 0].fill_(0)
                elif mutation == "query":
                    inputs[0].mul_(0.75)
                elif mutation == "key_scale":
                    inputs[3].mul_(0.5)
                else:
                    inputs[5].mul_(0.5)
                reference_ws = api.make_decode_workspace(inputs[0], 4)
                reference = custom_run(inputs, reference_ws, scratch, False).clone()
                graph.replay()
                torch.npu.synchronize()
                torch.testing.assert_close(ws.output.cpu(), reference.cpu(), atol=0.004, rtol=0.015)
            checks.append(
                dict(
                    quant=quant,
                    group=group,
                    max_abs=float((actual.float() - expected.float()).abs().max()),
                    graph_mutations=["length", "table", "query", "key_scale", "value_scale"],
                )
            )
            print("VERIFY", checks[-1], flush=True)
            del graph
    _, inputs, ws, _, _ = make_case(api, [513, 513], kv_heads=2, group=2, splits=4)
    inputs[7][0] = -1
    inputs[8][1, 1] = 999999
    scratch = torch.empty(20 * 1024**2, dtype=torch.uint8, device="npu")
    custom_run(inputs, ws, scratch, True)
    assert not ws.output.cpu().any()
    assert (ws.status[..., 0].cpu() == torch.tensor([[1] * 4, [2] * 4])).all()
    checks.append(dict(bounds_guards=True))
    return checks


def verify_writer_graph(api):
    query = torch.randn(1, 2, 128, dtype=torch.float16, device="npu")
    keys = torch.zeros(2, 128, 1, 128, dtype=torch.int8, device="npu")
    values = torch.zeros_like(keys)
    key = torch.ones(1, 1, 128, dtype=torch.float16, device="npu")
    value = torch.full_like(key, 0.5)
    scale = torch.full((1, 128), 0.0625, device="npu")
    offset = torch.zeros_like(scale)
    inverse_half = torch.full((1, 128), 16.0, dtype=torch.float16, device="npu")
    zero_half = torch.zeros_like(inverse_half)
    lengths = torch.ones(1, dtype=torch.int32, device="npu")
    tables = torch.zeros(1, 1, dtype=torch.int32, device="npu")
    slots = torch.zeros(1, dtype=torch.int64, device="npu")
    write_status = torch.empty(1, 8, dtype=torch.int32, device="npu")
    ws = api.make_decode_workspace(query, 4)
    scratch = torch.empty(20 * 1024**2, dtype=torch.uint8, device="npu")
    inputs = [query, keys, values, scale, offset, scale, offset, lengths, tables]

    def run():
        torch.ops.pspkv_ascend_write.scatter(
            key, value, keys, values, inverse_half, zero_half, inverse_half, zero_half, slots, write_status
        )
        custom_run(inputs, ws, scratch, True)

    graph = capture(run)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(ws.output, torch.full_like(query, 0.5), atol=0.001, rtol=0.001)
    slots.fill_(128)
    tables.fill_(1)
    value.fill_(-0.75)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(ws.output, torch.full_like(query, -0.75), atol=0.001, rtol=0.001)
    assert not write_status.cpu().any()
    assert (values[1, 0].cpu() == -12).all()
    print("VERIFY fused writer + Cube graph: changing slot, physical page and V", flush=True)
    return dict(writer_graph_dynamic_slot_table_value=True)


def elapsed(run, iterations):
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        run()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1000 / iterations


def benchmark(api, args):
    records = []
    for shape in args.shapes.split(","):
        batch, length = map(int, shape.split("x"))
        page = 128
        pages = (length + page - 1) // page
        torch.manual_seed(42)
        query = torch.randn(batch, args.kv_heads * args.group, 128, dtype=torch.float16, device="npu")
        tables = torch.arange(batch * pages, dtype=torch.int32, device="npu").view(batch, pages)
        keys = torch.randint(-64, 64, (batch * pages, page, args.kv_heads, 128), dtype=torch.int8, device="npu")
        values = torch.randint_like(keys, -64, 64)
        ks = torch.full((args.kv_heads, 128), 0.0625, device="npu")
        vs = ks.clone()
        offset = torch.zeros_like(ks)
        lengths = torch.full((batch,), length, dtype=torch.int32, device="npu")
        inputs = [query, keys, values, ks, offset, vs, offset, lengths, tables]
        scratch = torch.empty(20 * 1024**2, dtype=torch.uint8, device="npu")
        runs, resources = {}, []
        for cube in (False, True):
            # Both algorithms receive the same explicit split count.
            ws = api.make_decode_workspace(query, args.splits)
            run = lambda ws=ws, cube=cube, inputs=inputs, scratch=scratch: custom_run(inputs, ws, scratch, cube)
            label = "cube" if cube else "vector"
            runs[label + "_eager"] = run
            graph = capture(run)
            resources.extend((ws, graph))
            runs[label + "_graph"] = graph.replay
        vendor = make_vendor_run(inputs, True, length)
        runs["fia_int8_eager"] = vendor
        vendor_graph = capture(vendor)
        resources.append(vendor_graph)
        runs["fia_int8_graph"] = vendor_graph.replay
        half_inputs = inputs.copy()
        half_inputs[1] = (keys.half() * 0.0625).contiguous()
        half_inputs[2] = (values.half() * 0.0625).contiguous()
        baseline = make_vendor_run(half_inputs, False, length)
        runs["fia_fp16_eager"] = baseline
        baseline_graph = capture(baseline)
        resources.append(baseline_graph)
        runs["fia_fp16_graph"] = baseline_graph.replay
        # Matched implementation control: identical reconstructed KV, page
        # table, Q, splits, Cube tiling and graph execution. Only storage dtype
        # and its inherent conversion/scale work differ from cube_graph.
        half_ws = api.make_decode_workspace(query, args.splits)
        half_scratch = torch.empty_like(scratch)
        half_cube = lambda inputs=half_inputs, ws=half_ws, scratch=half_scratch: custom_run(inputs, ws, scratch, True)
        runs["cube_fp16_eager"] = half_cube
        half_graph = capture(half_cube)
        resources.extend((half_ws, half_graph))
        runs["cube_fp16_graph"] = half_graph.replay
        # Validate the two custom paths and stock against the exact same
        # reconstructed KV. No claim about model-level quantization quality.
        reference = baseline().clone()
        for name in ("vector_eager", "cube_eager", "cube_fp16_eager", "fia_int8_eager"):
            torch.testing.assert_close(
                runs[name]().cpu(),
                reference.cpu(),
                atol=0.006,
                rtol=0.025,
                msg=lambda message, name=name: f"{name}: {message}",
            )
        samples = {name: [] for name in runs}
        for rnd in range(args.rounds):
            order = list(runs)
            order = order[rnd % len(order) :] + order[: rnd % len(order)]
            for name in order:
                samples[name].append(elapsed(runs[name], args.iterations))
        measured = {name: statistics.median(values) for name, values in samples.items()}
        record = dict(
            batch=batch,
            context=length,
            group=args.group,
            kv_heads=args.kv_heads,
            splits=args.splits,
            ms=measured,
            samples_ms=samples,
            cube_vs_vector_graph_pct=100 * (1 - measured["cube_graph"] / measured["vector_graph"]),
            cube_vs_fia_fp16_graph_pct=100 * (1 - measured["cube_graph"] / measured["fia_fp16_graph"]),
            int8_vs_same_cube_fp16_graph_pct=100 * (1 - measured["cube_graph"] / measured["cube_fp16_graph"]),
        )
        records.append(record)
        args.output.write_text(
            json.dumps(dict(kind="attention_only", checks=args.checks, performance=records), indent=2)
        )
        print("PERFORMANCE", json.dumps(record), flush=True)
        if args.profile_dir:
            # The pinned profiler cannot reliably reconstruct graph ACL flow
            # events. Attribute device pipes with the same kernels in eager;
            # graph latency remains measured separately above, without tracing.
            for name in ("vector_eager", "cube_eager", "fia_fp16_eager"):
                trace = args.profile_dir / f"b{batch}-ctx{length}" / name
                experiment = torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                )
                with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                    schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=3, repeat=1),
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace)),
                    experimental_config=experiment,
                ) as profiler:
                    for _ in range(4):
                        runs[name]()
                        torch.npu.synchronize()
                        profiler.step()
                print("PROFILE", trace, flush=True)
        del resources, runs, vendor_graph, baseline_graph, graph, ws, reference, run, baseline, vendor
        del half_inputs, inputs, query, keys, values, scratch, tables, half_ws, half_cube, half_graph, half_scratch
        gc.collect()
        torch.npu.empty_cache()
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--writer-library")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", default="1x512,1x32768,1x131072,1x262144,16x512,64x512,16x32768,8x131072")
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--group", type=int, default=2)
    parser.add_argument("--splits", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.rounds < 1:
        parser.error("iterations and rounds must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(0)
    api = load_api(Path(__file__).resolve().parents[1])
    api.load_decode_extension(args.library)
    args.checks = [] if args.skip_verify else verify(api)
    if args.writer_library and not args.skip_verify:
        torch.ops.load_library(args.writer_library)
        args.checks.append(verify_writer_graph(api))
    performance = [] if args.verify_only else benchmark(api, args)
    args.output.write_text(
        json.dumps(dict(kind="attention_only", checks=args.checks, performance=performance), indent=2)
    )
    print("B | Context | Cube INT8 ms | Same Cube FP16 ms | INT8 reduction | FIA FP16 ms")
    for r in performance:
        m = r["ms"]
        print(
            f"{r['batch']} | {r['context']} | {m['cube_graph']:.4f} | {m['cube_fp16_graph']:.4f} | "
            f"{r['int8_vs_same_cube_fp16_graph_pct']:+.2f}% | {m['fia_fp16_graph']:.4f}"
        )


if __name__ == "__main__":
    main()

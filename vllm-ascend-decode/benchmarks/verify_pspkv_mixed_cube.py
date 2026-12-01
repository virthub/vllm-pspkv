# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device tests for selected FP16/INT8 pages and guarded native INT8 QK."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture
from verify_pspkv_mixed import load_apis, reference, unpack


def verify_case(base, api, group, policy, paired=False, optimized=False):
    torch.manual_seed(762 + group)
    heads, tokens, mapping = 2, 391, [4, 1, 3, 5]
    key = torch.randn(tokens, heads, 128).half()
    value = torch.randn_like(key) * 0.5
    key[:128, 0].zero_()
    value[:128, 0].zero_()
    cache = api.make_mixed_cache(6, heads, torch.device("npu:0"))
    cache.key.fill_(0x7E)
    cache.value.fill_(0x7E)  # NaN-filled unused FP16 tails must never reach PV.
    slots = torch.tensor([mapping[t // 128] * 128 + t % 128 for t in range(tokens)], dtype=torch.int32).npu()
    closing = torch.tensor([p * 128 + 127 for p in mapping[:3]], dtype=torch.int32).npu()
    status = torch.empty(tokens, heads, 8, dtype=torch.int32, device="npu")
    api.mixed_write(key.npu(), value.npu(), slots, closing, cache, status, policy)
    assert not status.cpu().any()
    assert not cache.formats[mapping[-1], :, 0].cpu().any(), "Live tails must remain FP16"
    if policy.mode == api.PrecisionPolicy.ADAPTIVE:
        errors, formats = cache.errors.cpu(), cache.formats[..., 0].cpu()
        for page in mapping[:3]:
            for h in range(heads):
                expected = int(max(errors[page, h, 0:2]).item() <= policy.max_nmse)
                assert int(formats[page, h]) == expected, "Existing K/V selection criterion changed"
    # Compare the writer with an independent quantizer, not only attention
    # against whatever bytes the writer happened to produce. A zeroed INT8
    # candidate can otherwise pass a self-consistent attention reference.
    decoded = unpack(cache, {4: 128, 1: 128, 3: 128, 5: 7})
    codes, errors = cache.formats[..., 0].cpu(), cache.errors.cpu()
    for logical, page in enumerate(mapping[:3]):
        for h in range(heads):
            for which, original in enumerate((key, value)):
                source = original[logical * 128 : (logical + 1) * 128, h].float()
                scale = (source.abs().amax(0) / 127).clamp_min(1e-8)
                candidate = (source / scale).round().clamp(-127, 127) * scale
                nmse = ((candidate - source).square().sum() / (source.square().sum() + 1e-20)).item()
                if policy.mode != api.PrecisionPolicy.FP16:
                    torch.testing.assert_close(errors[page, h, which], torch.tensor(nmse), atol=2e-7, rtol=0.03)
                actual = decoded[page][which][:, h].float()
                if codes[page, h]:
                    # The device multiplies by an approximate reciprocal.
                    # Half-integer ties can differ by one code from CPU div.
                    assert ((actual - source).abs() <= scale * 0.501 + 2e-6).all()
                    normalized = source / scale
                    clear = (normalized - normalized.round()).abs() < 0.499
                    torch.testing.assert_close(actual[clear], candidate[clear], atol=2e-5, rtol=0.002)
                else:
                    torch.testing.assert_close(actual, source, atol=0, rtol=0)
    q = torch.randn(3, heads * group, 128).half()
    lengths = [tokens, 135, 0]
    table = torch.tensor([mapping, [4, 1, -77, -77], [-77] * 4], dtype=torch.int32)
    ref, ref_lse = reference(q, table, lengths, decoded, group)
    q, lg, table = q.npu(), torch.tensor(lengths, dtype=torch.int32).npu(), table.npu()
    packed = api.compact_snapshot(cache, mapping)
    records = []
    for splits in (1, 4, 8, 32):
        ws = api.make_mixed_cube_workspace(q, heads, splits)
        compute_modes = (
            api.MixedComputePolicy(False),
            api.MixedComputePolicy(True, 0),
            api.MixedComputePolicy(True, 1e-4),
            api.MixedComputePolicy(True, 1),
            api.MixedComputePolicy(True, 1e-4, True, 1e-4),
            api.MixedComputePolicy(True, 1, True, 0),
        )
        if paired:
            compute_modes += (
                api.MixedComputePolicy(True, 1e-5, False, 1e-5, 2),
                api.MixedComputePolicy(True, 1e-5, True, 1e-5, 2),
                api.MixedComputePolicy(True, 1e-5, True, 0, 2),
            )
        if optimized:
            compute_modes += tuple(
                api.MixedComputePolicy(True, 1e-5, True, 1e-5, 2, name)
                for name in ("certificate", "controls", "pipeline", "cast", "all")
            ) + (api.MixedComputePolicy(True, 0, True, 0, 2, "all"),)
            compute_modes += tuple(
                api.MixedComputePolicy(True, 1e-4, False, 1e-4, 1, name)
                for name in ("certificate", "controls", "pipeline", "cast", "all")
            ) + (api.MixedComputePolicy(True, 0, False, 0, 1, "all"),)
            compute_modes += tuple(
                api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, name)
                for name in (
                    "rows",
                    "adaptive",
                    "rows_adaptive",
                    "query",
                    "rows_query",
                    "pmax",
                    "rows_pmax",
                    "codec",
                    "stream",
                    "resident",
                    "stream_resident",
                    "dual",
                    "dual_resident",
                    "deep",
                    "dual_trace",
                    "deep_trace",
                    "vscale",
                    "vscale_trace",
                    "vscale_warm",
                    "vscale_warm_trace",
                    "group2",
                    "group2_serial",
                    "group2_batch",
                    "group2_batch_events",
                    "group2_direct",
                    "group2_direct_batch",
                    "group2_direct_pipe",
                    "group2_compact",
                    "group2_direct_compact",
                    "group2_exchange",
                    "group2_direct_exchange",
                    "group4",
                    "group4_prefetch",
                    "group4_rect",
                    "group4_events",
                    "group4_pbridge",
                    "group4_restore",
                    "group4_bridge_restore",
                    "group4_resident",
                    "group4_softmax",
                    "group4_softmax_bridge",
                    "group4_softmax_resident",
                    "group4_guard",
                    "group4_command",
                    "group4_fused",
                    "group4_banks",
                    "group4_banks_events",
                    "group4_ring",
                    "group4_ring_events",
                    "group4_value",
                    "group4_banks_value",
                    "group4_banks_events_value",
                    "group4_ring_value",
                    "group4_ring_events_value",
                    "group4_banks_pipe",
                    "group4_banks_pipe_value",
                    "group4_ring_pipe_value",
                    "group4_exchange",
                    "group4_exchange_value",
                    "group4_exchange_banks_value",
                    "group4_exchange_banks_events_value",
                    "group4_exchange_ring_value",
                    "group4_exchange_banks_pipe_value",
                    "group4_exchange_ring_pipe_value",
                    "group4_cert_q",
                    "group4_cert_p",
                    "group4_cert_qp",
                    "group4_binary_q",
                    "group4_binary_p",
                    "group4_binary_qp",
                    "group4_binary_qp_plain",
                    "group4_chunk_softmax",
                    "group4_chunk",
                    "group4_chunk_cert",
                    "group4_chunk_binary",
                    "group4_chunk_plain",
                    "group4_fixed2",
                    "group4_vscale_batch",
                    "group4_fixed2_vscale_batch",
                    "group4_fixed2_chunk",
                    "group4_unity",
                    "group4_fixed2_unity",
                    "group4_vscale_batch_unity",
                    "group4_fixed2_vscale_batch_unity",
                )
            ) + (
                api.MixedComputePolicy(True, 1e-5, True, 1e-5, 2, "rows_adaptive"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "rows_adaptive"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "rows_query"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "codec"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "stream"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "resident"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "stream_resident"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "dual"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "dual_resident"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "deep"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "deep_trace"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "vscale"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "vscale_trace"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "vscale_warm"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "vscale_warm_trace"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_serial"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_batch"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_batch_events"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_direct"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_direct_batch"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_direct_pipe"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_compact"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_direct_compact"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_exchange"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group2_direct_exchange"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_prefetch"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_rect"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_events"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_pbridge"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_restore"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_bridge_restore"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_resident"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_softmax"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_softmax_bridge"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_softmax_resident"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_guard"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_command"),
                api.MixedComputePolicy(True, 0, True, 0, 2, "group4_fused"),
            )
        for compute in compute_modes:
            current_ws = (
                api.make_mixed_cube_workspace(q, heads, splits, policy=compute, max_pages=table.shape[1])
                if compute.optimization_flags
                else ws
            )
            output = api.mixed_cube_decode(q, lg, table, packed, current_ws, compute).cpu()
            max_abs = float((output.float() - ref.float()).abs().max())
            tolerance = (
                0.025
                if compute.int8_components == 1
                and (compute.int8_pv or (compute.int8_qk and compute.max_query_nmse > 0))
                else 0.004
            )
            torch.testing.assert_close(output, ref, atol=tolerance, rtol=0.03)
            torch.testing.assert_close(
                current_ws.decode.logsumexp[..., 0].cpu(), ref_lse, atol=tolerance * 2, rtol=0.005
            )
            assert not current_ws.decode.status.cpu().any()
            diag = api.cube_diagnostics(current_ws)
            assert not diag["status_nonzero"]
            assert not diag["budget_violation"]
            if compute.optimization_flags:
                assert diag["max_query_nmse_upper_bound"] <= compute.max_query_nmse
                assert diag["max_probability_nmse_upper_bound"] <= compute.max_probability_nmse
                if compute.optimization in ("adaptive", "rows_adaptive", "query", "rows_query", "codec"):
                    assert diag["query_single_tiles"] + diag["query_pair_tiles"] == diag["int8_qk_tiles"]
                    assert diag["probability_single_tiles"] + diag["probability_pair_tiles"] == diag["int8_pv_tiles"]
                    if min(compute.max_query_nmse, compute.max_probability_nmse) >= 1e-5:
                        assert diag["max_observed_query_nmse"] <= compute.max_query_nmse
                        assert diag["max_observed_probability_nmse"] <= compute.max_probability_nmse
                    # This mode intentionally selects high-only operands at
                    # the SAME error budget. Row transfer must not change it.
                    if compute.optimization.startswith("rows_"):
                        baseline_compute = replace(compute, optimization=compute.optimization.removeprefix("rows_"))
                        baseline_ws = api.make_mixed_cube_workspace(
                            q, heads, splits, policy=baseline_compute, max_pages=table.shape[1]
                        )
                        baseline = api.mixed_cube_decode(q, lg, table, packed, baseline_ws, baseline_compute).cpu()
                        torch.testing.assert_close(output, baseline, atol=0, rtol=0)
                    if compute.optimization == "codec":
                        baseline_compute = replace(compute, optimization="rows_query")
                        baseline_ws = api.make_mixed_cube_workspace(
                            q, heads, splits, policy=baseline_compute, max_pages=table.shape[1]
                        )
                        baseline = api.mixed_cube_decode(q, lg, table, packed, baseline_ws, baseline_compute).cpu()
                        torch.testing.assert_close(output, baseline, atol=0, rtol=0)
                    if compute.optimization in ("query", "rows_query", "codec"):
                        assert diag["probability_single_tiles"] == 0, "Q-only must preserve the paired P codec"
                else:
                    # Alternative encoders and chunk softmax are checked
                    # against FP32 above; their floating-point order differs.
                    alternate = bool(compute.optimization_flags & api.MIXED_ALTERNATE_ARITHMETIC_FLAGS)
                    baseline = api.mixed_cube_decode(
                        q, lg, table, packed, ws, replace(compute, optimization="none")
                    ).cpu()
                    torch.testing.assert_close(
                        output, baseline, atol=0.004 if alternate else 0, rtol=0.001 if alternate else 0
                    )
                    baseline_diag = api.cube_diagnostics(ws)
                    for name in (
                        "int8_qk_tiles",
                        "query_fallback_tiles",
                        "int8_pv_tiles",
                        "probability_fallback_tiles",
                    ):
                        assert diag[name] == baseline_diag[name], name
            if not compute.int8_qk or policy.mode == api.PrecisionPolicy.FP16:
                assert diag["int8_qk_tiles"] == 0
            if compute.max_query_nmse == 0:
                assert diag["int8_qk_tiles"] == 0
            if compute.int8_qk and compute.max_query_nmse == 1 and policy.mode == api.PrecisionPolicy.INT8:
                assert diag["int8_qk_tiles"] > 0, "INT8 hardware path must actually execute"
                assert diag["max_observed_query_nmse"] > 0, "A loose budget must not disable error measurement"
            if not compute.int8_pv:
                assert diag["int8_pv_tiles"] == 0
            elif compute.max_probability_nmse >= 1e-4 and policy.mode == api.PrecisionPolicy.INT8:
                assert diag["int8_pv_tiles"] > 0, "INT8 PV hardware path must actually execute"
            if compute.int8_pv and compute.max_probability_nmse == 0 and policy.mode == api.PrecisionPolicy.INT8:
                assert diag["probability_fallback_tiles"] > 0, "Strict P guard must retain an FP16 fallback"
            records.append(
                dict(
                    group=group,
                    kv_policy=policy.mode.name,
                    kv_nmse=policy.max_nmse,
                    splits=splits,
                    int8_qk=compute.int8_qk,
                    q_nmse=compute.max_query_nmse,
                    int8_pv=compute.int8_pv,
                    p_nmse=compute.max_probability_nmse,
                    components=compute.int8_components,
                    optimization=compute.optimization,
                    max_abs=max_abs,
                    **diag,
                )
            )
        del ws
    for name in (
        (
            "all",
            "stream",
            "resident",
            "stream_resident",
            "dual",
            "dual_resident",
            "deep",
            "dual_trace",
            "deep_trace",
            "vscale",
            "vscale_trace",
            "vscale_warm",
            "vscale_warm_trace",
            "group2",
            "group2_serial",
            "group2_batch",
            "group2_batch_events",
            "group2_direct",
            "group2_direct_batch",
            "group2_direct_pipe",
            "group2_compact",
            "group2_direct_compact",
            "group2_exchange",
            "group2_direct_exchange",
            "group4",
            "group4_prefetch",
            "group4_rect",
            "group4_events",
            "group4_pbridge",
            "group4_restore",
            "group4_bridge_restore",
            "group4_resident",
            "group4_softmax",
            "group4_softmax_bridge",
            "group4_softmax_resident",
            "group4_guard",
            "group4_command",
            "group4_fused",
        )
        if optimized
        else ("none",)
    ):
        # Mutable replay changes Q and device lengths without changing addresses.
        compute = api.MixedComputePolicy(True, 1e-4, paired, 1e-5, 2 if paired else 1, name)
        replay_splits = 4 if name == "all" else 1
        ws = api.make_mixed_cube_workspace(q, heads, replay_splits, policy=compute, max_pages=table.shape[1])
        run = partial(api.mixed_cube_decode, q, lg, table, packed, ws, compute)
        graph = capture(run)
        for count, factor in ((391, 0.5), (135, 1.75), (1, 0.5), (0, 1.0)):
            lg.fill_(count)
            if count:
                table[:, 0].fill_(4)
                table[:, 1].fill_(1)
            q.mul_(factor)
            expected = run().clone()
            control_ws = api.make_mixed_cube_workspace(q, heads, replay_splits)
            control = api.mixed_cube_decode(q, lg, table, packed, control_ws, replace(compute, optimization="none"))
            torch.testing.assert_close(expected.cpu(), control.cpu(), atol=0, rtol=0)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(ws.decode.output.cpu(), expected.cpu(), atol=0.002, rtol=0.005)
        del graph
        # Fixed schedule must finish even with an invalid mid-sequence physical page.
        lg.fill_(391)
        table[:, 0].fill_(4)
        table[:, 1].fill_(999999)
        run()
        assert not ws.decode.output.cpu().any()
        assert (ws.decode.status[..., 0].cpu() == 2).all()
    print("VERIFIED", group, policy, "cases", len(records), "max_abs", max(r["max_abs"] for r in records), flush=True)
    return records


def verify_writer_replay(api, int8_pv=False, components=1, optimization="none"):
    cache = api.make_mixed_cache(2, 1, torch.device("npu:0"))
    key = torch.ones(127, 1, 128, dtype=torch.float16, device="npu")
    value = key * 0.5
    slots = torch.arange(127, dtype=torch.int32, device="npu")
    status = torch.empty(127, 1, 8, dtype=torch.int32, device="npu")
    api.mixed_write(key, value, slots, slots[:0], cache, status, api.MixedPolicy())
    q = torch.randn(1, 2, 128, dtype=torch.float16, device="npu")
    slot = torch.tensor([126], dtype=torch.int32).npu()
    lg = torch.tensor([127], dtype=torch.int32).npu()
    table = torch.tensor([[0, 1]], dtype=torch.int32).npu()
    new_key, new_value = key[:1].clone(), value[:1].clone()
    write_status = status[:1]
    compute = api.MixedComputePolicy(True, 1, int8_pv, 1e-4, components, optimization)
    ws = api.make_mixed_cube_workspace(q, 1, 4, policy=compute, max_pages=2)

    def run():
        # Constant-shape closing candidates: the writer filters non-boundaries.
        api.mixed_write(new_key, new_value, slot, slot, cache, write_status, api.MixedPolicy())
        api.mixed_cube_decode(q, lg, table, cache, ws, compute)

    graph = capture(run)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(ws.decode.output.cpu(), torch.full_like(q.cpu(), 0.5), atol=0.002, rtol=0.002)
    slot.fill_(127)
    lg.fill_(128)
    graph.replay()
    torch.npu.synchronize()
    assert cache.formats[0, 0, 0].cpu().item() == 1
    assert api.cube_diagnostics(ws)["int8_qk_tiles"] > 0
    if int8_pv:
        assert api.cube_diagnostics(ws)["int8_pv_tiles"] > 0
    assert not write_status.cpu().any()
    slot.fill_(128)
    lg.fill_(129)
    new_value.fill_(-0.75)
    graph.replay()
    torch.npu.synchronize()
    expected = (128 * 0.5 - 0.75) / 129
    torch.testing.assert_close(ws.decode.output.cpu(), torch.full_like(q.cpu(), expected), atol=0.002, rtol=0.002)
    assert not write_status.cpu().any()
    assert api.cube_diagnostics(ws)["fp16_page_tiles"] == 1
    return dict(
        writer_graph_seal_and_new_fp16_tail=True, int8_pv=int8_pv, components=components, optimization=optimization
    )


def verify_scratch_bounds(api, optimization="none"):
    """Catch implicit workspace offsets, including jobs beyond the 20 cores."""
    quad = optimization.startswith("group4")
    heads, pages = 8, 41 if quad else 4
    cache = api.make_mixed_cache(pages, heads, torch.device("npu:0"))
    cache.key.view(torch.float16).fill_(1)
    cache.value.view(torch.float16).fill_(1)
    query = torch.randn(1, heads * 2, 128, dtype=torch.float16, device="npu")
    lengths = torch.tensor([pages * 128], dtype=torch.int32, device="npu")
    tables = torch.randperm(pages, device="npu").int().view(1, pages)
    if quad:
        # Exercise four joined INT8 pages, short final groups, and all twenty
        # core slots. An FP16-only policy would select the group2 host fallback.
        values = torch.ones(pages * 128, heads, 128, dtype=torch.float16, device="npu")
        slots = torch.arange(pages * 128, dtype=torch.int32, device="npu")
        status = torch.empty(pages * 128, heads, 8, dtype=torch.int32, device="npu")
        api.mixed_write(
            values,
            values,
            slots,
            slots[127::128].contiguous(),
            cache,
            status,
            api.MixedPolicy(api.PrecisionPolicy.INT8),
        )
        assert not status.cpu().any()
    compute = api.MixedComputePolicy(quad, 1e-4, quad, 1e-4, 2, optimization)
    workspace = api.make_mixed_cube_workspace(query, heads, 8, policy=compute, max_pages=pages)
    guard = 64
    # Backing spans the former implicit 16 MiB offset. Passing a bounded view
    # lets this regression detect that bug without corrupting other tensors.
    backing = torch.full((20 * 1024**2,), 165, dtype=torch.uint8, device="npu")
    end = guard + workspace.scratch.numel()
    bounded = api.MixedCubeWorkspace(workspace.decode, backing[guard:end], workspace.diagnostics, workspace.routes)
    run = partial(api.mixed_cube_decode, query, lengths, tables, cache, bounded, compute)
    graph = capture(run)
    for _ in range(5):
        graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(bounded.decode.output.cpu(), torch.ones_like(query.cpu()), atol=0.002, rtol=0.002)
    host = backing.cpu()
    assert (host[:guard] == 165).all(), "Scratch underrun"
    assert (host[end:] == 165).all(), "Scratch overrun or unexpected system-workspace offset"
    assert not bounded.decode.status.cpu().any()
    return dict(
        scratch_guard_bytes=guard,
        scratch_bytes=workspace.scratch.numel(),
        replays=5,
        guards_unchanged=True,
        quad_int8_path=quad,
        page_count=pages,
    )


def verify_writer_head_tiles(api):
    """Exercise all head chunks, padded slots, sealing and reuse under replay."""
    records = []
    for heads in (15, 16, 17, 32):
        for dtype in (torch.int32, torch.int64):
            cache = api.make_mixed_cache(2, heads, torch.device("npu:0"))
            head = torch.arange(1, heads + 1, device="npu", dtype=torch.float16).view(1, heads, 1)
            key = head.expand(127, heads, 128).contiguous()
            value = (-head / 4).expand_as(key).contiguous()
            slots = torch.arange(127, dtype=dtype, device="npu")
            status = torch.full((127, heads, 8), 91, dtype=torch.int32, device="npu")
            policy = api.MixedPolicy(api.PrecisionPolicy.INT8)
            api.mixed_write(key, value, slots, slots[:0], cache, status, policy)
            assert not status.cpu().any(), "Every head's status must be written"
            for arena, expected in ((cache.key, key), (cache.value, value)):
                actual = arena.cpu().view(torch.float16).view(2, heads, 128, 128)[0, :, :127]
                torch.testing.assert_close(actual, expected.cpu().permute(1, 0, 2), atol=0, rtol=0)
            new_key, new_value = key[:1].clone(), value[:1].clone()
            slot = torch.tensor([126], dtype=dtype, device="npu")
            one_status = torch.full((1, heads, 8), 91, dtype=torch.int32, device="npu")

            write = partial(api.mixed_write, new_key, new_value, slot, slot, cache, one_status, policy)
            graph = capture(write)
            slot.fill_(127)
            new_key.add_(40)
            graph.replay()
            torch.npu.synchronize()
            assert not one_status.cpu().any()
            assert (cache.formats[0, :, 0].cpu() == 1).all()
            expected_scale = new_key[0].float().cpu() / 127
            torch.testing.assert_close(cache.key_scales[0].cpu(), expected_scale, atol=1e-6, rtol=1e-6)
            before = cache.key.cpu().clone()
            slot.fill_(1)
            graph.replay()
            torch.npu.synchronize()
            assert (one_status[..., 0].cpu() == 4).all(), "Sealed writes must fail on all head chunks"
            assert torch.equal(cache.key.cpu(), before)
            slot.fill_(-1)
            graph.replay()
            torch.npu.synchronize()
            assert (one_status[..., 0].cpu() == 1).all()
            assert torch.equal(cache.key.cpu(), before)
            for target in (128, 0):
                slot.fill_(target)
                graph.replay()
                torch.npu.synchronize()
                assert not one_status.cpu().any()
                assert not cache.formats[target // 128, :, 0].cpu().any()
                for arena, expected in ((cache.key, new_key), (cache.value, new_value)):
                    actual = arena.cpu().view(torch.float16).view(2, heads, 128, 128)[target // 128, :, 0]
                    torch.testing.assert_close(actual, expected[0].cpu(), atol=0, rtol=0)
            records.append(dict(kv_heads=heads, slot_dtype=str(dtype), graph=True, sealed_and_reused=True))
    print("WRITER HEAD TILE CHECKS PASSED", len(records), flush=True)
    return records


def verify_adaptive_exact(api):
    """High-only Q/P may pass a zero budget only for exact reconstruction."""
    cache = api.make_mixed_cache(1, 2, torch.device("npu:0"))
    key = torch.ones(128, 2, 128, dtype=torch.float16, device="npu")
    slots = torch.arange(128, dtype=torch.int32, device="npu")
    status = torch.empty(128, 2, 8, dtype=torch.int32, device="npu")
    api.mixed_write(key, key, slots, slots[-1:], cache, status, api.MixedPolicy(api.PrecisionPolicy.INT8))
    q = torch.zeros(1, 4, 128, dtype=torch.float16, device="npu")
    compute = api.MixedComputePolicy(True, 0, True, 0, 2, "rows_adaptive")
    ws = api.make_mixed_cube_workspace(q, 2, 1, policy=compute, max_pages=1)
    lengths = torch.tensor([128], dtype=torch.int32, device="npu")
    table = torch.zeros(1, 1, dtype=torch.int32, device="npu")
    graph = capture(lambda: api.mixed_cube_decode(q, lengths, table, cache, ws, compute))
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(ws.decode.output.cpu(), torch.ones_like(q.cpu()), atol=0.001, rtol=0)
    diag = api.cube_diagnostics(ws)
    assert diag["query_single_tiles"] == 2 and diag["probability_single_tiles"] == 2
    assert diag["query_pair_tiles"] == 0 and diag["probability_pair_tiles"] == 0
    assert not diag["status_nonzero"] and not diag["budget_violation"]
    return dict(zero_budget_exact_high_only=True, graph=True, **diag)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--int8-pair", action="store_true")
    parser.add_argument("--optimized", action="store_true")
    args = parser.parse_args()
    if args.optimized:
        args.int8_pair = True
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    base, api = load_apis(args.library)
    writer_heads = verify_writer_head_tiles(api)
    records = []
    policies = [
        api.MixedPolicy(api.PrecisionPolicy.FP16),
        api.MixedPolicy(api.PrecisionPolicy.INT8),
        api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, 0),
        api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, 1e-4),
    ]
    for group in (2,) if args.quick else (1, 2, 7, 8):
        for policy in policies:
            records.extend(verify_case(base, api, group, policy, args.int8_pair, args.optimized))
    replay = verify_writer_replay(api)
    replay_pv = verify_writer_replay(api, True)
    replay_pair = verify_writer_replay(api, True, 2) if args.int8_pair else None
    replay_optimized = verify_writer_replay(api, True, 2, "all") if args.optimized else None
    scratch = verify_scratch_bounds(api)
    stream_graph = (
        {
            name: dict(writer=verify_writer_replay(api, True, 2, name), scratch=verify_scratch_bounds(api, name))
            for name in (
                "stream",
                "resident",
                "stream_resident",
                "dual",
                "dual_resident",
                "deep",
                "dual_trace",
                "deep_trace",
                "vscale",
                "vscale_trace",
                "vscale_warm",
                "vscale_warm_trace",
                "group2",
                "group2_serial",
                "group2_batch",
                "group2_batch_events",
                "group2_direct",
                "group2_direct_batch",
                "group2_direct_pipe",
                "group2_compact",
                "group2_direct_compact",
                "group2_exchange",
                "group2_direct_exchange",
                "group4",
                "group4_prefetch",
                "group4_rect",
                "group4_events",
                "group4_pbridge",
                "group4_restore",
                "group4_bridge_restore",
                "group4_resident",
                "group4_softmax",
                "group4_softmax_bridge",
                "group4_softmax_resident",
                "group4_guard",
                "group4_command",
                "group4_fused",
                "group4_banks",
                "group4_banks_events",
                "group4_ring",
                "group4_ring_events",
                "group4_value",
                "group4_banks_value",
                "group4_banks_events_value",
                "group4_ring_value",
                "group4_ring_events_value",
                "group4_banks_pipe",
                "group4_banks_pipe_value",
                "group4_ring_pipe_value",
                "group4_exchange",
                "group4_exchange_value",
                "group4_exchange_banks_value",
                "group4_exchange_banks_events_value",
                "group4_exchange_ring_value",
                "group4_exchange_banks_pipe_value",
                "group4_exchange_ring_pipe_value",
                "group4_cert_q",
                "group4_cert_p",
                "group4_cert_qp",
                "group4_binary_q",
                "group4_binary_p",
                "group4_binary_qp",
                "group4_binary_qp_plain",
                "group4_chunk_softmax",
                "group4_chunk",
                "group4_chunk_cert",
                "group4_chunk_binary",
                "group4_chunk_plain",
                "group4_fixed2",
                "group4_vscale_batch",
                "group4_fixed2_vscale_batch",
                "group4_fixed2_chunk",
                "group4_unity",
                "group4_fixed2_unity",
                "group4_vscale_batch_unity",
                "group4_fixed2_vscale_batch_unity",
            )
        }
        if args.optimized
        else {}
    )
    adaptive_exact = verify_adaptive_exact(api) if args.optimized else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                checks=records,
                writer_graph=replay,
                writer_graph_pv=replay_pv,
                writer_graph_pair=replay_pair,
                writer_graph_optimized=replay_optimized,
                scratch_bounds=scratch,
                stream_graph=stream_graph,
                writer_head_tiles=writer_heads,
                adaptive_exact=adaptive_exact,
            ),
            indent=2,
        )
    )
    print("MIXED CUBE VERIFICATION PASSED", len(records), replay, replay_pv, scratch, flush=True)


if __name__ == "__main__":
    main()

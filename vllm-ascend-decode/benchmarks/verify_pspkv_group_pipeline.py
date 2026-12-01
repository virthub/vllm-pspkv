# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stress grouped pipeline replay with current formats, scales and page maps."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture
from verify_pspkv_mixed import load_apis, reference, unpack
from verify_pspkv_mixed_cube import verify_scratch_bounds, verify_writer_replay


def cache_states(api, pages, heads):
    states = []
    slots = torch.arange(pages * 128, dtype=torch.int32, device="npu")
    status = torch.empty(slots.numel(), heads, 8, dtype=torch.int32, device="npu")
    for mode in ("fp16", "int8", "mixed"):
        key = torch.randn(slots.numel(), heads, 128, dtype=torch.float16, device="npu")
        value = torch.randn_like(key)
        policy = api.MixedPolicy(api.PrecisionPolicy.FP16 if mode == "fp16" else api.PrecisionPolicy.INT8, 1)
        if mode == "mixed":
            key.view(pages, 128, heads, 128)[::2].fill_(1)
            value.view(pages, 128, heads, 128)[::2].fill_(0.5)
            policy = api.MixedPolicy(api.PrecisionPolicy.ADAPTIVE, 1e-7)
        cache = api.make_mixed_cache(pages, heads, torch.device("npu:0"))
        api.mixed_write(key, value, slots, slots[127::128].contiguous(), cache, status, policy)
        assert not status.cpu().any()
        if mode == "mixed":
            formats = cache.formats[..., 0].cpu()
            assert formats.any() and not formats.all()
        states.append((mode, cache))
    return states


def replay_mutations(api, names, replays, tolerant=False):
    torch.manual_seed(281128)
    pages, heads = 20, 2
    states = cache_states(api, pages, heads)
    cache = api.make_mixed_cache(pages, heads, torch.device("npu:0"))
    fields = ("key", "value", "formats", "offsets", "key_scales", "value_scales", "errors")
    for field in fields:
        getattr(cache, field).copy_(getattr(states[0][1], field))
    query_base = torch.randn(2, heads * 2, 128, dtype=torch.float16, device="npu")
    query = query_base.clone()
    table_base = torch.randperm(pages, device="npu").int().view(2, 10)
    table = table_base.clone()
    lengths = torch.tensor([1280, 1025], dtype=torch.int32, device="npu")
    baseline_compute = api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, "group2")
    baseline_ws = api.make_mixed_cube_workspace(query, heads, 3, policy=baseline_compute, max_pages=10)
    runs = {}
    for name in names:
        compute = api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, name)
        workspace = api.make_mixed_cube_workspace(query, heads, 3, policy=compute, max_pages=10)
        run = partial(api.mixed_cube_decode, query, lengths, table, cache, workspace, compute)
        graph = capture(run)
        direct = bool(compute.optimization_flags & api.MIXED_GROUP_RELAY_FLAG)
        if direct:
            workspace.routes.fill_(255)
        eager_workspace = (
            api.make_mixed_cube_workspace(query, heads, 3, policy=compute, max_pages=10) if tolerant else None
        )
        runs[name] = (graph, workspace, direct, eager_workspace, compute)
    records = []
    for phase in range(12):
        mode, source = states[phase % len(states)]
        for field in fields:
            getattr(cache, field).copy_(getattr(source, field))
        # Synthetic protocol mutations, outside capture and measurement. These
        # deliberately change reconstructed KV; they are not quality evidence.
        cache.key_scales.mul_(1 + phase / 32)
        cache.value_scales.mul_(0.75 + phase / 64)
        query.copy_(query_base * (1 + phase / 64))
        table.copy_(table_base.roll(phase, dims=1))
        current_lengths = ((1280, 1025), (647, 1153), (257, 129), (1, 0))[phase // 3]
        lengths.copy_(torch.tensor(current_lengths, dtype=torch.int32, device="npu"))
        torch.npu.synchronize()
        expected = api.mixed_cube_decode(query, lengths, table, cache, baseline_ws, baseline_compute).cpu()
        expected_lse = baseline_ws.decode.logsumexp[..., 0].cpu()
        if tolerant:
            dense = unpack(cache, dict.fromkeys(range(pages), 128))
            ref, ref_lse = reference(query.cpu(), table.cpu(), current_lengths, dense, 2)
        for name, (graph, workspace, direct, eager_workspace, compute) in runs.items():
            replay_expected, replay_lse = expected, expected_lse
            if tolerant:
                replay_expected = api.mixed_cube_decode(query, lengths, table, cache, eager_workspace, compute).cpu()
                replay_lse = eager_workspace.decode.logsumexp[..., 0].cpu()
                torch.testing.assert_close(replay_expected, expected, atol=0.004, rtol=0.001)
                torch.testing.assert_close(replay_expected, ref, atol=0.004, rtol=0.03)
                torch.testing.assert_close(replay_lse, ref_lse, atol=0.008, rtol=0.005)
            for _ in range(replays):
                graph.replay()
                torch.npu.synchronize()
                torch.testing.assert_close(workspace.decode.output.cpu(), replay_expected, atol=0, rtol=0)
                torch.testing.assert_close(workspace.decode.logsumexp[..., 0].cpu(), replay_lse, atol=0, rtol=0)
                assert not workspace.decode.status.cpu().any()
            diagnostics = api.cube_diagnostics(workspace)
            assert not diagnostics["status_nonzero"] and not diagnostics["budget_violation"]
            if direct:
                assert (workspace.routes.cpu() == 255).all(), "Inferred PV must not read/write the old page controls"
            records.append(
                dict(
                    phase=phase,
                    mode=mode,
                    optimization=name,
                    lengths=current_lengths,
                    replays=replays,
                    old_page_controls_poisoned_and_untouched=direct,
                    exact_replay_against_same_policy=tolerant,
                    fp32_reference_checked=tolerant,
                )
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--optimizations", default="group2_events,group2_pack,group2_pipe")
    parser.add_argument("--replays", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tolerant",
        action="store_true",
        help="Check alternative arithmetic against FP32 and its own exact eager result",
    )
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    _, api = load_apis(args.library)
    names = args.optimizations.split(",")
    records = replay_mutations(api, names, args.replays, args.tolerant)
    lifecycle = {
        name: dict(writer=verify_writer_replay(api, True, 2, name), scratch=verify_scratch_bounds(api, name))
        for name in names
    }
    args.output.write_text(json.dumps(dict(passed=True, records=records, lifecycle=lifecycle), indent=2) + "\n")
    print("GROUP_PIPELINE_VERIFIED", len(records), "mutation cases", len(lifecycle), "lifecycle controls", flush=True)


if __name__ == "__main__":
    main()

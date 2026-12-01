# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-page Cube layout probe. Not complete attention or model inference.

Q/P encoding, online softmax, guards, page lookup and cross-core handshakes
are excluded in BOTH paths. Packed Q/P are prepared before timing. The
additional P-pack traffic is disclosed; measured products are independently
validated. No production dispatch uses this experimental operator.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_cube_graph import capture, elapsed


def one_case(jobs, rows, dtype, rounds, iterations):
    torch.manual_seed(137)
    is_int8 = dtype == torch.int8
    make = lambda shape: (
        torch.randint(-127, 128, shape, dtype=dtype, device="npu")
        if is_int8
        else torch.randn(shape, dtype=dtype, device="npu") * 0.2
    )
    q = make((jobs, 2, rows, 128))
    k, v = make((jobs, 2, 128, 128)), make((jobs, 2, 128, 128))
    p = make(tuple(q.shape))
    pq = q.reshape(jobs, 2 * rows, 128).contiguous()
    pp = torch.zeros(jobs, 2 * rows, 256, dtype=dtype, device="npu")
    pp[:, :rows, :128].copy_(p[:, 0])
    pp[:, rows:, 128:].copy_(p[:, 1])
    outputs, runs, graphs = {}, {}, {}
    for mode, paired in (("one_page", False), ("two_pages", True)):
        result_dtype = torch.int32 if is_int8 else torch.float32
        score = torch.empty(q.shape, dtype=result_dtype, device="npu")
        result = torch.empty_like(score)
        run = lambda s=score, o=result, paired=paired: torch.ops.pspkv_pair_probe.products(
            q, k, v, p, pq, pp, s, o, paired
        )
        outputs[mode] = (score, result)
        runs[mode] = run
        graphs[mode] = capture(run)
    checks = []
    # This checks valid diagonal selection, not merely agreement between two
    # similarly indexed Cube paths. CPU FP32 is exact for these INT8 sums.
    for mutation in ("initial", "query", "probability"):
        if mutation == "query":
            q.copy_(make(tuple(q.shape)))
        if mutation == "probability":
            p.copy_(make(tuple(p.shape)))
            pp[:, :rows, :128].copy_(p[:, 0])
            pp[:, rows:, 128:].copy_(p[:, 1])
        # Captured products must not race asynchronous fixture updates on a
        # different stream. This fence is outside all measured replay loops.
        torch.npu.synchronize()
        # Check the independently packed operands as well as Cube outputs.
        expected_p = torch.zeros(jobs, 2 * rows, 256, dtype=dtype)
        expected_p[:, :rows, :128].copy_(p.cpu()[:, 0])
        expected_p[:, rows:, 128:].copy_(p.cpu()[:, 1])
        torch.testing.assert_close(pp.cpu(), expected_p, atol=0, rtol=0, msg=f"packed P/{mutation}")
        torch.testing.assert_close(pq.cpu(), q.cpu().reshape_as(pq), atol=0, rtol=0, msg=f"packed Q/{mutation}")
        for graph in graphs.values():
            graph.replay()
        torch.npu.synchronize()
        selected = [tensor[:4].cpu().float() for tensor in (q, k, v, p)]
        expected = (selected[0] @ selected[1].transpose(-1, -2), selected[3] @ selected[2])
        for mode, tensors in outputs.items():
            for index, tensor in enumerate(tensors):
                actual = tensor.cpu()
                torch.testing.assert_close(
                    actual[:4].float(),
                    expected[index],
                    atol=0 if is_int8 else 2e-5,
                    rtol=0 if is_int8 else 2e-4,
                    msg=f"{dtype}/{rows}/{mutation}/{mode}/{('QK', 'PV')[index]}",
                )
                torch.testing.assert_close(actual, outputs["one_page"][index].cpu(), atol=0, rtol=0)
        checks.append(mutation)
    samples = {mode: [] for mode in graphs}
    for round_index in range(rounds):
        order = list(graphs) if round_index % 2 == 0 else list(reversed(graphs))
        for mode in order:
            samples[mode].append(elapsed(graphs[mode].replay, iterations))
    ms = {mode: statistics.median(value) for mode, value in samples.items()}
    element_bytes = q.element_size()
    record = dict(
        jobs=jobs,
        rows_per_page=rows,
        dtype=str(dtype),
        ms=ms,
        samples_ms=samples,
        checks=checks,
        reduction_pct=100 * (1 - ms["two_pages"] / ms["one_page"]),
        physical_mac_per_job=2 * 16 * 128 * 128 * 2,
        useful_mac_per_job=2 * rows * 128 * 128 * 2,
        score_export_bytes_per_job=2 * rows * 128 * 4,
        p_gm_operand_bytes_per_job={
            "one_page": 2 * rows * 128 * element_bytes,
            "two_pages": 2 * rows * 256 * element_bytes,
        },
    )
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default="64,512,2048")
    parser.add_argument("--rows", default="2,4,8")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.ops.load_library(str(args.library))
    payload = dict(
        kind="preencoded_cube_product_layout_probe_not_attention",
        fixture_updates_synchronized_before_replay=True,
        kv_transfers="two independent source-page DMA calls in both paths; dense physical fixture",
        exclusions=["Q/P encoding", "softmax", "selection", "page lookup", "P packing", "cross-core handshake"],
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        records=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for jobs in map(int, args.jobs.split(",")):
        for rows in map(int, args.rows.split(",")):
            for dtype in (torch.float16, torch.int8):
                payload["records"].append(one_case(jobs, rows, dtype, args.rounds, args.iterations))
                args.output.write_text(json.dumps(payload, indent=2))
    print("PRE-ENCODED PRODUCTS ONLY; packing/attention/synchronization excluded")
    print("Jobs | Rows/page | Dtype | One-page us | Two-page us | reduction%")
    for row in payload["records"]:
        print(
            f"{row['jobs']} | {row['rows_per_page']} | {row['dtype']} | "
            f"{1000 * row['ms']['one_page']:.3f} | {1000 * row['ms']['two_pages']:.3f} | {row['reduction_pct']:+.2f}"
        )


if __name__ == "__main__":
    main()

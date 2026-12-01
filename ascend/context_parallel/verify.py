# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""NPU/HCCL correctness tests against dense FP32 attention over rounded KV."""

import argparse
import datetime
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from attention_math import zigzag_positions
from experiment import Runtime


def dense(q, k, v, positions, scale):
    b, heads, count, dim = q.shape
    kv_heads, length = k.shape[1:3]
    q = q.reshape(b * kv_heads, heads // kv_heads * count, dim)
    scores = torch.bmm(q, k.reshape(b * kv_heads, length, dim).transpose(1, 2)) * scale
    scores.masked_fill_(
        torch.arange(length, device=q.device)[None, :]
        > positions.repeat(heads // kv_heads)[:, None],
        -torch.inf,
    )
    out = torch.bmm(scores.softmax(-1), v.reshape(b * kv_heads, length, dim))
    return out.reshape(b, heads, count, dim).transpose(1, 2)


def benchmark_ring(raw_k, raw_v, local_indices, world, rank, rounds):
    if world < 2:
        raise ValueError("Ring benchmark requires at least two ranks")
    payloads = {
        mode: torch.stack((raw_k[:, :, local_indices], raw_v[:, :, local_indices]))
        .to(dtype)
        .contiguous()
        for mode, dtype in (("fp32", torch.float32), ("fp16", torch.float16))
    }
    buffers = {
        mode: [torch.empty_like(value) for _ in range(min(2, world - 1))]
        for mode, value in payloads.items()
    }

    def exchange(mode):
        current = payloads[mode]
        for hop in range(world - 1):
            receive = buffers[mode][hop % len(buffers[mode])]
            requests = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, current, (rank + 1) % world),
                    dist.P2POp(dist.irecv, receive, (rank - 1) % world),
                ]
            )
            for request in requests:
                request.wait()
            current = receive

    for _ in range(2):
        for mode in payloads:
            exchange(mode)
    torch.npu.synchronize()
    result = {mode: [] for mode in payloads}
    for repeat in range(rounds):
        order = list(payloads)
        for mode in order if repeat % 2 == 0 else reversed(order):
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            exchange(mode)
            torch.npu.synchronize()
            elapsed = torch.tensor([(time.perf_counter() - start) * 1000], device="npu")
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            result[mode].append(elapsed.item())
    return dict(
        max_rank_round_ms=result,
        payload_sent_per_rank={
            mode: value.numel() * value.element_size() * (world - 1)
            for mode, value in payloads.items()
        },
        scope="warm ring communication only; host/device sync included; no model",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library", type=Path, default=Path("/cpassets/libcp-fp32-cube-v2.so")
    )
    parser.add_argument("--input", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=Path("/results"))
    parser.add_argument("--benchmark-ring", action="store_true")
    parser.add_argument("--ring-rounds", type=int, default=6)
    args = parser.parse_args()
    rank, world, local = (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_RANK"]),
    )
    torch.npu.set_device(local)
    torch.npu.matmul.allow_hf32 = False
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=120))
    torch.ops.load_library(str(args.library))
    torch.manual_seed(20261101)
    raw_k = torch.randn(1, 8, args.input, 128, device="npu")
    raw_v = torch.randn_like(raw_k)
    q = torch.randn(1, 32, 4, 128, device="npu")
    positions = torch.tensor(
        [0, args.input // 4, args.input // 2, args.input - 1], device="npu"
    )
    local_indices = torch.tensor(
        zigzag_positions(args.input, world, rank), device="npu"
    )
    config = SimpleNamespace(
        batch=1, outputs=4, profile=True, query_tile=4, kv_tile=1024, splits=4
    )
    rows = []
    with torch.inference_mode():
        for mode in ("fp32", "fp16"):
            rt = Runtime(config, world, rank, mode, args.input)
            rt.positions = positions
            rt.query_position_values = positions.cpu().tolist()
            k, v = raw_k.to(rt.dtype), raw_v.to(rt.dtype)
            local_kv = torch.stack(
                (k[:, :, local_indices], v[:, :, local_indices])
            ).contiguous()
            layer = SimpleNamespace(kv=local_kv, used=args.input // world)
            actual = rt.ring_prefill(q, layer, 128**-0.5)
            reference = dense(q, k.float(), v.float(), positions, 128**-0.5)
            error = (actual - reference).abs().max()
            dist.all_reduce(error, op=dist.ReduceOp.MAX)
            if error.item() > 2e-4:
                raise AssertionError(f"{mode} ring attention error={error.item()}")
            decode_query = q[:, :, -1:].contiguous()
            actual_decode = rt.decode(decode_query, layer, 128**-0.5)
            reference_decode = dense(
                decode_query, k.float(), v.float(), positions[-1:], 128**-0.5
            )
            decode_error = (actual_decode - reference_decode).abs().max()
            dist.all_reduce(decode_error, op=dist.ReduceOp.MAX)
            if decode_error.item() > 2e-4:
                raise AssertionError(
                    f"{mode} decode attention error={decode_error.item()}"
                )
            torch.npu.synchronize()
            rows.append(
                dict(
                    mode=mode,
                    ring_max_abs_error=error.item(),
                    decode_max_abs_error=decode_error.item(),
                    kv_sent_bytes=rt.kv_sent_bytes,
                    profile_ms=rt.profile(),
                )
            )
    if rows[0]["kv_sent_bytes"] != 2 * rows[1]["kv_sent_bytes"]:
        raise AssertionError("FP16 KV payload is not half the FP32 payload")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(passed=True, rank=rank, world=world, input=args.input, cases=rows)
    if args.benchmark_ring:
        report["ring_benchmark"] = benchmark_ring(
            raw_k, raw_v, local_indices, world, rank, args.ring_rounds
        )
    (args.output_dir / f"verify-rank-{rank}.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

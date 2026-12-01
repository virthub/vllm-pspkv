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


def benchmark_cast(rounds=6, repeats=40):
    source = torch.randn(2, 8, 8, 1152, 128, device="npu").half()
    output = torch.empty(2, 8, 8, 1024, 128, device="npu")

    def operation(mode):
        if mode == "fused":
            torch.ops.psp_kv_cp_cast.tile(source, 0, 1024, output)
        elif mode == "copy":
            output[0].copy_(source[0, :, :, :1024])
            output[1].copy_(source[1, :, :, :1024])
        else:
            k = source[0, :, :, :1024].float()
            v = source[1, :, :, :1024].float()
            return k, v

    for mode in ("torch", "copy", "fused"):
        for _ in range(4):
            operation(mode)
    torch.npu.synchronize()
    result = {mode: [] for mode in ("torch", "copy", "fused")}
    for repeat in range(rounds):
        order = list(result)
        for mode in order if repeat % 2 == 0 else reversed(order):
            start, end = (
                torch.npu.Event(enable_timing=True),
                torch.npu.Event(enable_timing=True),
            )
            start.record()
            for _ in range(repeats):
                operation(mode)
            end.record()
            end.synchronize()
            result[mode].append(start.elapsed_time(end) / repeats)
    return dict(
        shape=list(source.shape),
        tile_count=1024,
        round_ms_per_tile=result,
        scope="warm Cast stage only; identical output values; includes enqueue gaps",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library", type=Path, default=Path("/cpassets/libcp-fp32-cube-v2.so")
    )
    parser.add_argument("--input", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=Path("/results"))
    parser.add_argument("--fused-cast", action="store_true")
    parser.add_argument("--fused-writer", action="store_true")
    parser.add_argument(
        "--writer-library", type=Path, default=Path("/cpassets/libcp-writer.so")
    )
    parser.add_argument(
        "--cast-library", type=Path, default=Path("/cpassets/libcp-cast.so")
    )
    parser.add_argument("--benchmark-cast", action="store_true")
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
    if args.fused_cast:
        torch.ops.load_library(str(args.cast_library))
    if args.fused_writer:
        torch.ops.load_library(str(args.writer_library))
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
        batch=1,
        outputs=4,
        profile=True,
        profile_level="all",
        profile_stride=1,
        query_tile=4,
        kv_tile=1024,
        splits=4,
        fused_cast=args.fused_cast,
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
    cast_checks = []
    if args.fused_cast:
        data = torch.randn(2, 2, 3, 257, 128, device="npu").half()
        edge = torch.tensor(
            [0.0, -0.0, 2**-24, -(2**-24), 2**-14, 65504.0, -65504.0],
            device="npu",
            dtype=torch.float16,
        )
        data.flatten()[: edge.numel()].copy_(edge)
        for start, count in ((0, 1), (0, 63), (1, 64), (7, 65), (0, 257), (252, 5)):
            output = torch.empty(2, 2, 3, count, 128, device="npu")
            torch.ops.psp_kv_cp_cast.tile(data, start, count, output)
            expected = data[:, :, :, start : start + count].float()
            if not torch.equal(
                output.cpu().view(torch.int32), expected.cpu().view(torch.int32)
            ):
                raise AssertionError(
                    f"Fused Cast mismatch: start={start} count={count}"
                )
            cast_checks.append(dict(start=start, count=count, bit_exact=True))
    writer_checks = []
    if args.fused_writer:
        new_keys = torch.randn(2, 3, 1, 128, device="npu")
        new_values = torch.randn_like(new_keys)
        lengths = torch.tensor([1, 4], dtype=torch.int32, device="npu")
        for dtype, integer in (
            (torch.float32, torch.int32),
            (torch.float16, torch.int16),
        ):
            keys = torch.zeros(2, 3, 5, 128, device="npu", dtype=dtype)
            values = torch.zeros_like(keys)
            expected_keys, expected_values = keys.clone(), values.clone()
            for batch, slot in ((0, 0), (1, 3)):
                expected_keys[batch, :, slot : slot + 1].copy_(new_keys[batch])
                expected_values[batch, :, slot : slot + 1].copy_(new_values[batch])
            torch.ops.psp_kv_fp32_writer.write(
                new_keys, new_values, keys, values, lengths
            )
            if not (
                torch.equal(keys.cpu().view(integer), expected_keys.cpu().view(integer))
                and torch.equal(
                    values.cpu().view(integer), expected_values.cpu().view(integer)
                )
            ):
                raise AssertionError("Fused writer does not match indexed Torch copy")
            writer_checks.append(dict(dtype=str(dtype), bit_exact=True))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        passed=True,
        rank=rank,
        world=world,
        input=args.input,
        cases=rows,
        cast_checks=cast_checks,
        writer_checks=writer_checks,
    )
    if args.benchmark_cast:
        if not args.fused_cast:
            raise ValueError("--benchmark-cast requires --fused-cast")
        report["cast_benchmark"] = benchmark_cast()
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

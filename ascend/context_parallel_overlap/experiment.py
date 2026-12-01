# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Isolated strict-FP32 Qwen3 context-parallel inference with FP16 KV transport."""

import argparse
import contextlib
import copy
import datetime
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from attention_math import (
    causal_key_count,
    local_decode_length,
    update_online,
    zigzag_positions,
)
from component_profile import attach
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin

ACTIVE = None


class Runtime:
    def __init__(self, args, world, rank, mode, length):
        self.args, self.world, self.rank, self.mode, self.length = (
            args,
            world,
            rank,
            mode,
            length,
        )
        self.dtype = torch.float16 if mode == "fp16" else torch.float32
        self.phase = "prefill"
        self.owner = 0
        self.key_positions = [
            torch.tensor(zigzag_positions(length, world, r), device="npu")
            for r in range(world)
        ]
        self.positions = self.key_positions[rank]
        self.query_position_values = zigzag_positions(length, world, rank)
        self.ring_buffers = None
        self.cast_buffers = {}
        # Reused decode collective buffers; only used with --reuse-buffers.
        self.decode_buffers = {}
        self.lengths = torch.zeros(args.batch, dtype=torch.int32, device="npu")
        self.workspace = torch.empty(128 * 1024 * 1024 // 4, device="npu")
        self.expected_used = None
        self.events = []
        self.host_ranges = {}
        self.profile_opportunities = {}
        self.kv_sent_bytes = 0
        self.kv_received_bytes = 0
        self.collective_tensor_bytes = 0

    @contextlib.contextmanager
    def measure(self, name):
        if not self.args.profile:
            yield
            return
        if self.args.profile_level in {"communication", "sampled"}:
            if self.args.profile_level == "communication" and name not in {
                "kv_ring_communication",
                "decode_fp32_stats_allgather",
            }:
                yield
                return
            key = f"{self.phase}.{name}"
            index = self.profile_opportunities.get(key, 0)
            self.profile_opportunities[key] = index + 1
            if (
                self.phase == "decode"
                and name != "model_forward"
                and index % self.args.profile_stride
            ):
                yield
                return
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        name = f"{self.phase}.{name}"
        start.record()
        host_start = time.perf_counter()
        try:
            yield
        finally:
            end.record()
            self.events.append((name, start, end))
            self.host_ranges[name] = (
                self.host_ranges.get(name, 0.0)
                + (time.perf_counter() - host_start) * 1000
            )

    def profile(self):
        totals = {}
        for name, start, end in self.events:
            totals[name] = totals.get(name, 0.0) + start.elapsed_time(end)
        return totals

    def ring_prefill(self, query, layer, scale):
        # Stream one shard through the ring; never retain all ranks' KV shards.
        batch, heads, length, dim = query.shape
        kv_heads = layer.kv.shape[2]
        group = heads // kv_heads
        states = []
        for lo in range(0, length, self.args.query_tile):
            count = min(self.args.query_tile, length - lo)
            shape = (batch * kv_heads, group * count, 1)
            states.append(
                (
                    torch.full(shape, -torch.inf, device=query.device),
                    torch.zeros(shape, device=query.device),
                    torch.zeros((*shape[:-1], dim), device=query.device),
                )
            )
        with self.measure("kv_pack"):
            current = layer.kv[:, :, :, : layer.used].contiguous()
        if self.ring_buffers is None:
            self.ring_buffers = [
                torch.empty_like(current) for _ in range(min(2, self.world - 1))
            ]
        buffers = self.ring_buffers
        positions = self.key_positions
        # Cast each KV tile once and reuse it across all eligible query tiles.
        # This bounds FP32 scratch and avoids recasting KV for every Q tile.
        query_tiles = [
            query[:, :, lo : min(lo + self.args.query_tile, length)]
            .contiguous()
            .reshape(
                batch * kv_heads, group * min(self.args.query_tile, length - lo), dim
            )
            for lo in range(0, length, self.args.query_tile)
        ]
        pending = None
        for hop in range(self.world):
            owner = (self.rank - hop) % self.world
            receive = None
            if hop + 1 < self.world:
                receive = buffers[hop % len(buffers)]
                if self.args.ring_overlap:
                    # Post the next hop's send/receive before the local compute
                    # so HCCL runs concurrently with this hop's attention.
                    with self.measure("kv_ring_launch"):
                        pending = dist.batch_isend_irecv(
                            [
                                dist.P2POp(
                                    dist.isend, current, (self.rank + 1) % self.world
                                ),
                                dist.P2POp(
                                    dist.irecv, receive, (self.rank - 1) % self.world
                                ),
                            ]
                        )
            limits = [
                causal_key_count(
                    self.length,
                    self.world,
                    owner,
                    self.query_position_values[
                        min(lo + self.args.query_tile, length) - 1
                    ],
                )
                for lo in range(0, length, self.args.query_tile)
            ]
            for start in range(0, max(limits), self.args.kv_tile):
                end = min(start + self.args.kv_tile, max(limits))
                with self.measure("prefill_tile_cast"):
                    if self.args.fused_cast and current.dtype == torch.float16:
                        count = end - start
                        if count not in self.cast_buffers:
                            self.cast_buffers[count] = torch.empty(
                                2, batch, kv_heads, count, dim, device=query.device
                            )
                        decoded = self.cast_buffers[count]
                        torch.ops.psp_kv_cp_cast.tile(current, start, count, decoded)
                        k = decoded[0].reshape(batch * kv_heads, count, dim)
                        v = decoded[1].reshape(batch * kv_heads, count, dim)
                    else:
                        k = (
                            current[0, :, :, start:end]
                            .float()
                            .reshape(batch * kv_heads, end - start, dim)
                        )
                        v = (
                            current[1, :, :, start:end]
                            .float()
                            .reshape(batch * kv_heads, end - start, dim)
                        )
                for index, lo in enumerate(range(0, length, self.args.query_tile)):
                    if limits[index] <= start:
                        continue
                    hi = min(lo + self.args.query_tile, length)
                    with self.measure("prefill_fp32_attention"):
                        scores = (
                            torch.bmm(query_tiles[index], k.transpose(1, 2)) * scale
                        )
                        scores.masked_fill_(
                            positions[owner][None, start:end]
                            > self.positions[lo:hi].repeat(group)[:, None],
                            -torch.inf,
                        )
                        states[index] = update_online(*states[index], scores, v)
            if receive is not None:
                if self.args.ring_overlap:
                    # Only the residual wait is exposed; the transfer itself
                    # overlapped with this hop's local attention.
                    with self.measure("kv_ring_communication"):
                        for request in pending:
                            request.wait()
                    pending = None
                else:
                    with self.measure("kv_ring_communication"):
                        requests = dist.batch_isend_irecv(
                            [
                                dist.P2POp(
                                    dist.isend, current, (self.rank + 1) % self.world
                                ),
                                dist.P2POp(
                                    dist.irecv, receive, (self.rank - 1) % self.world
                                ),
                            ]
                        )
                        for request in requests:
                            request.wait()
                self.kv_sent_bytes += current.numel() * current.element_size()
                self.kv_received_bytes += receive.numel() * receive.element_size()
                current = receive
        out = torch.empty_like(query)
        for (maximum, denominator, accumulator), lo in zip(
            states, range(0, length, self.args.query_tile)
        ):
            hi = min(lo + self.args.query_tile, length)
            out[:, :, lo:hi] = (accumulator / denominator).reshape(
                batch, heads, hi - lo, dim
            )
        return out.transpose(1, 2)

    def decode(self, query, layer, scale):
        query = query.squeeze(2).contiguous()
        out = torch.empty_like(query)
        stats_shape = (*query.shape[:-1], 144)
        if self.args.reuse_buffers:
            statistics = self.decode_buffers.get(("statistics", stats_shape))
            if statistics is None:
                statistics = torch.empty(stats_shape, device=query.device)
                self.decode_buffers[("statistics", stats_shape)] = statistics
        else:
            statistics = torch.empty(stats_shape, device=query.device)
        if self.expected_used is None:
            self.lengths.fill_(layer.used)
        elif layer.used != self.expected_used:
            raise ValueError("Layer KV length differs from shared decode metadata")
        with self.measure("decode_fused_cast_cube"):
            torch.ops.psp_kv_cp_fp32_cube.attention(
                query,
                layer.kv[0],
                layer.kv[1],
                self.lengths,
                out,
                statistics,
                self.workspace,
                self.args.splits,
                scale,
            )
        if self.world == 1:
            return out.unsqueeze(2).transpose(1, 2)
        if self.args.stats_fp16:
            payload = statistics.to(torch.float16)
            gather_shape = (self.world, *payload.shape)
            gathered16 = self.decode_buffers.get(("gathered16", gather_shape))
            if gathered16 is None or not self.args.reuse_buffers:
                gathered16 = torch.empty(
                    gather_shape, dtype=torch.float16, device=query.device
                )
                if self.args.reuse_buffers:
                    self.decode_buffers[("gathered16", gather_shape)] = gathered16
            with self.measure("decode_fp32_stats_allgather"):
                self.collective_tensor_bytes += (
                    payload.numel() * payload.element_size()
                )
                dist.all_gather_into_tensor(gathered16.flatten(0, 1), payload)
            gathered = gathered16.to(torch.float32)
        else:
            gather_shape = (self.world, *statistics.shape)
            gathered = self.decode_buffers.get(("gathered", gather_shape))
            if gathered is None or not self.args.reuse_buffers:
                gathered = torch.empty(gather_shape, device=query.device)
                if self.args.reuse_buffers:
                    self.decode_buffers[("gathered", gather_shape)] = gathered
            with self.measure("decode_fp32_stats_allgather"):
                self.collective_tensor_bytes += (
                    statistics.numel() * statistics.element_size()
                )
                if self.args.async_allgather:
                    work = dist.all_gather_into_tensor(
                        gathered.flatten(0, 1), statistics, async_op=True
                    )
                    work.wait()
                else:
                    dist.all_gather_into_tensor(gathered.flatten(0, 1), statistics)
        with self.measure("decode_native_global_softmax_merge"):
            torch.ops.psp_kv_cp_fp32_cube.merge(gathered, out)
        result = out
        return result.unsqueeze(2).transpose(1, 2)


class CPLayer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, runtime):
        super().__init__()
        self.runtime, self.used = runtime, 0

    def lazy_initialization(self, keys, values):
        batch, heads, _, dim = keys.shape
        rt = self.runtime
        capacity = (
            (rt.length // rt.world + (rt.args.outputs + rt.world - 1) // rt.world + 127)
            // 128
            * 128
        )
        self.kv = torch.empty(
            2, batch, heads, capacity, dim, device=keys.device, dtype=rt.dtype
        )
        self.is_initialized = True

    def update(self, keys, values, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(keys, values)
        rt = self.runtime
        if rt.phase == "prefill" or rt.owner == rt.rank:
            with rt.measure("kv_store_cast"):
                end = self.used + keys.shape[2]
                if end > self.kv.shape[3]:
                    raise ValueError("local KV capacity exceeded")
                if rt.args.fused_writer and keys.shape[2] == 1:
                    if rt.expected_used != end:
                        raise ValueError("Fused writer requires current shared length")
                    torch.ops.psp_kv_fp32_writer.write(
                        keys.contiguous(),
                        values.contiguous(),
                        self.kv[0],
                        self.kv[1],
                        rt.lengths,
                    )
                else:
                    self.kv[0, :, :, self.used : end].copy_(keys)
                    self.kv[1, :, :, self.used : end].copy_(values)
                self.used = end
        return self.kv[0], self.kv[1]

    def get_mask_sizes(self, query_length):
        return self.used + query_length, 0

    def get_seq_length(self):
        return self.used

    def get_max_cache_shape(self):
        return self.kv.shape[3] if self.is_initialized else 0


def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    rt, cache = ACTIVE
    layer = cache.layers[module.layer_idx]
    if query.dtype != torch.float32 or key.dtype != rt.dtype:
        raise ValueError("Expected strict FP32 Q and the selected KV storage dtype")
    if rt.phase == "prefill":
        return rt.ring_prefill(query, layer, scaling), None
    return rt.decode(query, layer, scaling), None


def check_fp32_linear(width):
    for rows in (1, 512):
        x = torch.zeros(rows, width, device="npu")
        w = torch.zeros(128, width, device="npu")
        x[:, :2] = 1
        w[:, 0], w[:, 1] = 1 + 2**-12, -1
        if not torch.equal(
            torch.nn.functional.linear(x, w).cpu(), torch.full((rows, 128), 2**-12)
        ):
            raise ValueError("Strict FP32 matmul check failed")


def barrier(world):
    if world > 1:
        dist.barrier()
    torch.npu.synchronize()


def ascend_profiler(rank, args, tag):
    """Capture one generation with the Ascend/CANN profiler (both ranks)."""
    if not args.ascend_profile:
        return contextlib.nullcontext()
    out_dir = args.ascend_profile_dir / f"{tag}-rank{rank}"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1
    )
    return torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=config,
        record_shapes=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out_dir)),
    )


def run_generation(model, args, ids, mode, rank, world, length):
    global ACTIVE
    rt = Runtime(args, world, rank, mode, length)
    cache = Cache(layers=[CPLayer(rt) for _ in range(model.config.num_hidden_layers)])
    ACTIVE = rt, cache
    hooks = attach(model, rt)
    positions = rt.positions.unsqueeze(0).expand(args.batch, -1)
    prompt = (
        torch.tensor(ids, device="npu")[rt.positions]
        .unsqueeze(0)
        .expand(args.batch, -1)
        .contiguous()
    )
    barrier(world)
    start = time.perf_counter()
    with rt.measure("model_forward"):
        result = model(
            input_ids=prompt,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    torch.npu.synchronize()
    prefill_end = time.perf_counter()
    # Zigzag rank 0 owns the prompt's last token.
    token = result.logits[:, -1].argmax(-1, keepdim=True)
    if world > 1:
        dist.broadcast(token, src=0)
    first_cpu = token.cpu().tolist()
    barrier(world)
    first = time.perf_counter()
    print(
        json.dumps(
            dict(event="first_token", mode=mode, rank=rank, ttft_seconds=first - start)
        ),
        flush=True,
    )
    generated = [token]
    rt.phase = "decode"
    last_logits = result.logits[:, -1]
    for step in range(1, args.outputs):
        rt.owner = (step - 1) % world
        if args.cache_lengths:
            rt.expected_used = local_decode_length(length, world, rank, step)
            rt.lengths.fill_(rt.expected_used)
        position = torch.full(
            (args.batch, 1), length + step - 1, dtype=torch.long, device="npu"
        )
        with rt.measure("model_forward"):
            result = model(
                input_ids=token,
                position_ids=position,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        last_logits = result.logits[:, -1]
        token = last_logits.argmax(-1, keepdim=True)
        if world > 1:
            dist.broadcast(token, src=0)
        generated.append(token)
        if step % args.progress_every == 0:
            print(
                json.dumps(
                    dict(
                        event="decode_progress",
                        mode=mode,
                        rank=rank,
                        output_tokens=step + 1,
                    )
                ),
                flush=True,
            )
    output = torch.cat(generated, dim=1).cpu().tolist()
    barrier(world)
    end = time.perf_counter()
    logits = last_logits.cpu()
    row = dict(
        mode=mode,
        rank=rank,
        world_size=world,
        input_tokens=length,
        output_tokens=args.outputs,
        batch=args.batch,
        ttft_seconds=first - start,
        prefill_seconds=prefill_end - start,
        decode_seconds=end - first,
        total_seconds=end - start,
        kv_sent_bytes=rt.kv_sent_bytes,
        kv_received_bytes=rt.kv_received_bytes,
        collective_tensor_bytes=rt.collective_tensor_bytes,
        local_kv_bytes=sum(
            layer.kv.numel() * layer.kv.element_size() for layer in cache.layers
        ),
        token_ids=output,
        first_token_ids=first_cpu,
        profile_ms=rt.profile(),
        profile_host_range_ms=rt.host_ranges,
        profile_opportunities=rt.profile_opportunities,
        profile_counts={
            name: sum(x[0] == name for x in rt.events)
            for name in {x[0] for x in rt.events}
        },
        prefill_includes_kv_cast_and_ring=True,
    )
    ACTIVE = None
    for hook in hooks:
        hook.remove()
    del cache, rt, result
    return row, logits


def main():
    started = time.perf_counter()
    startup = {"python_imports_complete_ns": time.time_ns()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507"),
    )
    parser.add_argument(
        "--library", type=Path, default=Path("/cpassets/libcp-fp32-cube-v2.so")
    )
    parser.add_argument("--text", type=Path, default=Path("/run32/text.txt"))
    parser.add_argument("--input", type=int, default=4096)
    parser.add_argument("--outputs", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--modes", default="fp32,fp16")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--query-tile", type=int, default=256)
    parser.add_argument("--kv-tile", type=int, default=4096)
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--profile-level", choices=("all", "communication", "sampled"), default="all"
    )
    parser.add_argument("--profile-stride", type=int, default=1)
    parser.add_argument("--fused-cast", action="store_true")
    parser.add_argument("--cache-lengths", action="store_true")
    parser.add_argument("--fused-writer", action="store_true")
    parser.add_argument("--ring-overlap", action="store_true")
    parser.add_argument("--stats-fp16", action="store_true")
    parser.add_argument("--reuse-buffers", action="store_true")
    parser.add_argument("--async-allgather", action="store_true")
    parser.add_argument("--ascend-profile", action="store_true")
    parser.add_argument(
        "--ascend-profile-dir", type=Path, default=Path("/results/ascend-profile")
    )
    parser.add_argument("--ascend-profile-outputs", type=int, default=1)
    parser.add_argument("--ascend-profile-mode", default="fp16")
    parser.add_argument(
        "--writer-library", type=Path, default=Path("/cpassets/libcp-writer.so")
    )
    parser.add_argument(
        "--cast-library", type=Path, default=Path("/cpassets/libcp-cast.so")
    )
    parser.add_argument("--warmup-input", type=int, default=256)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--progress-every", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("/results"))
    args = parser.parse_args()
    if args.profile_stride < 1:
        parser.error("profile stride must be positive")
    if args.fused_writer:
        args.cache_lengths = True
    rank, world, local_rank = (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_RANK"]),
    )
    if (
        args.input % (2 * world)
        or min(
            args.input,
            args.outputs,
            args.batch,
            args.rounds,
            args.query_tile,
            args.kv_tile,
            args.progress_every,
        )
        < 1
    ):
        parser.error("positive sizes and input divisible by 2*CP required")
    if args.reference and args.input > 4096:
        parser.error("single-card correctness reference is limited to input <=4096")
    if not 1 <= args.splits <= 32 or set(args.modes.split(",")) - {"fp32", "fp16"}:
        parser.error("invalid splits or modes")
    torch.set_num_threads(4)
    torch.manual_seed(20261101)
    torch.npu.set_device(local_rank)
    torch.npu.matmul.allow_hf32 = False
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=300))
    dist.barrier()
    startup["hccl_ready_ns"] = time.time_ns()
    model_config = json.loads((args.model / "config.json").read_text())
    check_fp32_linear(model_config["hidden_size"])
    torch.ops.load_library(str(args.library))
    if args.fused_cast:
        torch.ops.load_library(str(args.cast_library))
    if args.fused_writer:
        torch.ops.load_library(str(args.writer_library))
    AttentionInterface.register("pspkv_context_parallel", attention)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float32,
            attn_implementation="pspkv_context_parallel",
        )
        .eval()
        .npu()
    )
    startup["model_loaded_ns"] = time.time_ns()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Model must be FP32")
    if args.input + args.outputs > model.config.max_position_embeddings:
        raise ValueError("Requested context exceeds model limit")
    raw = tokenizer.encode(args.text.read_text(), add_special_tokens=False)
    ids = (raw * ((args.input + len(raw) - 1) // len(raw)))[: args.input]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        complete=False,
        startup=startup,
        rank=rank,
        world_size=world,
        compute_dtype="float32",
        allow_hf32=False,
        model=str(args.model),
        prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        arguments=vars(args)
        | {k: str(v) for k, v in vars(args).items() if isinstance(v, Path)},
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        cast_library_sha256=hashlib.sha256(args.cast_library.read_bytes()).hexdigest()
        if args.fused_cast
        else None,
        writer_library_sha256=hashlib.sha256(
            args.writer_library.read_bytes()
        ).hexdigest()
        if args.fused_writer
        else None,
        cases=[],
        timing_scope=(
            "request excludes startup/model loading; "
            "worker main wall excludes Python imports"
        ),
        caveats=[
            "prefill: bounded FP32 GM Cast tiles; decode: native fused Cast/Cube",
            "no ring communication/compute overlap yet",
        ],
    )
    output_path = args.output_dir / f"rank-{rank}.json"
    barrier(world)
    with torch.inference_mode():
        if args.reference and rank == 0:
            reference, reference_logits = run_generation(
                model, args, ids, "fp32", 0, 1, args.input
            )
            report["single_card_reference"] = reference
        barrier(world)
        warmup = copy.copy(args)
        warmup.outputs, warmup.profile = min(4, args.outputs), False
        warmup_length = min(args.input, max(2 * world, args.warmup_input))
        warmup_length = warmup_length // (2 * world) * (2 * world)
        for mode in args.modes.split(","):
            run_generation(
                model, warmup, ids[:warmup_length], mode, rank, world, warmup_length
            )
        barrier(world)
        report["startup"]["warmup_complete_ns"] = time.time_ns()
        print(json.dumps(dict(event="warmup_complete", rank=rank)), flush=True)
        if args.ascend_profile:
            prof_args = copy.copy(args)
            prof_args.outputs = args.ascend_profile_outputs
            prof_args.profile = False
            prof_args.reference = False
            tag = f"{args.ascend_profile_mode}-out{prof_args.outputs}"
            prof_started = time.perf_counter()
            with ascend_profiler(rank, args, tag) as prof:
                row, _ = run_generation(
                    model,
                    prof_args,
                    ids,
                    args.ascend_profile_mode,
                    rank,
                    world,
                    args.input,
                )
                if prof is not None:
                    prof.step()
            torch.npu.synchronize()
            row["round"] = 0
            row["profiled_wall_seconds"] = time.perf_counter() - prof_started
            row["ascend_profile_tag"] = tag
            report["cases"].append(row)
            print(
                json.dumps({k: v for k, v in row.items() if k != "token_ids"}),
                flush=True,
            )
            report["complete"] = True
            barrier(world)
            report["worker_main_wall_seconds"] = time.perf_counter() - started
            output_path.write_text(json.dumps(report, indent=2))
            dist.destroy_process_group()
            return
        for repeat in range(args.rounds):
            modes = args.modes.split(",")
            for mode in modes if repeat % 2 == 0 else reversed(modes):
                row, logits = run_generation(
                    model, args, ids, mode, rank, world, args.input
                )
                row["round"] = repeat
                if args.reference and rank == 0:
                    row["single_card_reference_tokens_equal"] = (
                        row["token_ids"] == reference["token_ids"]
                    )
                    row["last_logits_max_abs_diff_vs_single_fp32"] = (
                        (logits - reference_logits).abs().max().item()
                    )
                report["cases"].append(row)
                output_path.write_text(json.dumps(report, indent=2))
                print(
                    json.dumps({k: v for k, v in row.items() if k != "token_ids"}),
                    flush=True,
                )
    report["complete"] = True
    barrier(world)
    report["worker_main_wall_seconds"] = time.perf_counter() - started
    output_path.write_text(json.dumps(report, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

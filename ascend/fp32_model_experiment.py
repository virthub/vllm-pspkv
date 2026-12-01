# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Controlled HF Qwen3 FP32 inference experiment, not a vLLM serving benchmark.

Decode casts FP16 KV in UB; the Cube path also uses bounded FP32 GM tiles.
Prefill uses bounded FP32 tiles through Torch, included in reported time.
"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin

ACTIVE = None


def record_decode_checkpoint(count, start, decode_start, mode, repeat, last_token=None):
    torch.npu.synchronize()
    last_token_ids = last_token.cpu().tolist() if last_token is not None else None
    boundary = time.perf_counter()
    checkpoint = {
        "output_tokens": count,
        "decode_seconds": boundary - decode_start,
        "total_seconds": boundary - start,
    }
    if last_token_ids is not None:
        checkpoint["last_token_ids"] = last_token_ids
    print({"mode": mode, "round": repeat, **checkpoint}, flush=True)
    return checkpoint


def check_fp32_linear():
    """Reject reduced mantissa arithmetic for decode and prefill shapes."""
    for rows in (1, 512):
        x = torch.zeros(rows, 2560, dtype=torch.float32, device="npu")
        weight = torch.zeros(128, 2560, dtype=torch.float32, device="npu")
        x[:, :2] = 1
        weight[:, 0], weight[:, 1] = 1 + 2**-12, -1
        actual = torch.nn.functional.linear(x, weight).cpu()
        assert torch.equal(actual, torch.full_like(actual, 2**-12))


class StoredLayer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, capacity, dtype, transposed_v):
        super().__init__()
        self.capacity, self.dtype, self.used = capacity, dtype, 0
        self.transposed_v = transposed_v

    def lazy_initialization(self, key_states, value_states):
        b, h, _, d = key_states.shape
        self.keys = torch.zeros(
            b, h, self.capacity, d, device=key_states.device, dtype=self.dtype
        )
        shape = (b, h, d, self.capacity) if self.transposed_v else self.keys.shape
        self.values = torch.zeros(shape, device=key_states.device, dtype=self.dtype)
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        end = self.used + key_states.shape[2]
        if end > self.capacity:
            raise ValueError("cache capacity exceeded")
        if key_states.shape[2] == 1 and ACTIVE.fused_writer and not self.transposed_v:
            torch.ops.psp_kv_fp32_writer.write(
                key_states.contiguous(),
                value_states.contiguous(),
                self.keys,
                self.values,
                ACTIVE.lengths,
            )
            self.used = end
            return self.keys, self.values
        self.keys[:, :, self.used : end].copy_(key_states)
        if self.transposed_v:
            self.values[:, :, :, self.used : end].copy_(value_states.transpose(-1, -2))
        else:
            self.values[:, :, self.used : end].copy_(value_states)
        self.used = end
        return self.keys, self.values

    def get_mask_sizes(self, query_length):
        return self.used + query_length, 0

    def get_seq_length(self):
        return self.used

    def get_max_cache_shape(self):
        return self.capacity


def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    cache = ACTIVE
    state = cache.layers[module.layer_idx]
    if not getattr(state, "checked_dtype", False):
        assert query.dtype == torch.float32
        assert key.dtype == value.dtype == state.dtype
        state.checked_dtype = True
    length, qlen = state.used, query.shape[2]
    b, heads, _, dim = query.shape
    kv = key.shape[1]
    if qlen == 1 and cache.mode.endswith(("vector", "cube")):
        out = torch.empty(b, heads, dim, dtype=torch.float32, device=query.device)
        operator = (
            torch.ops.psp_kv_fp32_cube.attention
            if cache.mode.endswith("cube")
            else torch.ops.psp_kv_fp32_vector.attention
        )
        operator(
            query.squeeze(2).contiguous(),
            key,
            value,
            cache.lengths,
            out,
            cache.scratch,
            cache.splits,
            scaling,
        )
        return out.unsqueeze(1), None
    if qlen == 1:
        # Native grouped BMM baseline: no head-wise KV expansion and no
        # artificial per-tile Python loop on the uncompressed path.
        q = query.squeeze(2).reshape(b * kv, heads // kv, dim)
        # Keep the capacity stride intact. A changing length slice can force
        # hidden contiguous copies inside BMM; mask the small unused tail.
        capacity = key.shape[2]
        k = key.float().reshape(b * kv, capacity, dim)
        v = (
            (value.transpose(-1, -2) if state.transposed_v else value)
            .float()
            .reshape(b * kv, capacity, dim)
        )
        scores = torch.bmm(q, k.transpose(1, 2)) * scaling
        scores[:, :, length:] = -torch.inf
        out = torch.bmm(scores.softmax(-1), v).reshape(b, heads, dim)
        return out.unsqueeze(1), None
    # Identical FP32 math for all prefill paths. Tile Cast has bounded GM
    # scratch; no persistent FP32 shadow of the FP16 cache is retained.
    result = torch.empty_like(query)
    offset = length - qlen
    query_tile = getattr(cache, "prefill_query_tile", 0) or (256 if b <= 4 else 64)
    group = heads // kv
    for lo in range(0, qlen, query_tile):
        hi = min(qlen, lo + query_tile)
        q = query[:, :, lo:hi].reshape(b * kv, group * (hi - lo), dim)
        acc = torch.zeros_like(q)
        maximum = torch.full((*q.shape[:-1], 1), -torch.inf, device=q.device)
        denom = torch.zeros_like(maximum)
        positions = torch.arange(offset + lo, offset + hi, device=q.device).repeat(
            group
        )
        for start in range(0, min(length, offset + hi), 4096):
            end = min(length, start + 4096)
            k = key[:, :, start:end].float().reshape(b * kv, end - start, dim)
            v = (
                (
                    value[:, :, :, start:end].transpose(-1, -2)
                    if state.transposed_v
                    else value[:, :, start:end]
                )
                .float()
                .reshape(b * kv, end - start, dim)
            )
            s = torch.bmm(q, k.transpose(1, 2)) * scaling
            mask = (
                torch.arange(start, end, device=q.device)[None, :] > positions[:, None]
            )
            s.masked_fill_(mask, -torch.inf)
            m = torch.maximum(maximum, s.amax(-1, keepdim=True))
            alpha = torch.exp(maximum - m)
            p = torch.exp(s - m)
            acc = acc * alpha + torch.bmm(p, v)
            denom = denom * alpha + p.sum(-1, keepdim=True)
            maximum = m
        result[:, :, lo:hi] = (acc / denom).reshape(b, heads, hi - lo, dim)
    return result.transpose(1, 2), None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--cube-library", type=Path)
    parser.add_argument("--writer-library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--cases", default="8192:1,8192:8,32768:1")
    parser.add_argument("--outputs", type=int, default=128)
    parser.add_argument(
        "--output-checkpoints",
        default="",
        help="Comma-separated output counts for cumulative synchronized timings",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup-rounds", type=int, default=1)
    parser.add_argument("--warmup-tokens", type=int, default=0)
    parser.add_argument(
        "--prefill-query-tile", type=int, choices=(0, 32, 64, 128, 256), default=0
    )
    parser.add_argument("--splits", type=int, default=4)
    parser.add_argument("--split-overrides", default="")
    parser.add_argument("--modes", default="fp32_torch,fp32_vector,fp16_vector")
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--measure-ttft", action="store_true")
    parser.add_argument("--quantize-after-prefill", action="store_true")
    parser.add_argument("--task-suite", type=Path)
    parser.add_argument("--reference-mode", default="fp32_torch")
    args = parser.parse_args()
    if args.measure_ttft and args.quality:
        parser.error("TTFT measurement and teacher-forced quality scoring are separate")
    output_checkpoints = sorted(
        {int(n) for n in args.output_checkpoints.split(",") if n}
    )
    if any(n < 1 or n > args.outputs for n in output_checkpoints):
        parser.error("output checkpoints must be in [1, outputs]")
    if output_checkpoints and args.quality:
        parser.error("output checkpoints measure free generation, not quality scoring")
    split_overrides = {}
    for specification in filter(None, args.split_overrides.split(",")):
        mode, count = specification.split(":")
        split_overrides[mode] = int(count)
        if not 1 <= split_overrides[mode] <= 32:
            parser.error("split overrides must be in [1,32]")
    torch.set_num_threads(4)
    torch.manual_seed(20261029)
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.set_float32_matmul_precision("highest")
    check_fp32_linear()
    torch.ops.load_library(str(args.library))
    if args.cube_library:
        torch.ops.load_library(str(args.cube_library))
    if args.writer_library:
        torch.ops.load_library(str(args.writer_library))
    AttentionInterface.register("pspkv_fp32", attention)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, attn_implementation="pspkv_fp32"
        )
        .eval()
        .npu()
    )
    assert all(p.dtype == torch.float32 for p in model.parameters())
    tokens = tokenizer.encode(args.text.read_text(), add_special_tokens=False)
    specifications = []
    if args.task_suite:
        if args.quality:
            parser.error(
                "task generation and teacher-forced suffix scoring are separate"
            )
        for task in json.loads(args.task_suite.read_text()):
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": task["question"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            task_ids = tokenizer.encode(rendered, add_special_tokens=False)
            specifications.append((len(task_ids), 1, task_ids, task))
    else:
        for specification in args.cases.split(","):
            length, batch = map(int, specification.split(":"))
            specifications.append((length, batch, None, None))
    report = {
        "model": str(args.model),
        "compute_dtype": "float32",
        "allow_hf32": False,
        "linear_low_bits_check_passed": True,
        "key_layout": "B,H,capacity,D",
        "value_layout": "original for Torch baseline; transposed for Vector",
        "baseline": "FP32 grouped BMM over full capacity, unused tail masked",
        "quantize_after_prefill": args.quantize_after_prefill,
        "fused_writer": bool(args.writer_library),
        "reference_mode": args.reference_mode,
        "ttft_policy": "first CPU token after cache conversion"
        if args.measure_ttft
        else None,
        "prefill_query_tile": args.prefill_query_tile,
        "output_checkpoints": output_checkpoints,
        "framework": "transformers-controlled-batch",
        "cases": [],
        "complete": False,
    }
    modes = args.modes.split(",")
    global ACTIVE
    with torch.inference_mode():
        for length, batch, task_ids, task in specifications:
            ids = (
                task_ids + [tokenizer.eos_token_id] * args.outputs
                if task_ids is not None
                else (tokens * ((length + args.outputs) // len(tokens) + 1))[
                    : length + args.outputs
                ]
            )
            prompt = torch.tensor(
                [ids[:length]] * batch, dtype=torch.long, device="npu"
            )
            warmups = 0 if args.quality else args.warmup_rounds
            for repeat in range(-warmups, args.rounds):
                if args.quality:
                    offset = repeat * (length + args.outputs)
                    corpus = tokens * (
                        (offset + length + args.outputs) // len(tokens) + 1
                    )
                    ids = corpus[offset : offset + length + args.outputs]
                    prompt = torch.tensor(
                        [ids[:length]] * batch, dtype=torch.long, device="npu"
                    )
                references = {}
                order = (
                    modes if args.quality or repeat % 2 == 0 else list(reversed(modes))
                )
                for mode in order:
                    run_length = (
                        min(length, args.warmup_tokens)
                        if repeat < 0 and args.warmup_tokens > 0
                        else length
                    )
                    run_outputs = (
                        min(args.outputs, 8)
                        if repeat < 0 and args.warmup_tokens > 0
                        else args.outputs
                    )
                    prompt_hash = hashlib.sha256(
                        json.dumps(ids[:run_length], separators=(",", ":")).encode()
                    ).hexdigest()
                    gc.collect()
                    torch.npu.empty_cache()
                    torch.npu.reset_peak_memory_stats()
                    cap = (length + args.outputs + 127) // 128 * 128
                    dtype = torch.float16 if mode.startswith("fp16") else torch.float32
                    initial_dtype = (
                        torch.float32 if args.quantize_after_prefill else dtype
                    )
                    ACTIVE = Cache(
                        layers=[
                            StoredLayer(cap, initial_dtype, mode.endswith("vector"))
                            for _ in range(model.config.num_hidden_layers)
                        ]
                    )
                    ACTIVE.mode = mode
                    ACTIVE.prefill_query_tile = args.prefill_query_tile
                    ACTIVE.splits = split_overrides.get(mode, args.splits)
                    ACTIVE.fused_writer = bool(args.writer_library)
                    ACTIVE.lengths = torch.empty(batch, dtype=torch.int32, device="npu")
                    ACTIVE.scratch = torch.empty(
                        max(
                            batch
                            * model.config.num_attention_heads
                            * ACTIVE.splits
                            * 144,
                            128 * 1024 * 1024 // 4 if mode.endswith("cube") else 0,
                        ),
                        device="npu",
                    )
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    for lo in range(0, run_length, 512):
                        hi = min(run_length, lo + 512)
                        ACTIVE.lengths.fill_(hi)
                        result = model(
                            input_ids=prompt[:, lo:hi],
                            past_key_values=ACTIVE,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        if hi % 16384 == 0:
                            print(
                                {
                                    "mode": mode,
                                    "prefill_tokens": hi,
                                    "batch": batch,
                                    "elapsed_host_seconds": time.perf_counter() - start,
                                },
                                flush=True,
                            )
                    token = result.logits[:, -1].argmax(-1, keepdim=True)
                    torch.npu.synchronize()
                    prefill_compute_end = time.perf_counter()
                    if args.quantize_after_prefill and dtype == torch.float16:
                        for state in ACTIVE.layers:
                            state.keys = state.keys.half()
                            state.values = state.values.half()
                            state.dtype = torch.float16
                            state.checked_dtype = False
                        del state
                        torch.npu.synchronize()
                    prefill_end = time.perf_counter()
                    decode_start = prefill_end
                    first_token_ids = None
                    if args.measure_ttft:
                        first_token_ids = token.cpu().tolist()
                        decode_start = time.perf_counter()
                        print(
                            {
                                "event": "first_token",
                                "mode": mode,
                                "round": repeat,
                                "input_tokens": run_length,
                                "batch": batch,
                                "ttft_seconds": decode_start - start,
                                "first_token_ids": first_token_ids,
                            },
                            flush=True,
                        )
                    generated = [token]
                    scores = []
                    decode_checkpoints = []

                    if repeat >= 0 and 1 in output_checkpoints:
                        decode_checkpoints.append(
                            record_decode_checkpoint(
                                1,
                                start,
                                decode_start,
                                mode,
                                repeat,
                                token if args.measure_ttft else None,
                            )
                        )
                    if args.quality:
                        token.fill_(ids[length])
                    for step in range(1, run_outputs):
                        ACTIVE.lengths.fill_(run_length + step)
                        result = model(
                            input_ids=token,
                            past_key_values=ACTIVE,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        token = result.logits[:, -1].argmax(-1, keepdim=True)
                        if args.quality:
                            logp = result.logits[0, -1].float().log_softmax(-1)
                            score = {
                                "position": step,
                                "target": ids[length + step],
                                "nll": -logp[ids[length + step]].item(),
                                "top1": token[0, 0].item(),
                            }
                            if step == 1 or step % 32 == 0:
                                distribution = logp.cpu()
                                if mode == args.reference_mode:
                                    references[step] = distribution
                                elif step in references:
                                    ref = references[step].double()
                                    score["kl"] = (
                                        (ref.exp() * (ref - distribution.double()))
                                        .sum()
                                        .item()
                                    )
                            scores.append(score)
                            token.fill_(ids[length + step])
                        generated.append(token)
                        if repeat >= 0 and step + 1 in output_checkpoints:
                            decode_checkpoints.append(
                                record_decode_checkpoint(
                                    step + 1,
                                    start,
                                    decode_start,
                                    mode,
                                    repeat,
                                    token if args.measure_ttft else None,
                                )
                            )
                    torch.npu.synchronize()
                    cpu_tokens = (
                        torch.cat(generated, dim=1).cpu().tolist()
                        if args.measure_ttft
                        else None
                    )
                    end = time.perf_counter()
                    row = {
                        "mode": mode,
                        "splits": ACTIVE.splits,
                        "prefill_query_tile": args.prefill_query_tile
                        or (256 if batch <= 4 else 64),
                        "value_layout": "transposed"
                        if mode.endswith("vector")
                        else "original",
                        "input_tokens": run_length,
                        "requested_input_tokens": length,
                        "batch": batch,
                        "output_tokens": run_outputs,
                        "round": repeat,
                        "warmup": repeat < 0,
                        "prompt_token_sha256": prompt_hash,
                        "prefill_seconds": prefill_end - start,
                        "prefill_compute_seconds": prefill_compute_end - start,
                        "cache_conversion_seconds": prefill_end - prefill_compute_end,
                        "decode_seconds": end - decode_start,
                        "total_seconds": end - start,
                        "decode_tokens_per_second": batch
                        * (run_outputs - 1)
                        / (end - decode_start),
                        "cache_bytes": sum(
                            s.keys.numel() * s.keys.element_size() * 2
                            for s in ACTIVE.layers
                        ),
                        "peak_allocated_bytes": torch.npu.max_memory_allocated(),
                        "token_ids": cpu_tokens
                        if cpu_tokens is not None
                        else torch.cat(generated, dim=1).cpu().tolist(),
                        "quality_only": args.quality,
                        "scores": scores,
                    }
                    if args.measure_ttft:
                        row.update(
                            {
                                "ttft_seconds": decode_start - start,
                                "first_token_transfer_seconds": decode_start
                                - prefill_end,
                                "first_token_ids": first_token_ids,
                            }
                        )
                    if output_checkpoints:
                        row["decode_checkpoints"] = decode_checkpoints
                    if task is not None:
                        sequence = row["token_ids"][0]
                        if tokenizer.eos_token_id in sequence:
                            sequence = sequence[
                                : sequence.index(tokenizer.eos_token_id)
                            ]
                        response = tokenizer.decode(
                            sequence, skip_special_tokens=True
                        ).strip()
                        row.update(
                            {
                                "task_id": task["name"],
                                "expected": task["expected"],
                                "generated_text": response,
                                "exact_answer": response == task["expected"],
                            }
                        )
                    if args.quality:
                        row["cache_finite"] = all(
                            torch.isfinite(s.keys[:, :, : s.used]).all().item()
                            and torch.isfinite(
                                s.values[:, :, :, : s.used]
                                if s.transposed_v
                                else s.values[:, :, : s.used]
                            )
                            .all()
                            .item()
                            for s in ACTIVE.layers
                        )
                    report["cases"].append(row)
                    args.output.write_text(json.dumps(report, indent=2))
                    print(
                        {
                            k: v
                            for k, v in row.items()
                            if k not in ("token_ids", "scores")
                        },
                        flush=True,
                    )
                    ACTIVE = None
                    del result, generated, token
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

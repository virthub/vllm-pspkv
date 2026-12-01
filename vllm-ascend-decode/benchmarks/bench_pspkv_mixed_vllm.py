# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native FP16 vs mixed FP16/INT8, sharing one model and conservative pool."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_decode_vllm import load_module
from bench_pspkv_models import stream_request


def setup(model, root, library):
    root = Path(root)
    base = load_module("vllm_ascend.ops.pspkv_decode", root / "vllm_ascend/ops/pspkv_decode.py")
    load_module("vllm_ascend.attention.pspkv_decode", root / "vllm_ascend/attention/pspkv_decode.py")
    load_module("vllm_ascend.ops.pspkv_mixed", root / "vllm_ascend/ops/pspkv_mixed.py")
    load_module("vllm_ascend.attention.pspkv_mixed", root / "vllm_ascend/attention/pspkv_mixed.py")
    base.load_decode_extension(library)
    return str(next(model.parameters()).device)


def configure(model, mode, max_tokens):
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
    from vllm_ascend.attention.pspkv_mixed import configure_mixed_attention
    from vllm_ascend.ops.pspkv_mixed import MixedPolicy, PrecisionPolicy

    policy = (
        MixedPolicy(PrecisionPolicy.FP16)
        if mode == "mixed_fp16"
        else MixedPolicy(PrecisionPolicy.INT8)
        if mode == "fullpage_int8"
        else MixedPolicy(PrecisionPolicy.ADAPTIVE, float(mode.split("_", 1)[1]))
    )
    layers = 0
    for layer in model.modules():
        if type(getattr(layer, "impl", None)) is AscendAttentionBackendImpl:
            configure_mixed_attention(layer, policy=policy, max_tokens=max_tokens, splits=8)
            layers += 1
    if not layers:
        raise RuntimeError("No native FP16 layers to configure")
    return layers


def snapshot(model, restore):
    from vllm_ascend.attention.pspkv_mixed import PspkvMixedAttentionImpl, disable_mixed_attention
    from vllm_ascend.ops.pspkv_mixed import snapshot_statistics

    layers = []
    for layer in model.modules():
        impl = getattr(layer, "impl", None)
        if type(impl) is PspkvMixedAttentionImpl:
            state = impl._pspkv_mixed
            count = impl._pspkv_last_write_tokens
            if state.write_status[:count].cpu().any() or state.workspace.status.cpu().any():
                raise RuntimeError("Mixed cache status contains an error")
            lengths = impl._pspkv_last_lengths
            tables = impl._pspkv_last_tables.cpu()
            pages = {}
            for seq, length in enumerate(lengths):
                identifiers = tables[seq, : (length + 127) // 128].tolist()
                if len(set(identifiers)) != len(identifiers):
                    raise RuntimeError("Cannot audit a cleared/invalid page table")
                for i, page in enumerate(identifiers):
                    pages[page] = max(pages.get(page, 0), min(128, length - i * 128))
            stats = snapshot_statistics(state.cache, pages)
            layers.append(
                dict(
                    layer=layer.layer_name,
                    **stats,
                    writes=impl._pspkv_mixed_writes,
                    decodes=impl._pspkv_mixed_decodes,
                    prefills=impl._pspkv_mixed_prefills,
                )
            )
            if restore:
                disable_mixed_attention(layer)
    if not layers:
        raise RuntimeError("Mixed backend was not used")
    fields = (
        "fp16_page_heads",
        "int8_page_heads",
        "valid_kv_payload_bytes",
        "active_page_span_bytes",
        "arena_reserved_bytes",
        "metadata_reserved_bytes",
    )
    return dict(layers=layers, totals={name: sum(layer[name] for layer in layers) for name in fields})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/models/Qwen3-1.7B")
    parser.add_argument("--library", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[1e-6, 1e-5, 1e-4])
    parser.add_argument("--prompt-kind", choices=("repeat", "arithmetic"), default="repeat")
    args = parser.parse_args()
    if min(args.input, args.rounds) < 1 or args.output_tokens < 2:
        parser.error("Positive input/rounds and at least two output tokens required")
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    torch.set_num_threads(4)
    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=True,
        max_model_len=args.input + args.output_tokens + 8,
        max_num_seqs=1,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        kv_cache_memory_bytes=512 * 1024 * 1024,
        tensor_parallel_size=1,
        disable_log_stats=True,
    )
    tokenizer = llm.get_tokenizer()
    base = tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    ids = (base * (args.input // len(base) + 1))[: args.input]
    if args.prompt_kind == "arithmetic":
        suffix = tokenizer.encode("\nQuestion: What is 17 + 25?\nAnswer:", add_special_tokens=False)
        if len(suffix) > args.input:
            parser.error("Arithmetic prompt needs more input tokens")
        ids = ids[: args.input - len(suffix)] + suffix
    prompts = [{"prompt_token_ids": ids}]
    params = SamplingParams(
        temperature=0,
        max_tokens=args.output_tokens,
        ignore_eos=True,
        seed=0,
        output_kind=RequestOutputKind.CUMULATIVE,
        detokenize=False,
    )
    stream_request(llm, prompts, params, "native_warmup", -1, 0)
    root = str(Path(__file__).resolve().parents[1])
    llm.apply_model(lambda model: setup(model, root, args.library))
    modes = ("native_fp16", "mixed_fp16", "fullpage_int8") + tuple(f"adaptive_{value:g}" for value in args.thresholds)
    records = []
    serial = 0

    def run(mode, round_id):
        nonlocal serial
        serial += 1
        layers = None
        if mode != "native_fp16":
            layers = llm.apply_model(lambda model: configure(model, mode, max(args.input, 128)))
        row = stream_request(llm, prompts, params, mode, round_id, serial)
        if any(len(tokens) != args.output_tokens for tokens in row["tokens"]):
            raise RuntimeError("Wrong generated workload")
        if mode != "native_fp16":
            audits = llm.apply_model(lambda model: snapshot(model, restore=True))
            for audit, count in zip(audits, layers):
                if len(audit["layers"]) != count or any(
                    layer["decodes"] != args.output_tokens - 1
                    or layer["prefills"] != 1
                    or layer["writes"] != args.output_tokens
                    for layer in audit["layers"]
                ):
                    raise RuntimeError("Incomplete mixed backend coverage")
            row["cache_audit"] = audits
            print("PRECISION_COUNTS", mode, [audit["totals"] for audit in audits], flush=True)
        row["text"] = tokenizer.decode(row["tokens"][0])
        if round_id >= 0:
            records.append(row)

    for mode in modes:
        run(mode, -1)
    for round_id in range(args.rounds):
        order = modes[round_id % len(modes) :] + modes[: round_id % len(modes)]
        for mode in order:
            run(mode, round_id)
    metrics = ("prefill_seconds", "decode_seconds", "total_seconds")
    summary = {
        mode: {name: statistics.mean(row[name] for row in records if row["mode"] == mode) for name in metrics}
        for mode in modes
    }
    native_tokens = next(row["tokens"] for row in records if row["mode"] == "native_fp16")
    equality = {mode: [row["tokens"] == native_tokens for row in records if row["mode"] == mode] for mode in modes}
    result = dict(
        model=args.model,
        input_tokens=args.input,
        output_tokens=args.output_tokens,
        records=records,
        summary_mean=summary,
        equality_to_native=equality,
        controls=dict(
            dtype="float16",
            batch=1,
            page=128,
            splits=8,
            eager=True,
            scheduler="stock_FP16_capacity_conservative",
            scale="per_page_head_channel_dynamic",
            tails="FP16_until_page_complete",
            kv_cache_memory_bytes=512 * 1024 * 1024,
            prompt_kind=args.prompt_kind,
        ),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("MIXED_SUMMARY", json.dumps(summary), flush=True)
    print("TOKEN_EQUALITY", equality, flush=True)


if __name__ == "__main__":
    main()

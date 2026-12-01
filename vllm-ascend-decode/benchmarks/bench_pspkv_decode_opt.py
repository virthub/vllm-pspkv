# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ablation of decode host dispatch and fused quantized paged writes."""

import argparse
import json
import runpy
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_decode_vllm import load_module
from bench_pspkv_models import stream_request


def setup(model, root, attention_library, writer_library):
    from vllm_ascend.attention.attention_v1 import AscendC8AttentionBackendImpl

    root = Path(root)
    api = load_module("vllm_ascend.ops.pspkv_decode", root / "vllm_ascend/ops/pspkv_decode.py")
    load_module("vllm_ascend.attention.pspkv_decode", root / "vllm_ascend/attention/pspkv_decode.py")
    load_module("vllm_ascend.attention.pspkv_decode_opt", root / "vllm_ascend/attention/pspkv_decode_opt.py")
    api.load_decode_extension(attention_library)
    api.load_decode_extension(writer_library)
    count = 0
    for layer in model.modules():
        if type(getattr(layer, "impl", None)) is AscendC8AttentionBackendImpl:
            layer.impl._prepare_c8_scales(layer, next(model.parameters()).device)
            count += 1
    if not count:
        raise RuntimeError("No C8 layers found")
    return count


def set_variant(model, variant):
    from vllm_ascend.attention.attention_v1 import AscendC8AttentionBackendImpl
    from vllm_ascend.attention.pspkv_decode import configure_pspkv_decode
    from vllm_ascend.attention.pspkv_decode_opt import configure_optimized_decode

    for layer in model.modules():
        if type(getattr(layer, "impl", None)) is AscendC8AttentionBackendImpl:
            if variant == "original":
                configure_pspkv_decode(layer, max_batch=1, page_size=128, splits=8, cache_layout="nd")
            elif variant in ("dispatch", "fused_write"):
                configure_optimized_decode(layer, max_batch=1, splits=8, fused_write=variant == "fused_write")


def counters(model, restore=False):
    from vllm_ascend.attention.pspkv_decode import PspkvC8AttentionBackendImpl, disable_pspkv_decode
    from vllm_ascend.attention.pspkv_decode_opt import PspkvC8OptimizedImpl, disable_optimized_decode

    attention, writes = 0, 0
    for layer in model.modules():
        impl = getattr(layer, "impl", None)
        if isinstance(impl, PspkvC8AttentionBackendImpl):
            attention += impl._pspkv_decode_calls
            writes += getattr(impl, "_pspkv_write_calls", 0)
            if impl._pspkv_decode_calls and impl._pspkv_decode_state.workspace.status.cpu().any():
                raise RuntimeError("Invalid decode metadata")
            if getattr(impl, "_pspkv_write_calls", 0) and impl._pspkv_write_state.status.cpu().any():
                raise RuntimeError("Invalid quantized write slot")
            if restore:
                if type(impl) is PspkvC8OptimizedImpl:
                    disable_optimized_decode(layer)
                else:
                    disable_pspkv_decode(layer)
    return dict(attention_calls=attention, writer_calls=writes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--writer-library", required=True)
    parser.add_argument("--activation-fixture", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()
    runpy.run_path(args.activation_fixture)["install"]()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    torch.set_num_threads(4)
    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=True,
        max_model_len=584,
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
    prompts = [{"prompt_token_ids": (base * (512 // len(base) + 1))[:512]}]
    params = SamplingParams(
        temperature=0,
        max_tokens=64,
        ignore_eos=True,
        seed=0,
        output_kind=RequestOutputKind.CUMULATIVE,
        detokenize=False,
    )
    root = str(Path(__file__).resolve().parents[1])
    layers = llm.apply_model(lambda model: setup(model, root, args.library, args.writer_library))
    serial = 0
    records = []
    variants = ("fia", "original", "dispatch", "fused_write")

    def run(variant, round_id):
        nonlocal serial
        serial += 1
        llm.apply_model(lambda model: set_variant(model, variant))
        record = stream_request(llm, prompts, params, variant, round_id, serial)
        counts = llm.apply_model(lambda model: counters(model, restore=True))
        if variant != "fia" and any(c["attention_calls"] != layers[i] * 63 for i, c in enumerate(counts)):
            raise RuntimeError("Incorrect custom attention coverage")
        if variant == "fused_write" and any(c["writer_calls"] != layers[i] * 63 for i, c in enumerate(counts)):
            raise RuntimeError("Incorrect fused writer coverage")
        record["counts"] = counts
        if round_id >= 0:
            records.append(record)

    for variant in variants:
        for _ in range(2):
            run(variant, -1)
    for round_id in range(args.rounds):
        # Rotate the first position each round to balance all four modes.
        order = variants[round_id % len(variants) :] + variants[: round_id % len(variants)]
        for variant in order:
            run(variant, round_id)
    metrics = ("prefill_seconds", "decode_seconds", "total_seconds")
    summary = {
        variant: {metric: statistics.mean(r[metric] for r in records if r["mode"] == variant) for metric in metrics}
        for variant in variants
    }
    reference = next(r["tokens"] for r in records if r["mode"] == "fia")
    result = dict(
        model=args.model,
        summary_mean=summary,
        records=records,
        all_tokens_equal_to_fia=all(r["tokens"] == reference for r in records),
        controls=dict(
            dtype="float16",
            input_tokens=512,
            output_tokens=64,
            batch=1,
            block_size=128,
            splits=8,
            eager=True,
            warmups_per_variant=2,
            kv_cache_memory_bytes=512 * 1024 * 1024,
            calibration="unchanged_scale_0.0625",
        ),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("OPTIMIZATION_SUMMARY", json.dumps(result["summary_mean"]), flush=True)
    print("ALL_TOKENS_EQUAL", result["all_tokens_equal_to_fia"], flush=True)


if __name__ == "__main__":
    main()

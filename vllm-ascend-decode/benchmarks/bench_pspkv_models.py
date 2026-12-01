# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-workload serving comparison with first-token phase boundaries.

Uses the normal engine streaming API for every mode. One prefill step emits
the first token; 64 total generated tokens therefore contain 63 decode steps.
Every observed phase boundary is a CPU-visible engine output, without an
extra synchronization on each model layer or token.
"""

import argparse
import hashlib
import json
import runpy
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_decode_vllm import configure_model, decode_counts, restore_model


def stream_request(llm, prompts, params, mode, round_id, request_serial):
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise RuntimeError("Previous request must finish before timing")
    torch.npu.synchronize()
    start = time.perf_counter()
    for batch_id, prompt in enumerate(prompts):
        engine.add_request(f"pspkv-{request_serial}-{batch_id}", prompt, params)
    first_token = None
    final_outputs = []
    steps = 0
    while engine.has_unfinished_requests():
        outputs = engine.step()
        observed = time.perf_counter()
        steps += 1
        for output in outputs:
            if first_token is None and any(item.token_ids for item in output.outputs):
                first_token = observed
            if output.finished:
                final_outputs.append(output)
    torch.npu.synchronize()
    finished = time.perf_counter()
    if first_token is None or len(final_outputs) != len(prompts):
        raise RuntimeError("Missing generated output or first-token timestamp")
    final_outputs.sort(key=lambda output: output.request_id)
    record = dict(
        mode=mode,
        round=round_id,
        ttft_seconds=first_token - start,
        prefill_seconds=first_token - start,
        decode_seconds=finished - first_token,
        total_seconds=finished - start,
        engine_steps=steps,
        tokens=[list(output.outputs[0].token_ids) for output in final_outputs],
    )
    print("REQUEST", json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=("fp16", "int8"), required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--activation-fixture", type=Path)
    parser.add_argument("--custom-implementation", choices=("original", "optimized"), default="original")
    parser.add_argument("--writer-library")
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.input, args.output_tokens, args.batch, args.rounds, args.warmups) < 1:
        parser.error("Positive dimensions/rounds/warmups required")
    if args.precision == "fp16" and args.activation_fixture:
        parser.error("FP16 baseline must not load the INT8 activation fixture")
    optimized = args.precision == "int8" and args.custom_implementation == "optimized"
    if optimized and (not args.writer_library or args.batch != 1):
        parser.error("Optimized matrix requires --writer-library and batch=1")
    if args.activation_fixture:
        runpy.run_path(str(args.activation_fixture))["install"]()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    torch.set_num_threads(4)
    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=True,
        max_model_len=args.input + args.output_tokens + 8,
        max_num_seqs=args.batch,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        kv_cache_memory_bytes=512 * 1024 * 1024,
        tensor_parallel_size=1,
        disable_log_stats=True,
    )
    tokenizer = llm.get_tokenizer()
    base = tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    ids = (base * ((args.input + len(base) - 1) // len(base)))[: args.input]
    prompts = [{"prompt_token_ids": ids} for _ in range(args.batch)]
    params = SamplingParams(
        temperature=0,
        max_tokens=args.output_tokens,
        ignore_eos=True,
        seed=0,
        output_kind=RequestOutputKind.CUMULATIVE,
        detokenize=False,
    )
    root = str(Path(__file__).resolve().parents[1])
    serial = 0
    records = []
    calls = []
    writer_calls = []
    custom_mode = "optimized_c8_decode" if optimized else "custom_c8_decode"
    layers = None
    if optimized:
        from bench_pspkv_decode_opt import counters, set_variant, setup

        layers = llm.apply_model(lambda model: setup(model, root, args.library, args.writer_library))

    def run(mode, round_id):
        nonlocal serial
        serial += 1
        record = stream_request(llm, prompts, params, mode, round_id, serial)
        if any(len(tokens) != args.output_tokens for tokens in record["tokens"]):
            raise RuntimeError("A request generated the wrong number of tokens")
        if round_id >= 0:
            records.append(record)
        return record

    def enable():
        if optimized:
            llm.apply_model(lambda model: set_variant(model, "fused_write"))
            count = layers
        else:
            count = llm.apply_model(lambda model: configure_model(model, root, args.library, args.batch))
        print("CUSTOM_LAYERS", count, flush=True)

    def restore():
        if optimized:
            return llm.apply_model(lambda model: counters(model, restore=True))
        llm.apply_model(restore_model)
        return None

    for warmup in range(args.warmups):
        run("stock_warmup", -1 - warmup)
    if args.precision == "int8":
        enable()
        for warmup in range(args.warmups):
            run("custom_warmup", -1 - warmup)
        restore()
    for round_id in range(args.rounds):
        if args.precision == "fp16":
            run("stock_fp16", round_id)
            continue
        order = ("stock_c8_fia", custom_mode)
        if round_id % 2:
            order = tuple(reversed(order))
        for mode in order:
            if mode == custom_mode:
                enable()
                before = llm.apply_model(decode_counts)
                run(mode, round_id)
                after = llm.apply_model(decode_counts)
                delta = [count - prior for count, prior in zip(after, before)]
                if args.output_tokens > 1 and not all(count > 0 for count in delta):
                    raise RuntimeError("Timed custom decode was bypassed")
                calls.append(dict(round=round_id, counts=delta))
                statistics_after = restore()
                if optimized:
                    expected = [count * (args.output_tokens - 1) for count in layers]
                    actual = [item["writer_calls"] for item in statistics_after]
                    if actual != expected or delta != expected:
                        raise RuntimeError("Optimized attention/writer did not cover every decode layer/step")
                    writer_calls.append(dict(round=round_id, counts=actual))
            else:
                run(mode, round_id)
    modes = sorted({record["mode"] for record in records})
    metrics = ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
    summary = {
        mode: {metric: statistics.mean(r[metric] for r in records if r["mode"] == mode) for metric in metrics}
        for mode in modes
    }
    result = dict(
        complete=True,
        model=args.model,
        precision=args.precision,
        input_tokens=args.input,
        output_tokens=args.output_tokens,
        batch=args.batch,
        prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        prompt_ids=ids,
        controls=dict(
            dtype="float16",
            block_size=128,
            eager=True,
            tensor_parallel=1,
            prefix_cache=False,
            chunked_prefill=False,
            detokenize=False,
            kv_cache_memory_bytes=512 * 1024 * 1024,
            cpu_threads=4,
            phase_boundary="CPU-visible first streaming token",
            warmups=args.warmups,
        ),
        calibration="uncalibrated_static_scale_0.0625" if args.activation_fixture else "checkpoint_or_not_applicable",
        records=records,
        summary_mean=summary,
        custom_decode_calls=calls,
        custom_writer_calls=writer_calls,
        custom_implementation="optimized_fused_write" if optimized else "original",
    )
    if args.precision == "int8":
        result["stock_vs_custom_equal"] = [
            next(r["tokens"] for r in records if r["round"] == i and r["mode"] == "stock_c8_fia")
            == next(r["tokens"] for r in records if r["round"] == i and r["mode"] == custom_mode)
            for i in range(args.rounds)
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

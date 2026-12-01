# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated eager vLLM C8 integration test, stock FIA vs custom decode.

The optional activation fixture is the existing uncalibrated C8 research
patch. It is NOT installed by the new backend. Use a calibrated C8 checkpoint
and omit that fixture for a production quantization configuration.
"""

import argparse
import importlib.util
import json
import runpy
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def configure_model(model, root, library, batch):
    from vllm_ascend.attention.attention_v1 import AscendC8AttentionBackendImpl

    api = load_module("vllm_ascend.ops.pspkv_decode", Path(root) / "vllm_ascend/ops/pspkv_decode.py")
    backend = load_module("vllm_ascend.attention.pspkv_decode", Path(root) / "vllm_ascend/attention/pspkv_decode.py")
    api.load_decode_extension(library)
    count = 0
    for layer in model.modules():
        if type(getattr(layer, "impl", None)) is AscendC8AttentionBackendImpl:
            layer.impl._prepare_c8_scales(layer, next(model.parameters()).device)
            backend.configure_pspkv_decode(layer, max_batch=batch, page_size=128, splits=8, cache_layout="nd")
            count += 1
    if count == 0:
        raise RuntimeError("No C8 attention layers found")
    return count


def decode_counts(model):
    return sum(getattr(getattr(layer, "impl", None), "_pspkv_decode_calls", 0) for layer in model.modules())


def restore_model(model):
    from vllm_ascend.attention.pspkv_decode import PspkvC8AttentionBackendImpl, disable_pspkv_decode

    for layer in model.modules():
        if type(getattr(layer, "impl", None)) is PspkvC8AttentionBackendImpl:
            disable_pspkv_decode(layer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--activation-fixture", type=Path)
    parser.add_argument("--precision", choices=("fp16", "int8"), default="int8")
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.activation_fixture and args.precision == "fp16":
        parser.error("FP16 baseline must run without the INT8 activation fixture")
    if args.activation_fixture:
        runpy.run_path(str(args.activation_fixture))["install"]()
    from vllm import LLM, SamplingParams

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
        gpu_memory_utilization=0.5,
        tensor_parallel_size=1,
        disable_log_stats=True,
    )
    token = llm.get_tokenizer().encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    prompt = (token * ((args.input + len(token) - 1) // len(token)))[: args.input]
    prompts = [{"prompt_token_ids": prompt} for _ in range(args.batch)]
    params = SamplingParams(temperature=0, max_tokens=args.output_tokens, ignore_eos=True, seed=0)
    root = str(Path(__file__).resolve().parents[1])

    def run(mode, round_id):
        start = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        torch.npu.synchronize()
        elapsed = time.perf_counter() - start
        record = dict(
            mode=mode, round=round_id, total_seconds=elapsed, tokens=[list(out.outputs[0].token_ids) for out in outputs]
        )
        metrics = outputs[0].metrics
        if metrics is not None and metrics.first_token_time is not None and metrics.first_scheduled_time is not None:
            record["ttft_seconds"] = metrics.first_token_time - metrics.first_scheduled_time
            record["decode_seconds"] = metrics.finished_time - metrics.first_token_time
        print("REQUEST", json.dumps(record), flush=True)
        return record

    run("stock_warmup", -1)
    records = []
    calls = []
    for round_id in range(args.rounds):
        if args.precision == "fp16":
            records.append(run("stock_fp16", round_id))
            continue
        records.append(run("stock_c8_fia", round_id))
        installed = llm.apply_model(lambda model: configure_model(model, root, args.library, args.batch))
        print("Configured C8 layers:", installed, flush=True)
        run("custom_warmup", -1)
        before = llm.apply_model(decode_counts)
        records.append(run("custom_c8_decode", round_id))
        counts = llm.apply_model(decode_counts)
        timed_calls = [after - prior for after, prior in zip(counts, before)]
        assert all(count > 0 for count in timed_calls), "Timed custom attention must actually execute"
        calls.append(timed_calls)
        llm.apply_model(restore_model)
    result = dict(
        records=records,
        custom_decode_calls=calls,
        stock_vs_custom_tokens_equal=(
            [records[i]["tokens"] == records[i + 1]["tokens"] for i in range(0, len(records), 2)]
            if args.precision == "int8"
            else None
        ),
        activation_fixture=str(args.activation_fixture),
        calibration=(
            "not_applicable"
            if args.precision == "fp16"
            else "uncalibrated_static_scale_0.0625"
            if args.activation_fixture
            else "checkpoint_provided"
        ),
        model=args.model,
        input_tokens=args.input,
        output_tokens=args.output_tokens,
        batch=args.batch,
        eager=True,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

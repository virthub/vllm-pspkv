# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Separate prefill and full traces without changing timed benchmark code."""

import argparse
import json
import runpy
from pathlib import Path

import torch
import torch_npu
from bench_pspkv_decode_vllm import configure_model
from bench_pspkv_models import stream_request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=("fp16", "int8"), required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--activation-fixture", type=Path)
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--writer-library")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.activation_fixture:
        runpy.run_path(str(args.activation_fixture))["install"]()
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
    ids = llm.get_tokenizer().encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    prompts = [{"prompt_token_ids": (ids * (512 // len(ids) + 1))[:512]}]
    params = SamplingParams(
        temperature=0, max_tokens=9, ignore_eos=True, seed=0, output_kind=RequestOutputKind.CUMULATIVE, detokenize=False
    )
    stream_request(llm, prompts, params, "warmup", -1, 0)
    if args.precision == "int8":
        root = str(Path(__file__).resolve().parents[1])
        if args.optimized:
            from bench_pspkv_decode_opt import set_variant, setup

            if not args.writer_library:
                parser.error("--optimized requires --writer-library")
            print(
                "CUSTOM_LAYERS",
                llm.apply_model(lambda model: setup(model, root, args.library, args.writer_library)),
                flush=True,
            )
            llm.apply_model(lambda model: set_variant(model, "fused_write"))
        else:
            print(
                "CUSTOM_LAYERS",
                llm.apply_model(lambda model: configure_model(model, root, args.library, 1)),
                flush=True,
            )
        stream_request(llm, prompts, params, "custom_warmup", -1, 1)
    cases = []
    for serial, outputs in enumerate((1, 9), start=2):
        tag = "prefill" if outputs == 1 else "full"
        params.max_tokens = outputs
        trace = args.output.parent / f"{args.precision}-{tag}"
        trace.mkdir(parents=True, exist_ok=True)
        config = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            experimental_config=config,
            record_shapes=False,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace)),
        ):
            row = stream_request(llm, prompts, params, args.precision, serial, serial)
        cases.append(row | dict(tag=tag, trace=str(trace)))
    args.output.write_text(json.dumps(dict(cases=cases, decode_steps=8), indent=2) + "\n")


if __name__ == "__main__":
    main()

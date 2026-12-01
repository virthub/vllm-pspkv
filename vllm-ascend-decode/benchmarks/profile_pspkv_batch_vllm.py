# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Profile one decode request per batch size with NPU Level1 traces.

The model is loaded once per precision invocation.  Every batch case gets a
prefill-only trace and a prefill+8-decode-step trace so the analyzer can
subtract the former from the latter.  This is a research profiling script, not
a serving benchmark: import the activation fixture only for the INT8 path.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from bench_pspkv_decode_vllm import configure_model
from bench_pspkv_models import stream_request


def parse_batches(value: str) -> list[int]:
    batches = [int(item) for item in value.split(",") if item.strip()]
    if not batches or min(batches) < 1 or batches != sorted(set(batches)):
        raise argparse.ArgumentTypeError("--batches must be sorted, unique positive integers")
    return batches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", choices=("fp16", "int8"), required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--activation-fixture", type=Path)
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=9)
    parser.add_argument("--batches", type=parse_batches, default=parse_batches("1,2,4,8,16,32"))
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--kv-cache-memory-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output_tokens < 2:
        parser.error("--output-tokens must include at least one decode step")
    if args.precision == "fp16" and args.activation_fixture:
        parser.error("FP16 must not load the INT8 activation fixture")
    if args.activation_fixture:
        import runpy

        runpy.run_path(str(args.activation_fixture))["install"]()

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    torch.set_num_threads(4)
    max_batch = max(args.batches)
    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=True,
        max_model_len=args.input + args.output_tokens + 8,
        max_num_seqs=max_batch,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        tensor_parallel_size=1,
        disable_log_stats=True,
    )
    tokenizer = llm.get_tokenizer()
    base = tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    ids = (base * ((args.input + len(base) - 1) // len(base)))[: args.input]
    params = SamplingParams(
        temperature=0,
        max_tokens=args.output_tokens,
        ignore_eos=True,
        seed=0,
        output_kind=RequestOutputKind.CUMULATIVE,
        detokenize=False,
    )
    root = str(Path(__file__).resolve().parents[1])
    if args.precision == "int8":
        layers = llm.apply_model(lambda model: configure_model(model, root, args.library, max_batch))
        print("CUSTOM_LAYERS", layers, flush=True)
    else:
        layers = 0

    serial = 0
    cases = []
    for batch in args.batches:
        prompts = [{"prompt_token_ids": ids} for _ in range(batch)]
        # Warm both shapes for this batch; profile only after the warmup.
        for warmup in range(args.warmups):
            params.max_tokens = args.output_tokens
            stream_request(llm, prompts, params, f"warmup-b{batch}", -1, serial)
            serial += 1
        for outputs, tag in ((1, "prefill"), (args.output_tokens, "full")):
            params.max_tokens = outputs
            trace = args.output.parent / args.precision / f"batch-{batch}" / tag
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
                record = stream_request(llm, prompts, params, f"{args.precision}-b{batch}-{tag}", serial, serial)
            serial += 1
            cases.append(
                record
                | {
                    "precision": args.precision,
                    "batch": batch,
                    "tag": tag,
                    "output_tokens": outputs,
                    "trace": str(trace),
                    "layers": layers,
                }
            )
            print("CASE", json.dumps(cases[-1]), flush=True)
    result = dict(
        complete=True,
        model=args.model,
        precision=args.precision,
        input_tokens=args.input,
        output_tokens=args.output_tokens,
        batches=args.batches,
        decode_steps=args.output_tokens - 1,
        layers=layers,
        controls=dict(
            dtype="float16",
            eager=True,
            tensor_parallel=1,
            block_size=128,
            prefix_cache=False,
            chunked_prefill=False,
            kv_cache_memory_bytes=args.kv_cache_memory_bytes,
            max_num_seqs=max_batch,
            profiler_level="Level1",
            trace_layout="<precision>/batch-<b>/{prefill,full}",
        ),
        cases=cases,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PROFILE_SUMMARY", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

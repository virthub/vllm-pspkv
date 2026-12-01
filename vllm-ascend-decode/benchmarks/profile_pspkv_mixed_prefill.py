# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Profile a warmed fresh prefill and optionally save untimed real-layer Q/K/V.

This diagnostic run is separate from the uninstrumented request benchmark.
Its one-output request never relies on the decode-only cache audit.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu
from bench_pspkv_mixed_cube_vllm import install
from bench_pspkv_models import stream_request


def instrument_mixed(fixture_dir):
    from vllm_ascend.attention import pspkv_mixed as backend

    original_forward = backend.PspkvMixedAttentionImpl.forward
    original_attention = backend.PspkvMixedAttentionImpl.forward_fresh_prefill
    original_write = backend.mixed_write
    capture = {"enabled": False, "files": [], "measure": False, "events": []}

    def measured(name, function, *args, **kwargs):
        if not capture["measure"]:
            return function(*args, **kwargs)
        begin = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        begin.record()
        result = function(*args, **kwargs)
        end.record()
        capture["events"].append((name, begin, end))
        return result

    def attention(self, *args, **kwargs):
        with torch.autograd.profiler.record_function("prefill.attention"):
            return measured("attention", original_attention, self, *args, **kwargs)

    def write(*args, **kwargs):
        with torch.autograd.profiler.record_function("mixed.kv_write"):
            return measured("writer", original_write, *args, **kwargs)

    original_direct_write = backend.mixed_write_prefill

    def direct_write(*args, **kwargs):
        with torch.autograd.profiler.record_function("mixed.direct_kv_write"):
            return measured("writer", original_direct_write, *args, **kwargs)

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
        result = original_forward(self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)
        if capture["enabled"] and attn_metadata is not None and query.shape[0] > 1:
            name = layer.layer_name
            for index in (0, 14, 27):
                path = fixture_dir / f"layer-{index}.pt"
                if f".layers.{index}." in name and str(path) not in capture["files"]:
                    fixture_dir.mkdir(parents=True, exist_ok=True)
                    count = attn_metadata.num_actual_tokens
                    torch.save(
                        {
                            "query": query[:count].detach().cpu(),
                            "key": key[:count].detach().cpu(),
                            "value": value[:count].detach().cpu(),
                            "sequence_ends": torch.tensor(attn_metadata.actual_seq_lengths_q),
                        },
                        path,
                    )
                    capture["files"].append(str(path))
        return result

    backend.PspkvMixedAttentionImpl.forward_fresh_prefill = attention
    backend.PspkvMixedAttentionImpl.forward = forward
    backend.mixed_write = write
    backend.mixed_write_prefill = direct_write
    return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/models/Qwen3-1.7B")
    parser.add_argument("--library", default="/assets/libpspkv-mixed-cube.so")
    parser.add_argument("--engine", choices=("native", "cube_fp16", "cube_int8_pair_pv"), default="cube_int8_pair_pv")
    parser.add_argument("--prefill-writer", choices=("legacy", "direct"), default="legacy")
    parser.add_argument("--prefill-engine", choices=("native", "prompt_bnsd"), default="native")
    parser.add_argument("--cube-optimization", default="deep")
    parser.add_argument("--input", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--kv-bytes", type=int, default=8 * 1024**3)
    parser.add_argument("--fixture-dir", type=Path)
    parser.add_argument("--events-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.graph = True
    args.kv_policy = "fp16" if args.engine in ("native", "cube_fp16") else "adaptive"
    args.kv_nmse, args.q_nmse, args.p_nmse = 5e-5, 1e-4, 1e-4
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    capture = None
    if args.engine != "native":
        install(args)
        capture = instrument_mixed(args.fixture_dir)
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=False,
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[args.batch]),
        max_model_len=args.input + args.output_tokens + 8,
        max_num_seqs=args.batch,
        max_num_batched_tokens=max(args.input * args.batch, args.input + args.output_tokens + 8, 4096),
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        kv_cache_memory_bytes=args.kv_bytes,
        tensor_parallel_size=1,
        disable_log_stats=True,
    )
    seed = llm.get_tokenizer().encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    ids = (seed * ((args.input + len(seed) - 1) // len(seed)))[: args.input]
    prompts = [{"prompt_token_ids": ids} for _ in range(args.batch)]
    params = SamplingParams(
        temperature=0, max_tokens=2, ignore_eos=True, output_kind=RequestOutputKind.CUMULATIVE, detokenize=False
    )
    stream_request(llm, prompts, params, "warmup", -1, 0)
    params.max_tokens = 1
    stream_request(llm, prompts, params, "warmup-prefill", -1, 1)
    if capture is not None:
        capture["measure"] = True
    event_record = stream_request(llm, prompts, params, "prefill-events", 0, 2)
    event_ms = {}
    if capture is not None:
        capture["measure"] = False
        for name, begin, end in capture["events"]:
            event_ms.setdefault(name, []).append(begin.elapsed_time(end))
    trace = args.output.parent / "prefill-profile"
    experimental = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    record = event_record
    if not args.events_only:
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            experimental_config=experimental,
            record_shapes=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace)),
        ):
            record = stream_request(llm, prompts, params, "profile-prefill", 0, 3)
    if capture is not None and args.fixture_dir is not None:
        capture["enabled"] = True
        stream_request(llm, prompts, params, "capture-untimed", 0, 4)
        capture["enabled"] = False
    result = dict(
        diagnostic_only=True,
        engine=args.engine,
        prefill_engine=args.prefill_engine,
        input_tokens=args.input,
        batch=args.batch,
        trace=str(trace),
        record=record,
        fixtures=capture["files"] if capture else [],
        event_record=event_record,
        component_event_ms=event_ms,
        component_event_totals_ms={name: sum(values) for name, values in event_ms.items()},
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("PREFILL_PROFILE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

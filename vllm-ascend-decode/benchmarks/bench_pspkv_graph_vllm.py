# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated full-model C8/vector/Cube graph comparison.

The legacy 0.20.2 runner adapter below only runs in this benchmark process.
It forwards existing runner-owned device lengths instead of capturing CPU
lists. Custom layers are configured after load_model and BEFORE graph capture.
The optional C8 fixture uses the old uncalibrated scale and is explicitly not
a model-quality certification. Use a calibrated C8 checkpoint for deployment.
"""

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import runpy
import statistics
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


def install_adapter(args):
    root = Path(__file__).resolve().parents[1]
    for suffix in ("ops.pspkv_decode", "attention.pspkv_decode", "attention.pspkv_decode_opt"):
        load_module("vllm_ascend." + suffix, root / "vllm_ascend" / (suffix.replace(".", "/") + ".py"))
    import vllm_ascend.attention.attention_v1 as av
    from vllm_ascend.attention.pspkv_decode_opt import configure_optimized_decode

    torch.ops.load_library(args.library)
    torch.ops.load_library(args.writer_library)
    # Legacy metadata omits device lengths even though the runner owns them.
    # Subclass locally; the installed plugin files are not modified.
    base_builder = av.AscendAttentionMetadataBuilder

    class DeviceLengthsBuilder(base_builder):
        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
            metadata.seq_lens_gpu = common_attn_metadata.seq_lens
            metadata.query_start_loc_gpu = common_attn_metadata.query_start_loc
            return metadata

    av.AscendAttentionBackend.get_builder_cls = staticmethod(lambda: DeviceLengthsBuilder)
    runner = importlib.import_module("vllm_ascend.worker.model_runner_v1").NPUModelRunner
    original_load = runner.load_model

    def load_and_configure(self, *positional, **kwargs):
        result = original_load(self, *positional, **kwargs)
        layers = 0
        for layer in self.model.modules():
            if type(getattr(layer, "impl", None)) is av.AscendC8AttentionBackendImpl:
                layer.impl._prepare_c8_scales(layer, next(self.model.parameters()).device)
                configure_optimized_decode(
                    layer,
                    max_batch=args.batch,
                    splits=args.splits,
                    engine=args.engine,
                    graph=args.graph,
                    fused_prefill=args.fused_prefill,
                )
                layers += 1
        if not layers:
            raise RuntimeError("No custom C8 layers configured before graph capture")
        print("CONFIGURED_BEFORE_CAPTURE", layers, flush=True)
        return result

    runner.load_model = load_and_configure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/models/Qwen3-1.7B")
    parser.add_argument("--engine", choices=("native", "vector", "cube"), required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--fused-prefill", action="store_true")
    parser.add_argument("--library", default="/assets/libpspkv-mmad.so")
    parser.add_argument("--writer-library", default="/assets/libpspkv-write.so")
    parser.add_argument("--activation-fixture", type=Path)
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--splits", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--kv-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-dir", type=Path, help="Optional torch_npu Level1 trace directory")
    args = parser.parse_args()
    if args.activation_fixture:
        runpy.run_path(str(args.activation_fixture))["install"]()
    if args.engine != "native":
        install_adapter(args)
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    torch.set_num_threads(4)
    compilation = dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[args.batch]) if args.graph else {}
    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=not args.graph,
        compilation_config=compilation,
        max_model_len=args.input + args.output_tokens + 8,
        max_num_seqs=args.batch,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        kv_cache_memory_bytes=args.kv_bytes,
        tensor_parallel_size=1,
        disable_log_stats=True,
    )
    tokenizer = llm.get_tokenizer()
    seed = tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    ids = (seed * ((args.input + len(seed) - 1) // len(seed)))[: args.input]
    prompts = [{"prompt_token_ids": ids} for _ in range(args.batch)]
    params = SamplingParams(
        temperature=0,
        max_tokens=args.output_tokens,
        ignore_eos=True,
        seed=0,
        output_kind=RequestOutputKind.CUMULATIVE,
        detokenize=False,
    )
    records = []
    for rnd in range(-1, args.rounds):
        engine = llm.llm_engine
        trace_dir = None
        if args.profile_dir is not None and rnd == 0:
            trace_dir = args.profile_dir / f"{args.engine}-graph-b{args.batch}-ctx{args.input}"
            trace_dir.mkdir(parents=True, exist_ok=True)
            experiment = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            )
            profile_ctx = torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                experimental_config=experiment,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace_dir)),
            )
        else:
            profile_ctx = contextlib.nullcontext()
        with profile_ctx:
            torch.npu.synchronize()
            start = time.perf_counter()
            for index, prompt in enumerate(prompts):
                engine.add_request(f"cube-graph-{rnd}-{index}", prompt, params)
            first = None
            all_first = None
            first_times = {}
            token_counts = {}
            tokens_at_all_first = None
            final = []
            while engine.has_unfinished_requests():
                outputs = engine.step()
                now = time.perf_counter()
                for output in outputs:
                    count = len(output.outputs[0].token_ids) if output.outputs else 0
                    token_counts[output.request_id] = count
                    if count and output.request_id not in first_times:
                        first_times[output.request_id] = now - start
                        if first is None:
                            first = now
                    if output.finished:
                        final.append(output)
                if all_first is None and len(first_times) == args.batch:
                    all_first = now
                    tokens_at_all_first = sum(token_counts.values())
            torch.npu.synchronize()
            end = time.perf_counter()
        if first is None or all_first is None or len(final) != args.batch:
            raise RuntimeError("Incomplete generation")
        final.sort(key=lambda o: int(o.request_id.rsplit("-", 1)[-1]))
        record = dict(
            round=rnd,
            ttft_seconds=first - start,
            # The batch prefill barrier can include early decode of requests
            # admitted before the last prompt. Only the suffix after this
            # barrier contains no further prefill work.
            prefill_seconds=all_first - start,
            decode_seconds=end - all_first,
            first_token_to_finish_seconds=end - first,
            per_request_ttft_seconds=list(first_times.values()),
            tokens_after_prefill=args.batch * args.output_tokens - tokens_at_all_first,
            total_seconds=end - start,
            tokens=[list(o.outputs[0].token_ids) for o in final],
        )
        if any(len(tokens) != args.output_tokens for tokens in record["tokens"]):
            raise RuntimeError("Wrong output token count")
        print("REQUEST", json.dumps(record), flush=True)
        if rnd >= 0:
            records.append(record)
        if trace_dir is not None:
            print(f"PROFILE_TRACE {trace_dir}", flush=True)

    def audit(model):
        result = []
        for layer in model.modules():
            impl = getattr(layer, "impl", None)
            if hasattr(impl, "_pspkv_write_state"):
                write = impl._pspkv_write_state
                result.append(
                    dict(
                        engine=write.engine,
                        graph=write.graph_enabled,
                        capture_bindings=len(write.capture_inputs),
                        host_decode_calls=impl._pspkv_decode_calls,
                    )
                )
        return result

    evidence = llm.apply_model(audit) if args.engine != "native" else []
    if (
        args.graph
        and args.engine != "native"
        and not any(layer["capture_bindings"] for worker in evidence for layer in worker)
    ):
        raise RuntimeError("No custom graph capture occurred")
    summary = {
        name: statistics.median(r[name] for r in records)
        for name in ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                engine=args.engine,
                graph=args.graph,
                fused_prefill=args.fused_prefill,
                model=args.model,
                input_tokens=args.input,
                output_tokens=args.output_tokens,
                batch=args.batch,
                splits=args.splits,
                prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                c8_fixture=bool(args.activation_fixture),
                summary_median=summary,
                records=records,
                capture_evidence=evidence,
                metric_note=(
                    "prefill_seconds is time until all requests emit their first token; "
                    "may include early decode in mixed scheduling. decode_seconds is the "
                    "prefill-free suffix. Neither is isolated device kernel time."
                ),
            ),
            indent=2,
        )
    )
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

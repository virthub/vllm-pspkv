# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native vs selected mixed KV, with identical model dtype/compile/Graph policy.

The pinned 0.20.2 runner adapter is process-local. It configures existing
native layers after KV binding and before capture; no installation is edited.
Production integration should use a registered backend initialization hook.
"""

import argparse
import hashlib
import importlib
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu
from bench_pspkv_decode_vllm import load_module
from pspkv_benchmark_validity import (
    REFERENCE_COMPUTE_NMSE,
    REFERENCE_KV_NMSE,
    SCHEMA_VERSION,
    ScheduleTrace,
    cache_capacity,
    comparison_validity,
    default_kv_bytes,
)

PROFILE_OUTPUT_TOKENS = 5


def profile_request(engine, trace, batch, ids, prefill_params, decode_params, path):
    """Capture real Graph/eager work after the unprofiled comparison rounds."""

    def profiler(phase):
        return torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            ),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path / phase)),
        )

    def start(phase, params):
        trace.reset()
        for index in range(batch):
            engine.add_request(f"profile-{phase}-{index}", {"prompt_token_ids": ids}, params)

    def drain(phase):
        final = {}
        with profiler(phase) as active:
            with torch.profiler.record_function(f"pspkv_{phase}"):
                while engine.has_unfinished_requests():
                    for row in engine.step():
                        if row.finished:
                            final[int(row.request_id.rsplit("-", 1)[1])] = list(row.outputs[0].token_ids)
                torch.npu.synchronize()
            active.step()
        if len(final) != batch:
            raise RuntimeError("Incomplete profile request")
        return [final[index] for index in range(batch)]

    def scheduled():
        return [(step["requests"], step["decode"]) for step in trace.steps if step["requests"]]

    start("prefill", prefill_params)
    first = drain("prefill")
    if scheduled() != [(batch, False)] or any(len(row) != 1 for row in first):
        raise RuntimeError("Profile requires one full-batch fresh prefill step")

    start("decode", decode_params)
    # Scheduled launches can lead the host delivery of generated token IDs.
    while engine.has_unfinished_requests() and len(scheduled()) < 2:
        engine.step()
    if scheduled() != [(batch, False), (batch, True)]:
        raise RuntimeError("Profile requires a full-batch decode warmup step")
    torch.npu.synchronize()
    final = drain("decode")
    if scheduled() != [(batch, False)] + [(batch, True)] * (PROFILE_OUTPUT_TOKENS - 1):
        raise RuntimeError("Profile requires a full-batch decode suffix")
    return final


def install(args):
    root = Path(__file__).resolve().parents[1]
    for suffix in (
        "ops.pspkv_decode",
        "attention.pspkv_decode",
        "attention.pspkv_decode_opt",
        "ops.pspkv_mixed",
        "attention.pspkv_mixed",
    ):
        load_module("vllm_ascend." + suffix, root / "vllm_ascend" / (suffix.replace(".", "/") + ".py"))
    torch.ops.load_library(args.library)
    import vllm_ascend.attention.attention_v1 as av
    from vllm_ascend.attention.pspkv_mixed import configure_mixed_attention
    from vllm_ascend.ops.pspkv_mixed import MixedPolicy, PrecisionPolicy

    builder = av.AscendAttentionMetadataBuilder

    class DeviceLengthsBuilder(builder):
        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
            metadata.seq_lens_gpu = common_attn_metadata.seq_lens
            return metadata

    av.AscendAttentionBackend.get_builder_cls = staticmethod(lambda: DeviceLengthsBuilder)
    runner = importlib.import_module("vllm_ascend.worker.model_runner_v1").NPUModelRunner
    original = runner.initialize_kv_cache_tensors

    def initialize_and_configure(self, config):
        caches = original(self, config)
        count = 0
        for name, cache in caches.items():
            layer = self.compilation_config.static_forward_context[name]
            if type(layer.impl) is not av.AscendAttentionBackendImpl:
                raise TypeError("This comparison requires an unmodified native FP16 backend")
            layer.impl.key_cache, layer.impl.value_cache = cache[0], cache[1]
            mode = {"fp16": PrecisionPolicy.FP16, "int8": PrecisionPolicy.INT8, "adaptive": PrecisionPolicy.ADAPTIVE}[
                args.kv_policy
            ]
            configure_mixed_attention(
                layer,
                policy=MixedPolicy(mode, args.kv_nmse),
                max_batch=args.batch,
                max_tokens=max(args.input * args.batch, args.batch),
                splits=args.splits,
                engine=args.engine,
                max_query_nmse=args.q_nmse,
                max_probability_nmse=args.p_nmse,
                graph=args.graph,
                cube_optimization=args.cube_optimization,
                max_context_tokens=args.input + args.output_tokens + 8,
                prefill_writer=getattr(args, "prefill_writer", "legacy"),
                prefill_engine=getattr(args, "prefill_engine", "native"),
                decode_writer=getattr(args, "decode_writer", "legacy"),
            )
            count += 1
        if not count:
            raise RuntimeError("No mixed layers configured before graph capture")
        print("MIXED_CONFIGURED_BEFORE_CAPTURE", count, flush=True)
        return caches

    runner.initialize_kv_cache_tensors = initialize_and_configure


def audit(model):
    from vllm_ascend.attention.pspkv_mixed import PspkvMixedAttentionImpl
    from vllm_ascend.ops.pspkv_mixed import PrecisionPolicy, cube_diagnostics, snapshot_statistics

    result = []
    for layer in model.modules():
        impl = getattr(layer, "impl", None)
        if type(impl) is not PspkvMixedAttentionImpl:
            continue
        state = impl._pspkv_mixed
        lengths = impl._pspkv_last_lengths_gpu.cpu().tolist()
        tables = impl._pspkv_last_tables.cpu()
        pages = {}
        for seq, length in enumerate(lengths):
            if length <= 0:
                continue
            for index, page in enumerate(tables[seq, : (length + 127) // 128].tolist()):
                pages[page] = max(pages.get(page, 0), min(128, length - 128 * index))
        if state.workspace.status[: len(lengths), :, 0].cpu().any():
            raise RuntimeError("Mixed decode returned a device bounds error")
        live = torch.tensor([length > 0 for length in lengths])
        if state.write_status[: len(lengths)].cpu()[live].any():
            raise RuntimeError("Mixed writer returned an error on a live request")
        if state.prefill_status is not None and state.prefill_status[: impl._pspkv_last_prefill_pages].cpu().any():
            raise RuntimeError("Direct prefill writer returned a device error")
        stats = snapshot_statistics(state.cache, pages)
        stats.update(
            prefill_engine=state.prefill_engine,
            prefill_native_calls=impl._pspkv_prefill_native_calls,
            prefill_pfa_calls=impl._pspkv_prefill_pfa_calls,
            prefill_key_centering=state.prefill_engine == "prompt_bnsd",
            packed_value=state.cache.packed_value,
            decode_writer=state.decode_writer,
            writer_status_bytes=sum(
                tensor.numel() * tensor.element_size()
                for tensor in (state.write_status, state.prefill_status)
                if tensor is not None
            ),
        )
        complete = [page for page, count in pages.items() if count == 128]
        if complete and state.policy.mode != PrecisionPolicy.FP16:
            errors = state.cache.errors[complete, :, :2].cpu()
            worst = errors.amax(dim=-1)
            stats["kv_nmse_range"] = dict(min=float(worst.min()), max=float(worst.max()), mean=float(worst.mean()))
            stats["page_heads_passing_thresholds"] = {
                f"{threshold:g}": int((worst <= threshold).sum()) for threshold in (1e-5, 3e-5, 5e-5, 1e-4)
            }
        if state.cube_workspace is not None:
            stats.update(cube_diagnostics(state.cube_workspace))
            if stats["status_nonzero"] or stats["budget_violation"]:
                raise RuntimeError("Mixed Cube diagnostics contain an error")
        result.append(
            dict(layer=layer.layer_name, capture_bindings=len(state.capture_inputs), graph=state.graph_enabled, **stats)
        )
    return result


def repetition(tokens):
    grams = [tuple(tokens[i : i + 4]) for i in range(max(0, len(tokens) - 3))]
    return 0.0 if not grams else 1 - len(set(grams)) / len(grams)


def host_decode_counts(model):
    return {
        layer.layer_name: layer.impl._pspkv_mixed_decodes
        for layer in model.modules()
        if hasattr(getattr(layer, "impl", None), "_pspkv_mixed_decodes")
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/models/Qwen3-1.7B")
    parser.add_argument("--library", default="/assets/libpspkv-mixed-cube.so")
    parser.add_argument(
        "--engine",
        choices=("native", "vector", "cube_fp16", "cube_int8", "cube_int8_pv", "cube_int8_pair", "cube_int8_pair_pv"),
        required=True,
    )
    parser.add_argument("--kv-policy", choices=("fp16", "int8", "adaptive"))
    parser.add_argument("--kv-nmse", type=float, default=REFERENCE_KV_NMSE)
    parser.add_argument("--q-nmse", type=float, default=REFERENCE_COMPUTE_NMSE)
    parser.add_argument("--p-nmse", type=float, default=REFERENCE_COMPUTE_NMSE)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--prefill-writer", choices=("legacy", "direct"), default="legacy")
    parser.add_argument("--prefill-engine", choices=("native", "prompt_bnsd"), default="native")
    parser.add_argument("--decode-writer", choices=("legacy", "fused"), default="legacy")
    parser.add_argument("--prompt-logprobs", action="store_true", help="Quality run; includes prompt scoring cost")
    parser.add_argument("--prompt-file", type=Path, help="Optional source text, repeated/truncated to the input length")
    parser.add_argument(
        "--cube-optimization",
        choices=(
            "none",
            "certificate",
            "controls",
            "pipeline",
            "cast",
            "all",
            "rows",
            "adaptive",
            "rows_adaptive",
            "query",
            "rows_query",
            "pmax",
            "rows_pmax",
            "codec",
            "stream",
            "resident",
            "stream_resident",
            "dual",
            "dual_resident",
            "deep",
            "dual_trace",
            "deep_trace",
            "vscale",
            "vscale_trace",
            "vscale_warm",
            "vscale_warm_trace",
            "group2",
            "group2_serial",
            "group2_events",
            "group2_pack",
            "group2_pipe",
            "group2_batch",
            "group2_batch_events",
            "group2_direct",
            "group2_direct_batch",
            "group2_direct_pipe",
            "group2_compact",
            "group2_direct_compact",
            "group2_exchange",
            "group2_direct_exchange",
            "group4",
            "group4_prefetch",
            "group4_rect",
            "group4_events",
            "group4_pbridge",
            "group4_restore",
            "group4_bridge_restore",
            "group4_resident",
            "group4_softmax",
            "group4_softmax_bridge",
            "group4_softmax_resident",
            "group4_guard",
            "group4_command",
            "group4_fused",
            "group4_banks",
            "group4_banks_events",
            "group4_ring",
            "group4_ring_events",
            "group4_value",
            "group4_banks_value",
            "group4_banks_events_value",
            "group4_ring_value",
            "group4_ring_events_value",
            "group4_banks_pipe",
            "group4_banks_pipe_value",
            "group4_ring_pipe_value",
            "group4_exchange",
            "group4_exchange_value",
            "group4_exchange_banks_value",
            "group4_exchange_banks_events_value",
            "group4_exchange_ring_value",
            "group4_exchange_banks_pipe_value",
            "group4_exchange_ring_pipe_value",
            "group4_cert_q",
            "group4_cert_p",
            "group4_cert_qp",
            "group4_binary_q",
            "group4_binary_p",
            "group4_binary_qp",
            "group4_binary_qp_plain",
            "group4_chunk_softmax",
            "group4_chunk",
            "group4_chunk_cert",
            "group4_chunk_binary",
            "group4_chunk_plain",
            "group4_fixed2",
            "group4_vscale_batch",
            "group4_fixed2_vscale_batch",
            "group4_fixed2_chunk",
            "group4_unity",
            "group4_fixed2_unity",
            "group4_vscale_batch_unity",
            "group4_fixed2_vscale_batch_unity",
            "group4_wait_trace",
            "group4_wait_fenced",
            "group4_p_proven",
            "group4_p_proven_trace",
            "group4_score2",
            "group4_score2_trace",
            "group4_score2_p_proven",
            "group4_score2_p_proven_trace",
            "group4_p_pipeline",
            "group4_p_pipeline_proven",
            "group4_p_pipeline_trace",
            "group4_p_pipeline_proven_trace",
            "group4_p_pipeline_bridge",
            "group4_p_pipeline_l1",
            "group4_p_pipeline_batch",
            "group4_p_pipeline_l1_batch",
            "group4_p_pipeline_l1_batch_trace",
            "group4_p_pipeline_l1_static",
            "group4_p_pipeline_l1_static_batch",
            "group4_q_publish",
            "group4_q_publish_row_bounds",
            "group4_q_publish_row_bounds_trace",
            "group4_q_publish_row_bounds_q_batch",
            "group4_q_publish_row_bounds_q_batch_trace",
            "group4_q_double_buffer",
            "group4_q_double_buffer_trace",
            "group4_kv_lookahead",
            "group4_kv_lookahead_trace",
            "group4_p_direct_publish",
            "group4_p_direct_publish_trace",
            "group4_q_publish_row_bounds_packed_v",
        ),
        default="none",
    )
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument(
        "--measure-outputs",
        type=int,
        nargs="+",
        help="Reuse one engine for several output lengths up to --output-tokens. Use {tokens} in --output.",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--splits", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--kv-bytes", type=int, help="Default: reference 4/8/32 GiB pool for this shape")
    parser.add_argument("--allow-queued", action="store_true", help="Diagnostic only; exclude from speedup claims")
    parser.add_argument("--prompt-kind", choices=("repeat", "arithmetic", "retrieval"), default="repeat")
    parser.add_argument("--decode-logprobs", action="store_true", help="Quality diagnostic: record generated-token NLL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", default="")
    parser.add_argument("--profile-dir", type=Path, help="Separate warmed prefill and steady decode traces")
    args = parser.parse_args()
    if min(args.input, args.output_tokens, args.batch, args.rounds) < 1:
        parser.error("Positive workload required")
    if args.kv_policy is None:
        args.kv_policy = "fp16" if args.engine in ("native", "cube_fp16") else "adaptive"
    if args.engine in ("native", "cube_fp16") and args.kv_policy != "fp16":
        parser.error("FP16 controls require --kv-policy fp16")
    if args.engine == "native" and (
        args.prefill_writer != "legacy" or args.prefill_engine != "native" or args.decode_writer != "legacy"
    ):
        parser.error("The stock native control requires native prefill and its original writers")
    if args.kv_bytes is None:
        args.kv_bytes = default_kv_bytes(args.batch, args.input)
    output_lengths = args.measure_outputs or [args.output_tokens]
    if len(set(output_lengths)) != len(output_lengths) or any(not 1 <= count <= args.output_tokens for count in output_lengths):
        parser.error("Output lengths must be distinct and within --output-tokens")
    if args.measure_outputs and ("{tokens}" not in args.output.name or args.profile_dir is not None):
        parser.error("An output sweep requires {tokens} in the filename and separate profiling runs")
    paths = [
        args.output.with_name(args.output.name.replace("{tokens}", str(count))) if args.measure_outputs else args.output
        for count in output_lengths
    ]
    if any(path.exists() for path in paths):
        parser.error("Results preserved: choose a new output path")
    if args.profile_dir is not None and (args.profile_dir.exists() or args.output_tokens < PROFILE_OUTPUT_TOKENS):
        parser.error("Choose a fresh profile path and at least five output tokens")
    if args.engine != "native":
        install(args)
    from vllm import LLM

    torch.set_num_threads(4)
    # This backend supports fresh prefill, not a continuing/mixed prefill
    # batch. Admit all prompts together, identically for the native control.
    token_budget = max(args.input * args.batch, args.input + args.output_tokens + 8, 4096)
    compilation = dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[args.batch]) if args.graph else {}
    llm = LLM(
        model=args.model,
        dtype="float16",
        enforce_eager=not args.graph,
        compilation_config=compilation,
        max_model_len=args.input + args.output_tokens + 8,
        max_num_seqs=args.batch,
        max_num_batched_tokens=token_budget,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        kv_cache_memory_bytes=args.kv_bytes,
        tensor_parallel_size=1,
        disable_log_stats=True,
    )
    engine = llm.llm_engine
    core = getattr(engine.engine_core, "engine_core", None)
    if core is None:
        raise RuntimeError("Scheduler evidence requires the pinned in-process benchmark engine")
    trace = ScheduleTrace(core.scheduler)
    tokenizer = llm.get_tokenizer()
    text = args.prompt_file.read_text() if args.prompt_file else "The quick brown fox jumps over the lazy dog. "
    seed = tokenizer.encode(text, add_special_tokens=False)
    if not seed:
        parser.error("Prompt source must contain tokens")
    ids = (seed * ((args.input + len(seed) - 1) // len(seed)))[: args.input]
    if args.prompt_kind != "repeat":
        text = (
            "\nQuestion: What is 17 + 25? Answer only the number.\nAnswer:"
            if args.prompt_kind == "arithmetic"
            else (
                "\nA note states that the access code is 7319.\n"
                "Question: What is the access code? Answer only the code.\nAnswer:"
            )
        )
        suffix = tokenizer.encode(text, add_special_tokens=False)
        if len(suffix) >= args.input:
            parser.error("Prompt too short for task suffix")
        ids = ids[: args.input - len(suffix)] + suffix
    for count, path in zip(output_lengths, paths, strict=True):
        measure_requests(args, llm, trace, ids, tokenizer, token_budget, count, path)
    return paths


def measure_requests(args, llm, trace, ids, tokenizer, token_budget, output_tokens, output_path):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    capacity = cache_capacity(engine.vllm_config.cache_config.num_gpu_blocks, args.batch, args.input, output_tokens)
    print("CACHE_CAPACITY", json.dumps(capacity), flush=True)
    if not capacity["sufficient"] and not args.allow_queued:
        raise RuntimeError("KV pool cannot admit the full target batch; increase --kv-bytes or use --allow-queued")
    before_counts = llm.apply_model(host_decode_counts) if args.engine != "native" else []
    params = SamplingParams(
        temperature=0,
        max_tokens=output_tokens,
        ignore_eos=True,
        seed=0,
        output_kind=RequestOutputKind.CUMULATIVE,
        detokenize=False,
        prompt_logprobs=1 if args.prompt_logprobs else None,
        logprobs=1 if args.decode_logprobs else None,
    )
    records = []
    for rnd in range(-1, args.rounds):
        trace.reset()
        torch.npu.synchronize()
        start = time.perf_counter()
        for index in range(args.batch):
            engine.add_request(f"mixed-cube-{output_tokens}-{rnd}-{index}", {"prompt_token_ids": ids}, params)
        first_times, final, counts, prompt_nll, decode_nll = {}, {}, {}, {}, {}
        all_first, tokens_at_barrier, first_token_counts = None, None, None
        while engine.has_unfinished_requests():
            for output in engine.step():
                now = time.perf_counter()
                count = len(output.outputs[0].token_ids) if output.outputs else 0
                counts[output.request_id] = count
                if count and output.request_id not in first_times:
                    first_times[output.request_id] = now - start
                if output.finished:
                    index = int(output.request_id.rsplit("-", 1)[-1])
                    final[index] = list(output.outputs[0].token_ids)
                    if args.decode_logprobs:
                        generated = output.outputs[0]
                        terms = [
                            -entry[token].logprob
                            for token, entry in zip(generated.token_ids, generated.logprobs, strict=True)
                        ]
                        if len(terms) != output_tokens:
                            raise RuntimeError("Incomplete generated-token log probabilities")
                        decode_nll[index] = dict(mean_nll=statistics.mean(terms), token_nll=terms)
                    if args.prompt_logprobs:
                        terms = [-entry[token].logprob for token, entry in zip(ids, output.prompt_logprobs) if entry]
                        if len(terms) != len(ids) - 1:
                            raise RuntimeError("Incomplete prompt log probabilities")
                        prompt_nll[index] = dict(mean_nll=statistics.mean(terms), token_nll=terms)
            if all_first is None and len(first_times) == args.batch:
                all_first = time.perf_counter()
                tokens_at_barrier = sum(counts.values())
                first_token_counts = list(counts.values())
        torch.npu.synchronize()
        end = time.perf_counter()
        if len(final) != args.batch or all_first is None:
            raise RuntimeError("Incomplete generation")
        tokens = [final[i] for i in range(args.batch)]
        assert all(len(row) == output_tokens for row in tokens)
        record = dict(
            round=rnd,
            ttft_seconds=min(first_times.values()),
            prefill_seconds=all_first - start,
            prefill_barrier_seconds=all_first - start,
            decode_seconds=end - all_first,
            total_seconds=end - start,
            per_request_ttft_seconds=list(first_times.values()),
            tokens_after_prefill=args.batch * output_tokens - tokens_at_barrier,
            first_token_counts=first_token_counts,
            scheduler_steps=list(trace.steps),
            tokens=tokens,
            text=[tokenizer.decode(row) for row in tokens],
            repetition_4gram=[repetition(row) for row in tokens],
            prompt_nll=[prompt_nll[index] for index in range(args.batch)] if args.prompt_logprobs else None,
            decode_nll=[decode_nll[index] for index in range(args.batch)] if args.decode_logprobs else None,
        )
        print("REQUEST", json.dumps(record, ensure_ascii=False), flush=True)
        if rnd >= 0:
            records.append(record)
    evidence = llm.apply_model(audit) if args.engine != "native" else []
    after_counts = llm.apply_model(host_decode_counts) if args.engine != "native" else []
    if args.graph and before_counts != after_counts:
        raise RuntimeError("Requested mixed Graph decode executed an eager host fallback")
    if (
        args.graph
        and args.engine != "native"
        and not all(layer["capture_bindings"] for worker in evidence for layer in worker)
    ):
        raise RuntimeError("Mixed attention was not captured in every configured layer")
    summary = {
        name: statistics.median(row[name] for row in records)
        for name in ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
    }
    result = dict(
        schema_version=SCHEMA_VERSION,
        variant=args.variant,
        library=args.library if args.engine != "native" else None,
        library_sha256=hashlib.sha256(Path(args.library).read_bytes()).hexdigest() if args.engine != "native" else None,
        model=args.model,
        engine=args.engine,
        graph=args.graph,
        cube_optimization=args.cube_optimization if args.engine != "native" else "none",
        prefill_engine=args.prefill_engine,
        prefill_key_centering=args.prefill_engine == "prompt_bnsd",
        prefill_writer=args.prefill_writer,
        decode_writer=args.decode_writer,
        kv_policy="fp16" if args.engine == "native" else args.kv_policy,
        kv_nmse=args.kv_nmse,
        q_nmse=args.q_nmse,
        p_nmse=args.p_nmse,
        input_tokens=args.input,
        output_tokens=output_tokens,
        max_model_len=args.input + args.output_tokens + 8,
        batch=args.batch,
        splits=args.splits,
        kv_bytes=args.kv_bytes,
        cache_capacity=capacity,
        max_num_batched_tokens=token_budget,
        prompt_kind=args.prompt_kind,
        prompt_source=str(args.prompt_file) if args.prompt_file else args.prompt_kind,
        prompt_logprobs=args.prompt_logprobs,
        decode_logprobs=args.decode_logprobs,
        prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        summary_median=summary,
        records=records,
        cache_audit=evidence,
        host_decode_counts_before=before_counts,
        host_decode_counts_after=after_counts,
        audit_scope="last-active-decode-batch",
        metric_note="Batch prefill barrier includes early decode; decode is the prefill-free suffix.",
        source_sha256={
            name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
            for name in (
                "benchmarks/pspkv_benchmark_validity.py",
                "benchmarks/bench_pspkv_mixed_cube_vllm.py",
                "vllm_ascend/attention/pspkv_mixed.py",
                "vllm_ascend/ops/pspkv_mixed.py",
            )
        },
    )
    result["validation"] = comparison_validity(result)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)
    print("VALIDITY", json.dumps(result["validation"], ensure_ascii=False), flush=True)
    if args.profile_dir is not None:
        prefill_params, decode_params = (
            SamplingParams(
                temperature=0,
                max_tokens=count,
                ignore_eos=True,
                seed=0,
                output_kind=RequestOutputKind.CUMULATIVE,
                detokenize=False,
            )
            for count in (1, PROFILE_OUTPUT_TOKENS)
        )
        tokens = profile_request(engine, trace, args.batch, ids, prefill_params, decode_params, args.profile_dir)
        if tokens != [row[:PROFILE_OUTPUT_TOKENS] for row in records[0]["tokens"]]:
            raise RuntimeError("Profile request changed generated tokens")
        result["profile"] = dict(directory=str(args.profile_dir), decode_steps=PROFILE_OUTPUT_TOKENS - 2)
        output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

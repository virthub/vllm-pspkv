"""Benchmark vLLM Ascend with configurable KV cache dtype.

Measures prefill (TTFT), decode, and total latency for a fixed
prompt/output length at batch=1. Prints JSON lines so the caller can
collect a table.
"""

import argparse
import json
import time
import uuid

import pspkv_int8_patch

pspkv_int8_patch.install()

from vllm import LLM, SamplingParams


def build_prompt_ids(tokenizer, target_len: int) -> list[int]:
    base = tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    if not base:
        base = [1]
    ids = []
    while len(ids) < target_len:
        ids.extend(base)
    return ids[:target_len]


def metrics_of(output) -> dict:
    m = output.metrics
    fields = {}
    for name in (
        "arrival_time",
        "last_token_time",
        "first_scheduled_time",
        "first_token_time",
        "time_in_queue",
        "finished_time",
        "scheduler_time",
        "model_forward_time",
        "model_execute_time",
    ):
        fields[name] = getattr(m, name, None)
    return fields


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=64)
    p.add_argument("--output-lens", default="")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--kv-cache-dtype", default="auto")
    p.add_argument("--max-model-len", type=int, default=0)
    p.add_argument("--gpu-mem-util", type=float, default=0.90)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--enable-prefix-caching", action="store_true")
    args = p.parse_args()

    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        dtype=args.dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        max_model_len=args.max_model_len or (args.prompt_len + max(64, args.output_len) + 8),
        gpu_memory_utilization=args.gpu_mem_util,
        tensor_parallel_size=1,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
        disable_log_stats=False,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    tok = llm.get_tokenizer()
    prompt_ids = build_prompt_ids(tok, args.prompt_len)
    request_id = args.tag or f"bench-{uuid.uuid4().hex[:8]}"
    lengths = [int(x) for x in args.output_lens.split(",")] if args.output_lens else [args.output_len]

    def run_once(tag: str, output_len: int) -> dict:
        sp = SamplingParams(
            max_tokens=output_len,
            temperature=0.0,
            ignore_eos=True,
            seed=0,
        )
        t0 = time.perf_counter()
        outs = llm.generate(
            [{"prompt_token_ids": prompt_ids} for _ in range(args.batch)],
            sp,
            use_tqdm=False,
        )
        wall = time.perf_counter() - t0
        out = outs[0]
        fields = metrics_of(out)
        first_sched = fields.get("first_scheduled_time")
        first_tok = fields.get("first_token_time")
        finished = fields.get("finished_time")
        ttft = None
        total = None
        if first_sched is not None and first_tok is not None:
            ttft = first_tok - first_sched
        if first_sched is not None and finished is not None:
            total = finished - first_sched
        if ttft is None or total is None:
            ttft = wall
            total = wall
        n_out = len(out.outputs[0].token_ids)
        return {
            "tag": tag,
            "request_id": request_id,
            "prompt_tokens": len(prompt_ids),
            "output_tokens": n_out,
            "output_len": output_len,
            "batch": args.batch,
            "wall_s": wall,
            "ttft_s": ttft,
            "total_s": total,
            "decode_s": total - ttft,
            "tokens_per_s": n_out / total if total else None,
            "metrics": fields,
            "text_head": out.outputs[0].text[:40],
        }

    by_len = {}
    for length in lengths:
        for i in range(args.warmup):
            run_once(f"warmup-{length}-{i}", length)
        rows = [run_once(f"run-{length}-{i}", length) for i in range(args.repeats)]
        by_len[str(length)] = {
            "rows": rows,
            "mean": {
                key: sum(r[key] for r in rows) / len(rows)
                for key in ("wall_s", "ttft_s", "total_s", "decode_s", "tokens_per_s")
            },
        }
    summary = {
        "model": args.model,
        "kv_cache_dtype": args.kv_cache_dtype,
        "dtype": args.dtype,
        "prompt_len": args.prompt_len,
        "batch": args.batch,
        "enforce_eager": args.enforce_eager,
        "by_output_len": by_len,
    }
    print("BENCH_RESULT " + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

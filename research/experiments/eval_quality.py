#!/usr/bin/env python3
"""Offline quality evaluation for PSP-KV vs baseline.

Computes a teacher-forced PPL over fixed text segments (default: a text file built
from the repo's benchmark corpus) and greedy generations for a fixed prompt set,
so that outputs can be compared across KV-cache configurations.

Usage:
  python eval_quality.py --model <hf-id-or-path> --out quality.json \
      [--text-file TEXT] [--segments 16] [--seg-len 1024] [--max-tokens 1]

Environment (backend selection) is inherited from the caller, e.g.:
  VLLM_ATTENTION_BACKEND=PSP_KV PSPKV_PRECISION=e4m3 PSPKV_AVG_BYTES=1.0 \
  python eval_quality.py ...
"""
import argparse
import json
import math
import os
import sys


PROMPTS = [
    "The capital of France is",
    "Explain in one sentence why the sky appears blue:",
    "Write a short Python function that returns the Fibonacci sequence up to n:",
    "List three differences between TCP and UDP:",
    "Summarize the following sentence in one word: The experiment failed due to a power outage.",
    "Translate 'good morning' into Chinese:",
    "What is 17 * 23?",
    "Complete the sequence: 2, 4, 8, 16,",
    "Give a one-sentence definition of a KV cache.",
    "What is the boiling point of water at sea level in Celsius?",
]


def load_text(path, fallback_chars=200_000):
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    # Read-only fallback: use a repository text file so the script runs anywhere.
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in [
        os.path.join(here, "..", "..", "benchmarks", "sonnet.txt"),
        os.path.join(here, "text.txt"),
    ]:
        if os.path.isfile(cand):
            with open(cand, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
    return ("The quick brown fox jumps over the lazy dog. " * 5000)[:fallback_chars]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--text-file", default=None)
    p.add_argument("--segments", type=int, default=16)
    p.add_argument("--seg-len", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--attention-backend", default=None)
    p.add_argument("--kv-cache-dtype", default=None)
    p.add_argument("--max-num-batched-tokens", type=int, default=None,
                   help="If set small (e.g. 128), prompts are chunk-prefilled so later "
                        "tokens read the (compressed) KV cache, making PPL sensitive to KV precision.")
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    text = load_text(args.text_file)
    tokenizer = None
    llm_kwargs = dict(
        model=args.model,
        tokenizer=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        enforce_eager=True,
    )
    if args.attention_backend:
        llm_kwargs["attention_backend"] = args.attention_backend
    if args.kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if args.max_num_batched_tokens:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    ids = tokenizer.encode(text, add_special_tokens=False)
    seg_len = min(args.seg_len, args.max_model_len - 8)
    segments = []
    for i in range(args.segments):
        start = i * seg_len
        if start + 8 > len(ids):
            break
        segments.append(ids[start:start + seg_len])

    # Teacher-forced NLL via prompt_logprobs; position 0 has no logprob.
    sampling = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    total_nll, total_tok = 0.0, 0
    per_seg = []
    for seg in segments:
        out = llm.generate([{"prompt_token_ids": seg}], sampling_params=sampling, use_tqdm=False)[0]
        pl = out.prompt_logprobs
        nll, cnt = 0.0, 0
        if pl is not None:
            for pos in range(1, len(seg)):
                entry = pl[pos]
                if not entry:
                    continue
                tid = seg[pos]
                if tid in entry:
                    nll -= float(entry[tid].logprob)
                    cnt += 1
        per_seg.append({"tokens": len(seg), "scored": cnt, "nll": nll})
        total_nll += nll
        total_tok += cnt
    ppl = math.exp(total_nll / total_tok) if total_tok else float("nan")

    # Greedy generations for cross-configuration comparison.
    gen_sampling = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
    gens = llm.generate(PROMPTS, sampling_params=gen_sampling, use_tqdm=False)
    outputs = [g.outputs[0].text for g in gens]

    result = {
        "model": args.model,
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("VLLM_", "PSPKV_", "VIRTHUB_"))},
        "segments": len(segments),
        "seg_len": seg_len,
        "scored_tokens": total_tok,
        "ppl": ppl,
        "per_segment": per_seg,
        "prompts": PROMPTS,
        "outputs": outputs,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"WROTE {args.out} ppl={ppl:.6f} scored_tokens={total_tok}")


if __name__ == "__main__":
    sys.exit(main())

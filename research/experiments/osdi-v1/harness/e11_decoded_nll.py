#!/usr/bin/env python3
"""E11 (decode-path NLL): teacher-forced log-probabilities of greedy tokens.

Motivation: the prefill path in the PSP-KV backend runs on unquantised KV, so
prompt log-probabilities cannot see the cache.  The log-probability of each
*generated* token, however, is produced by a decode step that reads the stored
pages.  Averaging those NLLs over a fixed prompt set therefore measures the
quality of the representation that actually gets served.

Every method is run in its own process with the same prompt ids, the same
weights dtype and the same number of decode steps; the reference is the native
attention backend on the same machine.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "The capital of Japan is",
    "Gold has atomic number",
    "Water boils at",
    "The First World War began in",
    "A prime number is a number that",
    "The chemical symbol for sodium is",
    "The largest planet in the solar system is",
    "Shakespeare wrote the play",
    "The speed of light in vacuum is approximately",
    "The human genome contains",
    "The Amazon river flows through",
    "In 1969 the first humans landed on",
    "The theory of general relativity was proposed by",
    "The boiling point of nitrogen is",
    "Photosynthesis converts carbon dioxide and water into",
]


def run(args: argparse.Namespace) -> dict:
    import torch
    from vllm import LLM, SamplingParams

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    env_note = {k: v for k, v in os.environ.items() if k.startswith(("PSPKV", "PSP_KV"))}

    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=args.enforce_eager,
        attention_backend=args.attention_backend,
        block_size=args.block_size,
        disable_log_stats=True,
        seed=0,
    )
    sp = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,
        ignore_eos=True,
        logprobs=1,
    )
    outs = llm.generate(PROMPTS, sp, use_tqdm=False)

    per_prompt = []
    for prompt, out in zip(PROMPTS, outs):
        comp = out.outputs[0]
        token_ids = list(comp.token_ids)
        lps = []
        for step, lp_dict in enumerate(comp.logprobs):
            tok = token_ids[step]
            entry = lp_dict.get(tok) if lp_dict else None
            if entry is None:
                lps.append(None)
            else:
                lps.append(float(entry.logprob))
        valid = [x for x in lps if x is not None]
        per_prompt.append(
            {
                "prompt": prompt,
                "token_ids": token_ids,
                "text": comp.text,
                "logprobs": lps,
                "nll": (-sum(valid) / len(valid)) if valid else None,
            }
        )

    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    nlls = [p["nll"] for p in per_prompt if p["nll"] is not None]
    return {
        "method": args.method,
        "attention_backend": args.attention_backend,
        "enforce_eager": args.enforce_eager,
        "block_size": args.block_size,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "n_prompts": len(PROMPTS),
        "env": env_note,
        "mean_nll": sum(nlls) / len(nlls) if nlls else None,
        "per_prompt": per_prompt,
        "host": platform.node(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--attention-backend", default=None)
    ap.add_argument("--model", default=os.path.expanduser("~/pspkv-osdi/models/Qwen3-1.7B"))
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    payload = run(args)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(payload, indent=1))
    print(f"NLL {args.method}: mean_nll={payload['mean_nll']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

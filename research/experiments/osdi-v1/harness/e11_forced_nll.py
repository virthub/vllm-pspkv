#!/usr/bin/env python3
"""E11 (teacher-forced decode NLL).

Why this exists: with greedily generated texts, each method produces a
different continuation, so a plain "mean NLL of our own tokens" is not
comparable across methods.  Here every method is forced to emit the *same*
reference continuation (produced once by the native backend), so every
log-probability is measured on identical tokens.  The log-probability of a
generated token is computed by a decode step that reads the stored pages --
which is exactly the representation quality we want to measure.

The forcing is done with a per-request logits processor that sets every logit
except the target token to -inf, so the sampler always picks the target while
vLLM still records its log-probability.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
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


class ForceTokens:
    """Logits processor that forces a fixed continuation token at each step."""

    def __init__(self, target_ids: list[int]):
        self.target_ids = target_ids

    def __call__(self, token_ids, logits):
        import torch

        step = len(token_ids)
        if step < len(self.target_ids):
            masked = torch.full_like(logits, float("-inf"))
            tok = self.target_ids[step]
            masked[..., tok] = logits[..., tok]
            return masked
        return logits


def build_llm(args):
    from vllm import LLM

    return LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=args.enforce_eager,
        attention_backend=args.attention_backend,
        block_size=args.block_size,
        disable_log_stats=True,
        seed=0,
    )


def collect_nll(llm, prompt: str, target_ids: list[int]) -> dict:
    from vllm import SamplingParams

    sp = SamplingParams(
        max_tokens=len(target_ids),
        temperature=0.0,
        ignore_eos=True,
        logprobs=1,
        logits_processors=[ForceTokens(target_ids)],
    )
    out = llm.generate([prompt], sp, use_tqdm=False)[0].outputs[0]
    got = list(out.token_ids)
    lps = []
    for step, tok in enumerate(got):
        entry = out.logprobs[step].get(tok) if out.logprobs and step < len(out.logprobs) else None
        lps.append(float(entry.logprob) if entry is not None else None)
    valid = [x for x in lps if x is not None]
    return {
        "prompt": prompt,
        "tokens_match": got == target_ids[: len(got)],
        "n_steps": len(got),
        "logprobs": lps,
        "nll": (-sum(valid) / len(valid)) if valid else None,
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
    ap.add_argument("--reference", default=None,
                    help="JSON from a previous run; reuse its continuations as targets")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    llm = build_llm(args)

    if args.reference and Path(args.reference).exists():
        ref = json.loads(Path(args.reference).read_text())
        targets = {p["prompt"]: p["token_ids"] for p in ref["per_prompt"]}
    else:
        # Bootstrap: native greedy continuation becomes the shared target text.
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, ignore_eos=True)
        outs = llm.generate(PROMPTS, sp, use_tqdm=False)
        targets = {p: list(o.outputs[0].token_ids) for p, o in zip(PROMPTS, outs)}

    per_prompt = [collect_nll(llm, p, targets[p]) for p in PROMPTS]
    nlls = [x["nll"] for x in per_prompt if x["nll"] is not None]

    payload = {
        "method": args.method,
        "attention_backend": args.attention_backend,
        "enforce_eager": args.enforce_eager,
        "block_size": args.block_size,
        "model": args.model,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("PSPKV", "PSP_KV"))},
        "mean_nll": sum(nlls) / len(nlls) if nlls else None,
        "n_prompts": len(PROMPTS),
        "targets": targets,
        "per_prompt": per_prompt,
        "host": platform.node(),
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(payload, indent=1))
    print(f"NLL {args.method}: mean_nll={payload['mean_nll']:.6f} n={len(nlls)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

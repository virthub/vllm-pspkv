#!/usr/bin/env python
"""E11-lite: does end-to-end output survive the compressed KV path?

Runs the same greedy prompts through the native backend and through the PSP-KV
backend (basic format generation), then reports how often the two agree.

This is a *quality smoke*, not a benchmark: the current CUDA attention kernels
are single-thread reference implementations, so the wall-clock numbers here say
nothing about PSP-KV performance.  They are recorded only so that a future run
with real kernels can be compared against the same script.

Usage:
  python e11_quality_lite.py --model models/Qwen3-1.7B --json out.json
"""

import argparse
import json
import time
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "The capital of Japan is",
    "The chemical symbol for gold is",
    "The largest planet in the solar system is",
    "Water boils at 100 degrees Celsius at sea level. True or false?",
    "2 + 2 equals",
    "The author of Hamlet was",
    "The square root of 144 is",
    "The first president of the United States was",
    "Photosynthesis converts carbon dioxide and water into",
    "The currency of Switzerland is",
    "The longest river in Africa is",
    "The chemical formula for table salt is",
    "The speed of light in vacuum is approximately",
    "The Great Wall of China is located in",
    "The smallest prime number is",
]


def run_backend(model, backend, prompts, max_tokens, gpu_mem, enforce_eager):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model,
        max_model_len=512,
        gpu_memory_utilization=gpu_mem,
        enforce_eager=enforce_eager,
        attention_backend=backend,
        trust_remote_code=True,
        disable_log_stats=True,
    )
    sampling = SamplingParams(max_tokens=max_tokens, temperature=0.0)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sampling)
    wall = time.perf_counter() - t0
    import torch

    peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    texts = [o.outputs[0].text for o in outs]
    del llm
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    time.sleep(2)
    return texts, wall, peak_mib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--gpu-mem", type=float, default=0.40)
    args = ap.parse_args()

    out = {"model": args.model, "max_tokens": args.max_tokens, "prompts": PROMPTS}

    native_texts, native_wall, native_peak = run_backend(
        args.model, "FLASH_ATTN", PROMPTS, args.max_tokens, args.gpu_mem, True
    )
    out["native"] = {"seconds": round(native_wall, 2), "peak_mib": native_peak, "texts": native_texts}

    psp_texts, psp_wall, psp_peak = run_backend(
        args.model, "PSP_KV", PROMPTS, args.max_tokens, args.gpu_mem, True
    )
    out["pspkv"] = {"seconds": round(psp_wall, 2), "peak_mib": psp_peak, "texts": psp_texts}

    exact = sum(1 for a, b in zip(native_texts, psp_texts) if a == b)
    prefix = 0
    for a, b in zip(native_texts, psp_texts):
        n = 0
        for ca, cb in zip(a, b):
            if ca != cb:
                break
            n += 1
        prefix += n
    total_chars = sum(len(a) for a in native_texts) or 1
    out["agreement"] = {
        "exact_match": exact,
        "n": len(PROMPTS),
        "exact_match_rate": round(exact / len(PROMPTS), 4),
        "prefix_char_agreement": round(prefix / total_chars, 4),
    }
    out["diffs"] = [
        {"prompt": p, "native": a, "pspkv": b}
        for p, a, b in zip(PROMPTS, native_texts, psp_texts)
        if a != b
    ]
    out["note"] = (
        "wall-clock is dominated by single-thread reference attention kernels; "
        "do not treat it as PSP-KV performance"
    )

    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("agreement", "note")}, ensure_ascii=False))
    print(json.dumps({"native": out["native"]["seconds"], "pspkv": out["pspkv"]["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

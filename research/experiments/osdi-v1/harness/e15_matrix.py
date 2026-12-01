#!/usr/bin/env python3
"""E15 offline engine matrix: one method, several request shapes, paired rounds.

Every shape is generated with the *same* prompt token ids in every method, so a
difference between two methods cannot come from different inputs.  Timings are
taken from the engine's own request stats (arrival, first token, last token),
which keeps the client-side overhead out of the measurement.

Usage (one process per method, so that a crash or an OOM cannot poison the rest):

    python e15_matrix.py --model models/Qwen3-1.7B --out results/x.json \
        --attention-backend PSP_KV --rounds 5 --smoke

The driver `run_e15.sh` loops over the methods and merges the JSON files.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any

SHAPES = [(512, 1), (512, 4), (2048, 1), (2048, 4),
          (8192, 1), (8192, 4), (32768, 1), (32768, 4)]
SMOKE_SHAPES = [(512, 1), (512, 4), (2048, 1), (2048, 4)]


def build_prompt(tokenizer, ctx: int, seed: int) -> list[int]:
    """A deterministic prompt of exactly `ctx` tokens."""
    vocab = tokenizer.vocab_size
    ids = [(seed * 7919 + i * 104729) % (vocab - 1) + 1 for i in range(ctx)]
    ids[0] = tokenizer.bos_token_id or 1
    return ids


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    i = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[i]


def summarize(rows: list[dict[str, Any]], num_output: int) -> dict[str, Any]:
    ttft = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
    dec = [r["decode_s"] for r in rows if r.get("decode_s") is not None]
    tot = [r["total_s"] for r in rows if r.get("total_s") is not None]
    tpot = [r["tpot_ms"] for r in rows if r.get("tpot_ms") is not None]
    out: dict[str, Any] = {"n": len(rows)}
    if ttft:
        out["ttft_ms_median"] = statistics.median(ttft)
        out["ttft_ms_p10"] = pct(ttft, 0.10)
        out["ttft_ms_p90"] = pct(ttft, 0.90)
    if dec:
        out["decode_s_median"] = statistics.median(dec)
    if tot:
        out["total_s_median"] = statistics.median(tot)
    if tpot:
        out["tpot_ms_median"] = statistics.median(tpot)
        out["tpot_ms_p90"] = pct(tpot, 0.90)
    out["output_tokens_per_req"] = num_output
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", required=True, help="label written into the JSON")
    ap.add_argument("--attention-backend", default=None)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--num-output", type=int, default=128)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--smoke", action="store_true", help="only 512/2048 x B1/B4")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("VLLM_USE_V1", "1")

    import torch
    from vllm import LLM, SamplingParams

    shapes = SMOKE_SHAPES if args.smoke else SHAPES

    kwargs: dict[str, Any] = dict(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        dtype="bfloat16",
        enforce_eager=args.enforce_eager,
        disable_log_stats=False,
        kv_cache_dtype=args.kv_cache_dtype,
    )
    if args.attention_backend:
        kwargs["attention_backend"] = args.attention_backend

    t_load = time.perf_counter()
    llm = LLM(**kwargs)
    load_s = time.perf_counter() - t_load
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=args.num_output,
                        ignore_eos=True)

    # ---- warmup: matmul/cuda-graph/module lazy init, never recorded -------
    for _ in range(args.warmup):
        llm.generate([build_prompt(tok, 128, 1)], sp, use_tqdm=False)

    missing = 0
    results: list[dict[str, Any]] = []
    for ctx, batch in shapes:
        # The shape's "context" is prompt + output; shrink the prompt so that a
        # shape never exceeds the engine's max model length.
        prompt_len = min(ctx, args.max_model_len - args.num_output)
        prompts = [build_prompt(tok, prompt_len, 1 + i) for i in range(batch)]
        for rnd in range(args.rounds):
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            wall = time.perf_counter() - t0
            rows = []
            for out in outs:
                m = out.metrics
                ttft_ms = None
                decode_s = None
                tpot_ms = None
                if m is not None:
                    if getattr(m, "first_token_latency", 0.0):
                        ttft_ms = float(m.first_token_latency) * 1000.0
                    elif getattr(m, "first_token_ts", 0.0) and getattr(m, "arrival_time", 0.0):
                        ttft_ms = (m.first_token_ts - m.arrival_time) * 1000.0
                    if getattr(m, "first_token_ts", 0.0) and getattr(m, "last_token_ts", 0.0):
                        decode_s = m.last_token_ts - m.first_token_ts
                    if decode_s and args.num_output > 1:
                        tpot_ms = decode_s * 1000.0 / (args.num_output - 1)
                if ttft_ms is None:
                    missing += 1
                n_out = len(out.outputs[0].token_ids) if out.outputs else 0
                rows.append(dict(ttft_ms=ttft_ms,
                                 decode_s=decode_s,
                                 total_s=(ttft_ms / 1000.0 + decode_s)
                                 if (ttft_ms is not None and decode_s is not None) else None,
                                 tpot_ms=tpot_ms,
                                 n_out=n_out,
                                 wall_s=wall / len(outs)))
            results.append(dict(ctx=ctx, prompt_len=prompt_len, batch=batch, round=rnd,
                                warm_cache=bool(getattr(outs[0], "num_cached_tokens", 0)),
                                summary=summarize(rows, args.num_output),
                                rows=rows))

    peak_alloc = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    peak_res = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None
    report = dict(
        method=args.method,
        attention_backend=args.attention_backend,
        enforce_eager=args.enforce_eager,
        kv_cache_dtype=args.kv_cache_dtype,
        env={k: v for k, v in os.environ.items() if k.startswith("PSPKV_")},
        model=args.model,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        load_s=load_s,
        rounds=args.rounds,
        num_output=args.num_output,
        metrics_missing=missing,
        peak_alloc_bytes=peak_alloc,
        peak_reserved_bytes=peak_res,
        results=results,
    )
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    for r in results:
        s = r["summary"]
        print(f"ctx={r['ctx']:>5} B={r['batch']} r={r['round']} "
              f"ttft={s.get('ttft_ms_median') and round(s['ttft_ms_median'], 1)}ms "
              f"tpot={s.get('tpot_ms_median') and round(s['tpot_ms_median'], 2)}ms "
              f"total={s.get('total_s_median') and round(s['total_s_median'], 3)}s")
    print(f"wrote {args.out} (load {load_s:.1f}s, metrics_missing={missing})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

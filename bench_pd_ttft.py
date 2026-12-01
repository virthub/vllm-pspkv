#!/usr/bin/env python3
"""PD benchmark with TTFT (streaming). Measures TTFT / decode / total per request.

Usage:
  python3 bench_pd_ttft.py --url http://127.0.0.1:18081/v1/completions \
      --model Qwen/Qwen3-0.6B --prompt-len 512 --output-len 64 --batch 1 \
      --rounds 2 --warmup 1 --tag int8-512-b1 --out /workspace/dbg/results.jsonl
"""
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

FILLER = "The quick brown fox jumps over the lazy dog. "


def build_prompt(idx: int, prompt_len: int) -> str:
    # FILLER is ~45 chars ~= 10 tokens, so prompt_len//10 repeats ~= prompt_len tokens
    return ("[%d] " % idx) + FILLER * (prompt_len // 10 + 1)


def one_request(url, model, prompt, output_len, results, idx, timeout):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": output_len,
        "temperature": 0.0,
        "ignore_eos": True,
        "seed": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    ttft = None
    n_chunks = 0
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("choices"):
                    ch = obj["choices"][0]
                    delta = ch.get("text") or ""
                    if delta and ttft is None:
                        ttft = time.time() - t0
                    if delta:
                        n_chunks += 1
        t1 = time.time()
        total = t1 - t0
        results[idx] = {
            "ok": True,
            "ttft": ttft if ttft is not None else total,
            "total": total,
            "n_chunks": n_chunks,
            "completion_tokens": (usage or {}).get("completion_tokens", n_chunks),
            "prompt_tokens": (usage or {}).get("prompt_tokens"),
        }
    except Exception as e:  # noqa: BLE001
        results[idx] = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}


def run_round(args, round_idx):
    results = {}
    threads = []
    t_wall0 = time.time()
    for i in range(args.batch):
        prompt = build_prompt(i, args.prompt_len)
        th = threading.Thread(
            target=one_request,
            args=(args.url, args.model, prompt, args.output_len, results, i, args.timeout),
        )
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    wall = time.time() - t_wall0
    rows = [results.get(i) for i in range(args.batch)]
    ok_rows = [r for r in rows if r and r.get("ok")]
    if not ok_rows:
        print("ROUND_FAIL", round_idx, json.dumps(rows)[:600], flush=True)
        return None
    ttfts = [r["ttft"] for r in ok_rows]
    totals = [r["total"] for r in ok_rows]
    decodes = []
    for r in ok_rows:
        n = max(1, int(r.get("completion_tokens") or args.output_len))
        decodes.append((r["total"] - r["ttft"]) / max(1, n - 1))
    row = {
        "tag": args.tag,
        "prompt_len": args.prompt_len,
        "output_len": args.output_len,
        "batch": args.batch,
        "round": round_idx,
        "ok": len(ok_rows),
        "ttft_mean_s": round(statistics.mean(ttfts), 4),
        "ttft_max_s": round(max(ttfts), 4),
        "decode_mean_s_per_tok": round(statistics.mean(decodes), 5),
        "total_mean_s": round(statistics.mean(totals), 4),
        "total_max_s": round(max(totals), 4),
        "prompt_tokens": (ok_rows[0].get("prompt_tokens") if ok_rows else None),
        "wall_s": round(wall, 4),
        "throughput_tok_s": round(sum(int(r.get("completion_tokens") or 0) for r in ok_rows) / wall, 2),
    }
    print("RESULT " + json.dumps(row, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18081/v1/completions")
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--tag", default="run")
    p.add_argument("--out", default="")
    p.add_argument("--timeout", type=float, default=1200.0)
    args = p.parse_args()

    for w in range(args.warmup):
        print("WARMUP %d" % w, flush=True)
        run_round(args, -1 - w)
    rows = []
    for r in range(args.rounds):
        row = run_round(args, r)
        if row:
            rows.append(row)
    if rows:
        summary = {
            "tag": args.tag,
            "prompt_len": args.prompt_len,
            "output_len": args.output_len,
            "batch": args.batch,
            "rounds": len(rows),
            "ttft_mean_s": round(statistics.mean([r["ttft_mean_s"] for r in rows]), 4),
            "decode_mean_s_per_tok": round(
                statistics.mean([r["decode_mean_s_per_tok"] for r in rows]), 5
            ),
            "total_mean_s": round(statistics.mean([r["total_mean_s"] for r in rows]), 4),
            "total_best_s": round(min(r["total_mean_s"] for r in rows), 4),
        }
        print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps({"SUMMARY": summary}, ensure_ascii=False) + "\n")
    else:
        print("ALL_ROUNDS_FAILED", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

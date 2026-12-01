#!/usr/bin/env python3
"""Benchmark the PD proxy: concurrent requests, prompt/output lengths."""
import argparse, json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:18080/v1/completions"

def one(args, idx, max_tokens):
    # build a prompt whose token count is roughly prompt_len: repeat a short phrase
    unit = "The quick brown fox jumps over the lazy dog. "
    n = max(1, args.prompt_len // 9)
    prompt = f"[{idx}] " + (unit * n)
    data = {"model": args.model, "prompt": prompt, "max_tokens": max_tokens,
            "temperature": 0.0, "ignore_eos": True, "seed": 0}
    req = urllib.request.Request(args.url, data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.loads(r.read().decode())
    return time.time() - t0, body

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--tag", default="fp16")
    p.add_argument("--url", default=URL)
    p.add_argument("--out", default="/workspace/pd/bench-results.jsonl")
    args = p.parse_args()

    # warmup: short request to trigger graph capture / connector init
    for i in range(args.warmup):
        try:
            one(args, 9000 + i, 1)
        except Exception as e:
            print("WARMUP_ERR", repr(e), flush=True)

    rows = []
    for r in range(args.rounds):
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.batch) as ex:
            res = list(ex.map(lambda i: one(args, r * 100 + i, args.output_len), range(args.batch)))
        wall = time.time() - t0
        lat = [x[0] for x in res]
        usage = res[0][1].get("usage", {})
        rows.append({"round": r, "batch": args.batch, "wall_s": wall,
                     "mean_s": sum(lat) / len(lat), "max_s": max(lat),
                     "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens")})
        print("RESULT", json.dumps({**rows[-1], "tag": args.tag,
                                    "prompt_len": args.prompt_len,
                                    "output_len": args.output_len}), flush=True)
    best = min(r["mean_s"] for r in rows)
    print("SUMMARY", json.dumps({"tag": args.tag, "prompt_len": args.prompt_len,
                                 "output_len": args.output_len, "batch": args.batch,
                                 "best_mean_s": best,
                                 "best_wall_s": min(r["wall_s"] for r in rows)}), flush=True)
    with open(args.out, "a") as f:
        for row in rows:
            f.write(json.dumps({**row, "tag": args.tag, "prompt_len": args.prompt_len,
                                "output_len": args.output_len}) + "\n")

if __name__ == "__main__":
    main()

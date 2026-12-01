#!/usr/bin/env python3
"""Request-level latency matrix through the OpenAI-compatible server.

One method = one server process with a fixed environment.  Requests are issued
sequentially per round (decode-only traffic, no queueing), so the numbers answer
"how fast is one request" and not "how much goodput does the machine sustain";
the shape matrix (input length x batch level) is what the paper's small matrix
uses.  Everything that the run depends on is written into the JSON report so a
number can never be attributed to a different configuration.

Usage
  bench_http.py --methods native_fp16,psp_e4m3 --rounds 5 --out report.json
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
import time
import urllib.error
import urllib.request

SHAPES = [  # (prompt tokens, output tokens)
    (512, 128),
    (2048, 128),
    (8192, 128),
    (32768, 128),
]
BATCHES = [1, 4]

METHODS = {
    # name: (extra env, description)
    "native": ({}, "vendor best available path (FlashAttention if built)"),
    "native_eager": ({"VLLM_ATTENTION_BACKEND": "FLASH_ATTN", "_EAGER": "1"},
                     "same native path, eager execution, graph disabled"),
    # format 0 = basic reader (token-major V), the only layout the in-tree
    # quantize-and-scatter writer produces; format 1 (enhanced) needs a writer
    # that stores V transposed, which does not exist in this checkout.
    "psp_fp16": ({"VLLM_ATTENTION_BACKEND": "PSP_KV", "PSPKV_FORMAT": "0",
                  "PSPKV_PRECISION": "0"},
                 "PSP-KV basic reader, lossless 16-bit blocks"),
    "psp_e4m3": ({"VLLM_ATTENTION_BACKEND": "PSP_KV", "PSPKV_FORMAT": "0",
                  "PSPKV_PRECISION": "1"},
                 "PSP-KV basic reader, e4m3 blocks (uniform; no strategy layer)"),
}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 900.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return True
        except (urllib.error.URLError, ConnectionError):
            time.sleep(2)
    return False


def stream_request(port: int, prompt_len: int, out_len: int) -> dict:
    """One streaming completion; returns ttft / total / decode seconds."""
    body = json.dumps({
        "model": "qwen",
        "prompt": "word " * max(1, prompt_len - 1),
        "max_tokens": out_len,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            if first is None:
                first = time.perf_counter() - t0
            n_chunks += 1
    total = time.perf_counter() - t0
    if first is None:
        raise RuntimeError("no streamed token")
    return {
        "ttft_s": first,
        "total_s": total,
        "decode_s": total - first,
        "n_chunks": n_chunks,
        "decode_steps": max(1, n_chunks - 1),
    }


def launch(method: str, model: str, max_model_len: int, port: int,
           log_path: str) -> subprocess.Popen:
    env = dict(os.environ)
    extra = dict(METHODS[method][0])
    eager = extra.pop("_EAGER", None) is not None
    env.update(extra)
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--served-model-name", "qwen",
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", "0.60",
        "--dtype", "bfloat16",
    ]
    if eager:
        cmd += ["--enforce-eager"]
    log = open(log_path, "wb")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def run_method(method: str, args) -> dict:
    port = free_port()
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, f"server_{method}.log")
    proc = launch(method, args.model, args.max_model_len, port, log_path)
    result = {"method": method, "description": METHODS[method][1],
              "server_log": log_path, "shapes": [], "status": "PASS"}
    try:
        if not wait_ready(port, proc):
            result["status"] = "SERVER_FAILED"
            return result
        for prompt_len, out_len in SHAPES:
            for batch in BATCHES:
                if prompt_len > args.max_model_len:
                    continue
                rounds = []
                for r in range(args.rounds + args.warmup):
                    with ThreadPoolExecutor(max_workers=batch) as pool:
                        futs = [pool.submit(stream_request, port, prompt_len, out_len)
                                for _ in range(batch)]
                        reps = [f.result() for f in futs]
                    if r < args.warmup:
                        continue
                    # batch > 1 shares one round: report the max (slowest request)
                    rounds.append({
                        "ttft_s": max(x["ttft_s"] for x in reps),
                        "total_s": max(x["total_s"] for x in reps),
                        "decode_s": max(x["decode_s"] for x in reps),
                        "sum_total_s": sum(x["total_s"] for x in reps),
                    })
                ttfts = [x["ttft_s"] for x in rounds]
                totals = [x["total_s"] for x in rounds]
                result["shapes"].append({
                    "prompt_tokens": prompt_len,
                    "output_tokens": out_len,
                    "batch": batch,
                    "rounds": rounds,
                    "ttft_median": statistics.median(ttfts),
                    "ttft_min": min(ttfts),
                    "ttft_max": max(ttfts),
                    "total_median": statistics.median(totals),
                    "total_min": min(totals),
                })
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:
            pass
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/pspkv-osdi/models/Qwen3-1.7B"))
    ap.add_argument("--methods", default="native,native_eager,psp_fp16,psp_e4m3")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.out_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    report = {"device": None, "methods": [], "shapes": [f"{a}x{b}" for a, b in SHAPES]}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True)
        report["device"] = out.stdout.strip()
    except Exception:
        pass
    for method in args.methods.split(","):
        method = method.strip()
        if not method:
            continue
        print(f"[bench] method={method}", flush=True)
        rep = run_method(method, args)
        for s in rep.get("shapes", []):
            print(f"  {s['prompt_tokens']}x{s['output_tokens']} B{s['batch']}: "
                  f"ttft={s['ttft_median']*1000:.1f}ms total={s['total_median']*1000:.1f}ms",
                  flush=True)
        report["methods"].append(rep)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[bench] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

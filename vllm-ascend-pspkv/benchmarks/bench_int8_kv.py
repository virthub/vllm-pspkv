#!/usr/bin/env python3
"""Run the INT8-KV vs native-FP16 table on Ascend.

Each row is one model; each mode is a separate process because vLLM fixes the
KV dtype at engine construction.  Output matches the reference table:
model | phase | baseline | int8 | speedup.
"""

import argparse
import json
import os
import subprocess
import sys


def run_one(worker, model, tag, args, int8):
    env = dict(os.environ)
    env["VLLM_ASCEND_INT8_KV"] = "1" if int8 else "0"
    env.setdefault("VLLM_USE_MODELSCOPE", "1")
    cmd = [
        sys.executable,
        worker,
        "--model",
        model,
        "--prompt-len",
        str(args.prompt_len),
        "--output-lens",
        f"1,{args.output_len}",
        "--batch",
        str(args.batch),
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        "--max-model-len",
        str(args.max_model_len),
        "--tag",
        tag,
    ]
    if args.enforce_eager:
        cmd.append("--enforce-eager")
    print("[run]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-4000:])
        raise SystemExit(f"worker failed: {tag}")
    for line in proc.stdout.splitlines():
        if line.startswith("BENCH_WORKER "):
            return json.loads(line[len("BENCH_WORKER ") :])
    raise SystemExit(f"no result from {tag}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=64)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-model-len", type=int, default=4160)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--out", default="int8-kv-table.json")
    args = p.parse_args()

    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_worker.py")
    rows = []
    for model in args.models:
        base = run_one(worker, model, os.path.basename(model) + "-base", args, False)
        int8 = run_one(worker, model, os.path.basename(model) + "-int8", args, True)
        b1 = base["by_len"]["1"]["wall_s"]
        bt = base["by_len"][str(args.output_len)]["wall_s"]
        i1 = int8["by_len"]["1"]["wall_s"]
        it = int8["by_len"][str(args.output_len)]["wall_s"]
        rows.append(
            {
                "model": os.path.basename(model),
                "prefill_fp16_ms": b1 * 1000,
                "decode_fp16_ms": (bt - b1) * 1000,
                "total_fp16_ms": bt * 1000,
                "prefill_int8_ms": i1 * 1000,
                "decode_int8_ms": (it - i1) * 1000,
                "total_int8_ms": it * 1000,
                "speedup": bt / it,
            }
        )
        print(
            f"{rows[-1]['model']:<22} fp16 total {bt * 1000:8.1f} ms  "
            f"int8 total {it * 1000:8.1f} ms  speedup {bt / it:5.2f}x",
            flush=True,
        )
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print("\n| model | phase | baseline (fp16) | int8 KV | speedup |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['model']} | prefill | {r['prefill_fp16_ms']:.1f} ms | {r['prefill_int8_ms']:.1f} ms | {r['prefill_fp16_ms'] / r['prefill_int8_ms']:.2f}x |"
        )
        print(
            f"| {r['model']} | decode (64 tok) | {r['decode_fp16_ms']:.1f} ms | {r['decode_int8_ms']:.1f} ms | {r['decode_fp16_ms'] / r['decode_int8_ms']:.2f}x |"
        )
        print(
            f"| {r['model']} | total | {r['total_fp16_ms']:.1f} ms | {r['total_int8_ms']:.1f} ms | {r['speedup']:.2f}x |"
        )
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

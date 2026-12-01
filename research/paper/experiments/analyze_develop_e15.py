"""Recompute E15 medians and latency reductions without changing raw artifacts.

Run from the repository root with .venv/bin/python. Only the standard library
is needed; no model or accelerator is loaded.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=Path("research/experiments/osdi-v1/results/osdi-v1/E15c/"
                     "rtx5090d_v2/Qwen3-1.7B/cfg-base-v1/20261114T181354"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("research/paper/experiments/DEVELOP_E15_RECOMPUTED_2026-11-14.csv"),
    )
    args = parser.parse_args()
    metrics = ("ttft_ms", "decode_s", "total_s", "tpot_ms")
    records = {}
    for path in sorted(args.input.glob("B0[0-4]_*.json")):
        payload = json.loads(path.read_text())
        groups = defaultdict(list)
        for row in payload["results"]:
            groups[row["prompt_len"], row["batch"]].append(row)
        for (prompt, batch), rows in groups.items():
            record = dict(method=payload["method"], prompt_tokens=prompt,
                          batch=batch, output_tokens=payload["num_output"],
                          rounds=len(rows),
                          warm_cache_rounds=sum(bool(r["warm_cache"]) for r in rows))
            for metric in metrics:
                record[metric] = median(r["summary"][metric + "_median"] for r in rows)
            records[payload["method"], prompt, batch] = record
    if not records:
        raise ValueError(f"No E15 records found in {args.input}")
    for (_, prompt, batch), record in records.items():
        for anchor, label in (("B01_native_eager", "native_eager"),
                              ("B02_psp_lossless", "psp_lossless"),
                              ("B00_native", "native_graph")):
            baseline = records[anchor, prompt, batch]
            for metric in metrics:
                record[f"{metric}_reduction_pct_vs_{label}"] = (
                    100 * (1 - record[metric] / baseline[metric]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(records.values()))))
        writer.writeheader()
        writer.writerows(records.values())
    print("Positive percentage = latency reduction; negative = slower.")
    print("Prompt | B | Method | TTFT ms | TPOT ms | Total s | vs native eager | vs PSP lossless")
    for (_, prompt, batch), r in records.items():
        if batch == 1 and prompt in (512, 8192, 32640):
            print(f"{prompt} | {batch} | {r['method']} | {r['ttft_ms']:.3f} | "
                  f"{r['tpot_ms']:.3f} | {r['total_s']:.4f} | "
                  f"{r['total_s_reduction_pct_vs_native_eager']:+.2f}% | "
                  f"{r['total_s_reduction_pct_vs_psp_lossless']:+.2f}%")
    print(f"Saved {len(records)} rows to {args.output}")
    print("Warm-cache shape-round records:",
          sum(r['warm_cache_rounds'] for r in records.values()), "/",
          sum(r['rounds'] for r in records.values()))


if __name__ == "__main__":
    main()

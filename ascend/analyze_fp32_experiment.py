# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize measured FP32-model / FP16-KV latency and paired suffix quality."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def repetition(tokens):
    grams = [tuple(tokens[i : i + 4]) for i in range(max(0, len(tokens) - 3))]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def summarize(report):
    groups = defaultdict(list)
    for row in report["cases"]:
        if not row.get("warmup", False):
            groups[(row["input_tokens"], row["batch"], row["mode"])].append(row)
    result = []
    for (length, batch, mode), rows in sorted(groups.items()):
        entry = {
            "input_tokens": length,
            "batch": batch,
            "mode": mode,
            "rounds": len(rows),
            "cache_bytes": rows[0]["cache_bytes"],
        }
        reference = groups.get(
            (length, batch, report.get("reference_mode", "fp32_torch")), []
        )
        baseline = {r["round"]: r for r in reference}
        if rows[0].get("quality_only", False):
            scores = [s for row in rows for s in row["scores"]]
            nll = statistics.mean(s["nll"] for s in scores)
            entry.update(
                {
                    "scored_suffix_tokens": len(scores),
                    "mean_nll": nll,
                    "suffix_ppl": math.exp(nll),
                    "cache_finite": all(r.get("cache_finite", False) for r in rows),
                }
            )
            kl = [s["kl"] for s in scores if "kl" in s]
            if kl:
                entry.update(
                    {"mean_sampled_kl": statistics.mean(kl), "kl_samples": len(kl)}
                )
            paired = [(r, baseline[r["round"]]) for r in rows if r["round"] in baseline]
            if paired:
                pairs = [
                    (a, b)
                    for row, ref in paired
                    for a, b in zip(row["scores"], ref["scores"])
                ]
                entry["top1_agreement"] = statistics.mean(
                    a["top1"] == b["top1"] for a, b in pairs
                )
                ref_nll = statistics.mean(b["nll"] for a, b in pairs)
                entry["ppl_relative_change"] = math.expm1(nll - ref_nll)
        else:
            for metric in (
                "prefill_seconds",
                "cache_conversion_seconds",
                "decode_seconds",
                "total_seconds",
            ):
                values = [r[metric] for r in rows if metric in r]
                if values:
                    entry[metric] = {
                        "median": statistics.median(values),
                        "min": min(values),
                        "max": max(values),
                        "values": values,
                    }
            entry["mean_free_generation_repeated_4gram_fraction"] = statistics.mean(
                repetition(tokens) for row in rows for tokens in row["token_ids"]
            )
            for metric in ("decode_seconds", "total_seconds"):
                ratios = [
                    baseline[r["round"]][metric] / r[metric]
                    for r in rows
                    if r["round"] in baseline
                ]
                if ratios:
                    entry[f"paired_{metric}_speedup"] = {
                        "median": statistics.median(ratios),
                        "min": min(ratios),
                        "max": max(ratios),
                    }
        result.append(entry)
    return {"complete": report.get("complete", False), "groups": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries = {
        str(path): summarize(json.loads(path.read_text())) for path in args.inputs
    }
    args.output.write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

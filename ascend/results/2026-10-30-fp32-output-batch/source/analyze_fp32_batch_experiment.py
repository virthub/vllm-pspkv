# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare FP16 KV against both measured FP32 full-model controls."""

import argparse
import json
import statistics
from pathlib import Path

from analyze_fp32_experiment import repetition
from analyze_fp32_output_sweep import distribution


def summarize(report):
    if not report.get("complete"):
        raise ValueError("Cannot publish an incomplete run as final measurements")
    rows = [r for r in report["cases"] if not r.get("warmup")]
    modes = ("fp32_torch", "fp32_cube", "fp16_cube")
    rounds = sorted({r["round"] for r in rows})
    index = {(r["mode"], r["round"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {
        (mode, rnd) for mode in modes for rnd in rounds
    }:
        raise ValueError("Each round must contain both FP32 controls and FP16 KV")
    shapes = {(r["input_tokens"], r["batch"], r["output_tokens"]) for r in rows}
    if len(shapes) != 1 or any(r.get("quality_only") for r in rows):
        raise ValueError("Expected one matching performance configuration")
    length, batch, outputs = next(iter(shapes))
    summaries = {}
    for mode in modes:
        rs = [index[mode, rnd] for rnd in rounds]
        if any(len(tokens) != outputs for r in rs for tokens in r["token_ids"]):
            raise ValueError("Missing output tokens")
        item = {
            "cache_bytes": rs[0]["cache_bytes"],
            "splits": rs[0].get("splits"),
            "mean_repeated_4gram_fraction": statistics.mean(
                repetition(tokens) for r in rs for tokens in r["token_ids"]
            ),
        }
        for metric in (
            "prefill_seconds",
            "cache_conversion_seconds",
            "decode_seconds",
            "total_seconds",
            "decode_tokens_per_second",
            "peak_allocated_bytes",
        ):
            item[metric] = distribution([r[metric] for r in rs])
        item["decode_plus_conversion_seconds"] = distribution(
            [r["decode_seconds"] + r["cache_conversion_seconds"] for r in rs]
        )
        summaries[mode] = item
    comparisons = {}
    for metric in (
        "decode_seconds",
        "decode_plus_conversion_seconds",
        "total_seconds",
    ):
        reference = min(modes[:2], key=lambda mode: summaries[mode][metric]["mean"])
        baseline = summaries[reference][metric]
        quantized = summaries["fp16_cube"][metric]
        comparisons[metric] = {
            "fastest_measured_fp32_mode": reference,
            "mean_latency_reduction": 1 - quantized["mean"] / baseline["mean"],
            "paired_latency_reductions": [
                1 - b / a for a, b in zip(baseline["values"], quantized["values"])
            ],
        }
    generation = []
    for rnd in rounds:
        for control in modes[:2]:
            for seq, (a, b) in enumerate(
                zip(
                    index[control, rnd]["token_ids"],
                    index["fp16_cube", rnd]["token_ids"],
                )
            ):
                generation.append(
                    {
                        "round": rnd,
                        "fp32_mode": control,
                        "sequence": seq,
                        "first_different_output_token_1based": next(
                            (i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y),
                            None,
                        ),
                    }
                )
    return {
        "complete": True,
        "input_tokens_per_sequence": length,
        "batch": batch,
        "output_tokens_per_sequence": outputs,
        "allocated_capacity_per_sequence": (length + outputs + 127) // 128 * 128,
        "rounds": len(rounds),
        "modes": summaries,
        "comparisons_against_fastest_fp32": comparisons,
        "generation_comparisons": generation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {p.name: summarize(json.loads(p.read_text())) for p in args.inputs}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

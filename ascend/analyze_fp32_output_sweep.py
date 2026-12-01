# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare cumulative output-length timings from paired FP32/FP16 KV runs."""

import argparse
import json
import statistics
from pathlib import Path

from analyze_fp32_experiment import repetition


def distribution(values):
    return {
        "mean": statistics.mean(values),
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def summarize(report):
    if not report.get("complete"):
        raise ValueError("Cannot summarize an incomplete run as final measurements")
    rows = [row for row in report["cases"] if not row.get("warmup")]
    reference = report["reference_mode"]
    modes = sorted({row["mode"] for row in rows})
    controls = [mode for mode in modes if mode.startswith("fp32_")]
    candidates = [mode for mode in modes if mode not in controls]
    if reference not in controls or len(candidates) != 1:
        raise ValueError("Expected FP32 controls and one quantized candidate")
    candidate = candidates[0]
    rounds = sorted({row["round"] for row in rows})
    index = {(row["mode"], row["round"]): row for row in rows}
    if len(index) != len(rows) or len(rows) != len(modes) * len(rounds):
        raise ValueError("Each round must have one row per mode")
    shapes = {(row["input_tokens"], row["batch"], row["output_tokens"]) for row in rows}
    if len(shapes) != 1:
        raise ValueError("Input, batch and output capacity must match")
    checkpoints = report["output_checkpoints"]
    for row in rows:
        if [c["output_tokens"] for c in row["decode_checkpoints"]] != checkpoints:
            raise ValueError("Missing cumulative timing checkpoints")
        if any(len(tokens) != row["output_tokens"] for tokens in row["token_ids"]):
            raise ValueError("Generation did not reach its requested length")
    results = []
    for count in checkpoints:
        entry = {"output_tokens": count, "modes": {}}
        for mode in modes:
            mode_rows = [index[mode, rnd] for rnd in rounds]
            timed = [
                next(
                    c for c in row["decode_checkpoints"] if c["output_tokens"] == count
                )
                for row in mode_rows
            ]
            entry["modes"][mode] = {
                "cache_bytes": mode_rows[0]["cache_bytes"],
                "splits": mode_rows[0]["splits"],
                "prefill_seconds": distribution(
                    [row["prefill_seconds"] for row in mode_rows]
                ),
                "decode_seconds": distribution([c["decode_seconds"] for c in timed]),
                "cache_conversion_seconds": distribution(
                    [row["cache_conversion_seconds"] for row in mode_rows]
                ),
                "decode_plus_conversion_seconds": distribution(
                    [
                        c["decode_seconds"] + row["cache_conversion_seconds"]
                        for c, row in zip(timed, mode_rows)
                    ]
                ),
                "total_seconds": distribution([c["total_seconds"] for c in timed]),
                "mean_repeated_4gram_fraction": statistics.mean(
                    repetition(tokens[:count])
                    for row in mode_rows
                    for tokens in row["token_ids"]
                ),
            }
        b = entry["modes"][candidate]
        for metric in (
            "decode_seconds",
            "decode_plus_conversion_seconds",
            "total_seconds",
        ):
            fastest = min(
                controls, key=lambda mode: entry["modes"][mode][metric]["mean"]
            )
            a = entry["modes"][fastest]
            entry[f"{metric}_reference_mode"] = fastest
            entry[f"{metric}_mean_latency_reduction"] = (
                1 - b[metric]["mean"] / a[metric]["mean"]
            )
            entry[f"{metric}_paired_latency_reductions"] = [
                1 - bv / av for av, bv in zip(a[metric]["values"], b[metric]["values"])
            ]
        entry["generated_prefix_equal_each_round"] = [
            all(
                a_tokens[:count] == b_tokens[:count]
                for control in controls
                for a_tokens, b_tokens in zip(
                    index[control, rnd]["token_ids"],
                    index[candidate, rnd]["token_ids"],
                )
            )
            for rnd in rounds
        ]
        results.append(entry)
    divergences = []
    for rnd in rounds:
        for control in controls:
            for seq, (a, b) in enumerate(
                zip(
                    index[control, rnd]["token_ids"], index[candidate, rnd]["token_ids"]
                )
            ):
                divergences.append(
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
    length, batch, outputs = next(iter(shapes))
    split_values = {r["splits"] for r in rows}
    return {
        "complete": True,
        "input_tokens": length,
        "batch": batch,
        "max_output_tokens": outputs,
        "allocated_capacity_tokens": (length + outputs + 127) // 128 * 128,
        "splits": next(iter(split_values)) if len(split_values) == 1 else None,
        "mode_splits": {mode: index[mode, rounds[0]]["splits"] for mode in modes},
        "rounds": len(rounds),
        "reference_mode": reference,
        "fp32_control_modes": controls,
        "candidate_mode": candidate,
        "timing_scope": "cumulative prefixes of equal-capacity long generations",
        "independent_prefill_per_mode_and_round": True,
        "results": results,
        "token_divergences": divergences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

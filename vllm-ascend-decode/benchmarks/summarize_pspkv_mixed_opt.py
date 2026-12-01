# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare archived/current kernels and unmodified native model controls."""

import argparse
import json
import math
from pathlib import Path

from pspkv_benchmark_validity import comparison_validity
from summarize_pspkv_mixed_cube import reduction, table


def summarize(directory):
    sections = ["Times are milliseconds. Positive reduction means lower latency."]
    for path in sorted(directory.glob("kernel-*.json")):
        data = json.loads(path.read_text())
        rows = []
        for record in data["records"]:
            baseline = record["ms"]["selected_int8_pair_qk_pv"]
            for mode, elapsed in record["ms"].items():
                if not mode.startswith(("same_cube_fp16", "selected_int8_pair_qk_pv")):
                    continue
                suffix = mode.removeprefix("selected_int8_pair_qk_pv")
                matched = record["ms"].get("same_cube_fp16" + suffix)
                audit = record["diagnostics"][mode]
                rows.append(
                    [
                        record["batch"],
                        record["input_tokens"],
                        mode,
                        f"{elapsed:.4f}",
                        reduction(baseline, elapsed),
                        reduction(matched, elapsed) if matched else "n/a",
                        audit["int8_qk_tiles"],
                        audit["int8_pv_tiles"],
                        audit.get("query_certificate_tiles", 0),
                        audit.get("probability_certificate_tiles", 0),
                    ]
                )
        sections.extend(
            [
                path.name,
                table(
                    [
                        "B",
                        "Input",
                        "Mode",
                        "ms",
                        "vs same-library pair",
                        "vs matched FP16",
                        "INT8 QK",
                        "INT8 PV",
                        "Q certificates",
                        "P certificates",
                    ],
                    rows,
                ),
            ]
        )
    groups = {}
    for path in sorted(directory.glob("model-*.json")):
        record = json.loads(path.read_text())
        key = (record["model"], record["batch"], record["input_tokens"], record["output_tokens"], record["prompt_kind"])
        variant = record.get("variant") or ("native" if record.get("engine") == "native" else path.stem)
        group = groups.setdefault(key, {})
        if variant in group:
            raise ValueError(f"Duplicate model variant: {path}")
        group[variant] = record
    for key, modes in sorted(groups.items()):
        reference = modes.get("native")
        if reference is None:
            raise ValueError(f"Missing native control: {key}")
        rows = []
        for variant, record in modes.items():
            expected_engine = (
                "native"
                if variant == "native"
                else "cube_fp16"
                if variant in ("previous_fp16", "optimized_fp16")
                else "cube_int8_pair_pv"
                if variant in ("previous_int8", "optimized_int8")
                else None
            )
            if expected_engine is not None and record["engine"] != expected_engine:
                raise ValueError(f"Variant/engine mismatch in {variant}")
            for field in (
                "prompt_sha256",
                "graph",
                "kv_bytes",
                "max_num_batched_tokens",
                "splits",
                "kv_nmse",
                "q_nmse",
                "p_nmse",
                "source_sha256",
            ):
                if record[field] != reference[field]:
                    raise ValueError(f"Inconsistent {field} in {variant}: {key}")
            if record["engine"] == "cube_fp16" and record["kv_policy"] != "fp16":
                raise ValueError(f"FP16 control must explicitly use FP16 KV: {variant}")
            if record.get("host_decode_counts_before") != record.get("host_decode_counts_after") and record["graph"]:
                raise ValueError(f"Graph executed eager decode: {variant}")
            for worker in record.get("cache_audit", []):
                for audit in worker:
                    if audit.get("status_nonzero") or audit.get("budget_violation"):
                        raise ValueError(f"Device error in {variant}")
            metrics = record["summary_median"]
            if any(not math.isfinite(value) or value <= 0 for value in metrics.values()):
                raise ValueError(f"Invalid latency in {variant}")
            fp16_variant = "optimized_fp16" if variant.startswith("optimized") else "previous_fp16"
            fp16_record = modes.get(fp16_variant) if variant != "native" else None
            if fp16_record:
                for field in ("cube_optimization", "library_sha256"):
                    if record[field] != fp16_record[field]:
                        raise ValueError(f"Inconsistent matched FP16 {field} in {variant}")
            matched = fp16_record.get("summary_median") if fp16_record else None
            validity = comparison_validity(record)
            reference_validity = comparison_validity(reference)
            eligible = validity["eligible_for_speedup"] and reference_validity["eligible_for_speedup"]
            matched_eligible = eligible and fp16_record and comparison_validity(fp16_record)["eligible_for_speedup"]
            quant = validity["quantization"]
            equal = [a["tokens"] == b["tokens"] for a, b in zip(record["records"], reference["records"], strict=True)]
            rows.append(
                [
                    variant,
                    *[
                        f"{metrics[field] * 1000:.3f}"
                        for field in ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
                    ],
                    reduction(reference["summary_median"]["total_seconds"], metrics["total_seconds"])
                    if eligible
                    else "n/a",
                    reduction(matched["decode_seconds"], metrics["decode_seconds"]) if matched_eligible else "n/a",
                    f"{sum(equal)}/{len(equal)}",
                    quant["status"],
                    f"{quant['int8_page_fraction']:.1%}" if quant["int8_page_fraction"] is not None else "n/a",
                    quant["int8_qk_tiles"],
                    quant["int8_pv_tiles"],
                    "verified" if not validity["issues"] else ", ".join(validity["issues"]),
                ]
            )
        sections.extend(
            [
                str(key),
                table(
                    [
                        "Variant",
                        "TTFT",
                        "Prefill barrier",
                        "Decode suffix",
                        "Total",
                        "Total vs native",
                        "Decode vs same-version FP16",
                        "Token equal rounds",
                        "Actual path",
                        "INT8 page fraction",
                        "INT8 QK",
                        "INT8 PV",
                        "Comparison validity",
                    ],
                    rows,
                ),
            ]
        )
    sections.append(
        "Prefill is an all-first-token barrier, not a pure device prefill timer. "
        "Path counts describe the last active decode batch. Queued, unverified or all-FP16 "
        "fallback rows retain their timings but have no quantization speedup claim."
    )
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = summarize(args.directory)
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()

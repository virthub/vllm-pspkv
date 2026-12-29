# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare packed V with the previous layout and both native FP16 controls."""

import argparse
import json
import statistics
from pathlib import Path

from pspkv_benchmark_validity import comparison_validity

BASE = "group4_q_publish_row_bounds"
VARIANTS = ("native", "native_fused", "int8_nd", "int8_packed_v")
METRICS = ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
PRESETS = dict(native="none", native_fused="none", int8_nd=BASE, int8_packed_v=f"{BASE}_packed_v")


def reduction(baseline, candidate):
    return 100 * (baseline - candidate) / baseline


def compare_models(directory, batch, split, order, library_sha256):
    reports = {}
    for variant in VARIANTS:
        path = directory / f"{order}-{variant}-b{batch}.json"
        report = json.loads(path.read_text())
        if not comparison_validity(report)["eligible_for_speedup"]:
            raise ValueError(f"Ineligible benchmark result in {path.name}")
        if (report["batch"], report["input_tokens"], report["output_tokens"], report["splits"]) != (
            batch,
            32768,
            32,
            split,
        ):
            raise ValueError(f"Mismatched workload in {path.name}")
        mixed = variant.startswith("int8_")
        if (
            report["variant"] != variant
            or not report["graph"]
            or report["cube_optimization"] != PRESETS[variant]
            or report["library_sha256"] != (library_sha256 if mixed else None)
            or report["engine"] != ("cube_int8_pair_pv" if mixed else "native")
        ):
            raise ValueError(f"Mismatched execution path in {path.name}")
        if variant != "native" and not report.get("prefill_qk_launches", {}).get(str(batch * 32768)):
            raise ValueError(f"Missing fused prefill evidence in {path.name}")
        if mixed and not all(
            layer["packed_value"] == (variant == "int8_packed_v")
            for worker in report["cache_audit"]
            for layer in worker
        ):
            raise ValueError(f"Mismatched cache layout in {path.name}")
        reports[variant] = report

    for name in ("model", "kv_bytes", "prompt_sha256", "kv_nmse", "q_nmse", "p_nmse"):
        if len({report[name] for report in reports.values()}) != 1:
            raise ValueError(f"Mismatched {name} in B{batch}/{order}")

    def tokens(variant):
        return [row["tokens"] for row in reports[variant]["records"]]

    if tokens("int8_packed_v") != tokens("int8_nd"):
        raise ValueError(f"Packed V changed greedy tokens in B{batch}/{order}")
    medians = {
        variant: {name: statistics.median(row[name] for row in report["records"]) for name in METRICS}
        for variant, report in reports.items()
    }
    comparisons = (
        ("native_fused", "native"),
        ("int8_nd", "native_fused"),
        ("int8_packed_v", "int8_nd"),
        ("int8_packed_v", "native_fused"),
        ("int8_packed_v", "native"),
    )
    return dict(
        batch=batch,
        splits=split,
        order=order,
        medians_seconds=medians,
        reduction_pct={
            f"{candidate}_vs_{baseline}": {
                name: reduction(medians[baseline][name], medians[candidate][name]) for name in METRICS
            }
            for candidate, baseline in comparisons
        },
        tokens_equal_nd=True,
        tokens_equal_native_fused=tokens("int8_packed_v") == tokens("native_fused"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    verified = json.loads((directory / "verify-packed-v.json").read_text())
    if not verified["passed"] or not verified["cases"]:
        raise ValueError("Device verification must pass before comparing performance")
    digest = verified["library_sha256"]
    kernels = []
    for batch in (1, 8):
        kernel = json.loads((directory / f"kernel-b{batch}.json").read_text())
        row = kernel["records"][0]
        if kernel["library_sha256"] != digest or row["batch"] != batch:
            raise ValueError(f"Mismatched B{batch} kernel result")
        layout_control = f"selected_int8_pair_qk_pv_{BASE}"
        kernel_ms = {
            name: row["ms"][label]
            for name, label in (
                ("nd", layout_control),
                ("packed_v", f"{layout_control}_packed_v"),
                ("stock_fia_fp16", "stock_fia_fp16"),
            )
        }
        writer_ms = {name: statistics.median(samples) for name, samples in row["direct_writer_samples_ms"].items()}
        kernels.append(
            dict(
                batch=batch,
                attention_only_ms=kernel_ms,
                writer_only_ms=writer_ms,
                attention_reduction_pct=reduction(kernel_ms["nd"], kernel_ms["packed_v"]),
                writer_added_ms=writer_ms["packed_v"] - writer_ms["nd"],
            )
        )
    models = [
        compare_models(directory, batch, split, order, digest)
        for batch, split in ((1, 5), (8, 8))
        for order in ("forward", "reverse")
    ]
    output = json.dumps(dict(library_sha256=digest, synthetic_kernels=kernels, models=models), indent=2) + "\n"
    (directory / "packed-v-summary.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()

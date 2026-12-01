# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Print the ablation and both native controls; do not mix different runs."""

import argparse
import csv
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    optimization = json.loads((root / "ablation/optimization.json").read_text())
    controls = {name: json.loads((root / name / "models.json").read_text()) for name in ("fp16-before", "fp16-after")}
    fastest_name = min(controls, key=lambda name: controls[name]["summary_mean"]["stock_fp16"]["total_seconds"])
    reference = controls[fastest_name]["summary_mean"]["stock_fp16"]
    groups = {name: data["records"] for name, data in controls.items()}
    groups.update(
        {
            name: [r for r in optimization["records"] if r["mode"] == name]
            for name in ("fia", "original", "dispatch", "fused_write")
        }
    )
    rows = []
    for name, records in groups.items():
        metrics = {
            metric: statistics.mean(r[metric] for r in records)
            for metric in ("prefill_seconds", "decode_seconds", "total_seconds")
        }
        rows.append(
            dict(
                mode=name,
                **{name: value * 1000 for name, value in metrics.items()},
                reduction_vs_native_pct=100 * (1 - metrics["total_seconds"] / reference["total_seconds"]),
                total_stdev_ms=statistics.stdev(r["total_seconds"] * 1000 for r in records),
            )
        )
    lines = [
        "| Mode | Prefill / TTFT ms | Decode ms | Total ms | vs faster native control |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {row['prefill_seconds']:.2f} | {row['decode_seconds']:.2f} | "
            f"{row['total_seconds']:.2f} | {row['reduction_vs_native_pct']:+.2f}% |"
        )
    table = "\n".join(lines)
    print(table, flush=True)
    print(f"Native reference: {fastest_name}; each row is a four-round mean; all modes eager.", flush=True)
    print("All INT8 variants token-equal:", optimization["all_tokens_equal_to_fia"], flush=True)
    print(
        "The unchanged 1.7B INT8 calibration still causes repeated generation; speed does not resolve quality.",
        flush=True,
    )
    (root / "comparison.md").write_text(table + "\n")
    (root / "comparison.json").write_text(json.dumps(dict(rows=rows, native_reference=fastest_name), indent=2) + "\n")
    with (root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

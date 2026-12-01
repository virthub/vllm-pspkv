# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Validate complete runs and print baseline/INT8 full-model timing tables."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def summarize(path):
    report = json.loads(Path(path).read_text())
    if not report.get("complete"):
        raise ValueError("Incomplete experiment")
    models = [m["path"] for m in report["models"]]
    modes = report["arguments"]["modes"]
    if "baseline" not in modes:
        raise ValueError("Baseline is required")
    expected = {
        (model, mode, r)
        for model in models
        for mode in modes
        for r in range(report["arguments"]["rounds"])
    }
    index = {}
    for row in report["cases"]:
        key = (row["model"], row["mode"], row["round"])
        if key in index:
            raise ValueError("Duplicate measurement")
        index[key] = row
        if any(
            row[k + "_tokens" if k in ("input", "output") else k] != value
            for k, value in (
                ("input", report["arguments"]["input"]),
                ("output", report["arguments"]["outputs"]),
                ("batch", report["arguments"]["batch"]),
            )
        ):
            raise ValueError("Request shapes differ")
        for metric in (
            "prefill_seconds",
            "ttft_seconds",
            "decode_seconds",
            "total_seconds",
        ):
            if not math.isfinite(row[metric]) or row[metric] < 0:
                raise ValueError("Invalid timing")
        if (
            abs(row["total_seconds"] - row["ttft_seconds"] - row["decode_seconds"])
            > 1e-6
        ):
            raise ValueError("Stage accounting mismatch")
        if row["prefill_seconds"] > row["ttft_seconds"]:
            raise ValueError("TTFT excludes prefill")
        if len(row["token_ids"]) != report["arguments"]["batch"] or any(
            len(seq) != report["arguments"]["outputs"] for seq in row["token_ids"]
        ):
            raise ValueError("Incomplete generation")
    if set(index) != expected:
        raise ValueError("Missing planned measurements")
    result = dict(
        models={},
        shape={k: report["arguments"][k] for k in ("input", "outputs", "batch")},
    )
    metrics = ("prefill_seconds", "ttft_seconds", "decode_seconds", "total_seconds")
    for model in models:
        data = result["models"][model] = {}
        for mode in sorted(modes, key=lambda name: name != "baseline"):
            rows = [index[model, mode, r] for r in range(report["arguments"]["rounds"])]
            stats = {m: statistics.mean(row[m] for row in rows) for m in metrics}
            stats["stdev_seconds"] = {
                m: statistics.stdev(row[m] for row in rows) if len(rows) > 1 else 0
                for m in metrics
            }
            stats["kv_payload_bytes"] = rows[0]["kv_payload_bytes"]
            stats["metadata_bytes"] = rows[0]["metadata_bytes"]
            data[mode] = stats
            if mode != "baseline":
                pairs = [
                    (index[model, "baseline", r]["token_ids"], rows[r]["token_ids"])
                    for r in range(len(rows))
                ]
                stats["all_tokens_equal_rounds"] = [a == b for a, b in pairs]
                stats["token_match_fraction"] = sum(
                    x == y
                    for a, b in pairs
                    for aa, bb in zip(a, b)
                    for x, y in zip(aa, bb)
                ) / sum(len(aa) for a, b in pairs for aa in a)
                stats["latency_reduction_percent"] = {
                    m: 100 * (1 - stats[m] / data["baseline"][m]) for m in metrics
                }
                if (
                    stats["kv_payload_bytes"] * 2
                    != data["baseline"]["kv_payload_bytes"]
                ):
                    raise ValueError("INT8 KV payload is not half of FP16")
    for row in report.get("quality", []):
        if not row["corpus_nll"] or not all(
            math.isfinite(x) for x in row["corpus_nll"]
        ):
            raise ValueError("Invalid quality measurement")
        result["models"][row["model"]][row["mode"]]["corpus_mean_nll"] = (
            statistics.mean(row["corpus_nll"])
        )
    output = Path(path).parent
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    headers = ["model", "phase", *modes]
    rows = []
    for model, data in result["models"].items():
        for metric in metrics:
            rows.append(
                [
                    Path(model).name,
                    metric.replace("_seconds", ""),
                    *[f"{data[mode][metric] * 1000:.3f}" for mode in modes],
                ]
            )
    widths = [
        max(len(str(row[i])) for row in [headers, *rows]) for i in range(len(headers))
    ]
    print("\nFP16 MODEL; KV CACHE COMPARISON. Times: ms.", flush=True)
    print(
        "Shape:",
        result["shape"],
        "; loading excluded; conversions/writes included.",
        flush=True,
    )
    for row in [headers, *rows]:
        print(
            " | ".join(str(x).ljust(width) for x, width in zip(row, widths)), flush=True
        )
    print(
        "Decode excludes first token; total = TTFT + decode. "
        "KV payload excludes metadata."
    )
    print(
        "int8_fused: vendor KV-antiquant attention; "
        "int8_cube: two native INT8 matmuls, unfused."
    )
    with (output / "comparison.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    summarize(parser.parse_args().path)

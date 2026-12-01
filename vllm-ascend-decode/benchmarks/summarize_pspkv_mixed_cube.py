# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Print auditable tables from one isolated mixed-Cube benchmark directory."""

import argparse
import json
from pathlib import Path


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    )


def reduction(reference, candidate):
    return f"{100 * (1 - candidate / reference):+.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kernel-pattern", default="final-mixed-kernel-g*.json")
    parser.add_argument("--model-pattern", default="final-model-*.json")
    args = parser.parse_args()
    sections = [
        "Times are milliseconds. Positive reduction means lower latency; medians of measured rounds.",
        "Matched custom FP16 controls isolate quantization cost. Stock controls measure the complete attention path. "
        "TTFT is the first request's CPU-visible token; prefill is the all-first-token barrier. "
        "Separate medians of phases need not sum to the total median.",
    ]
    for path in sorted(args.directory.glob("matched-cube-g*.json")):
        rows = []
        for row in json.loads(path.read_text())["performance"]:
            times = row["ms"]
            fp16, int8 = times["cube_fp16_graph"], times["cube_graph"]
            rows.append([row["batch"], row["context"], f"{fp16:.4f}", f"{int8:.4f}", reduction(fp16, int8)])
        sections.extend(
            [
                path.name + " (old Cube; FP16 math in both paths)",
                table(["B", "Input", "FP16 KV", "INT8 KV", "Reduction"], rows),
            ]
        )
    for path in sorted(args.directory.glob(args.kernel_pattern)):
        rows, compute_rows = [], []
        records = json.loads(path.read_text())["records"]
        if not records:
            raise ValueError(f"Empty kernel records: {path}")
        for row in records:
            times, stats = row["ms"], row["cache_statistics"]
            if row.get("int8_pair"):
                candidate = "selected_int8_pair_qk_pv" if row.get("int8_pv") else "selected_int8_pair_qk"
            else:
                candidate = "selected_int8_native_qk_pv" if row.get("int8_pv") else "selected_int8_native_qk"
            fp16, native = times["same_cube_fp16"], times[candidate]
            rows.append(
                [
                    row["batch"],
                    row["input_tokens"],
                    f"{fp16:.4f}",
                    f"{times['selected_int8_fp16_math']:.4f}",
                    f"{native:.4f}",
                    f"{times['stock_fia_fp16']:.4f}",
                    reduction(fp16, native),
                    reduction(times["selected_int8_fp16_math"], native),
                    stats["int8_page_heads"],
                    row["diagnostics"][candidate]["int8_qk_tiles"],
                    row["diagnostics"][candidate].get("int8_pv_tiles", 0),
                ]
            )
            if row.get("int8_pair"):
                compute_rows.append(
                    [
                        row["batch"],
                        row["input_tokens"],
                        *[
                            f"{times[name]:.4f}" if name in times else "n/a"
                            for name in (
                                "selected_int8_native_qk",
                                "selected_int8_native_qk_pv",
                                "selected_int8_pair_qk",
                                "selected_int8_pair_qk_pv",
                            )
                        ],
                    ]
                )
        sections.extend(
            [
                path.name
                + (
                    " (attention only; synthetic page mixture)"
                    if records[0]["synthetic_mixture"]
                    else " (attention only; Gaussian K/V)"
                ),
                table(
                    [
                        "B",
                        "Input",
                        "FP16 Cube",
                        "Selected / FP16 QK",
                        "Selected / INT8 QK(+PV), paired if enabled",
                        "Stock FP16",
                        "vs FP16 Cube",
                        "vs FP16 QK",
                        "INT8 pages/heads",
                        "INT8 QK tiles",
                        "INT8 PV tiles",
                    ],
                    rows,
                ),
            ]
        )
        if compute_rows:
            sections.append(
                table(["B", "Input", "Single QK", "Single QK+PV", "Paired QK", "Paired QK+PV"], compute_rows)
            )
    models = {}
    for path in sorted(args.directory.glob(args.model_pattern)):
        row = json.loads(path.read_text())
        key = (row["model"], row["input_tokens"], row["batch"], row["prompt_kind"], row["output_tokens"])
        mode = (
            "native"
            if row["engine"] == "native"
            else "cube_plain_fp16"
            if row["kv_policy"] == "fp16"
            else row["engine"]
        )
        group = models.setdefault(key, {})
        if mode in group:
            raise ValueError(f"Duplicate model configuration: {path}")
        group[mode] = row
    for key, modes in sorted(models.items()):
        if "native" not in modes:
            raise ValueError(f"Missing native control for {key}")
        reference = modes["native"]
        rows, audit_rows = [], []
        for mode, result in modes.items():
            for name in ("prompt_sha256", "graph", "kv_bytes", "max_num_batched_tokens"):
                if result[name] != reference[name]:
                    raise ValueError(f"Inconsistent {name} for {key}")
            metrics = result["summary_median"]
            same = modes.get("cube_plain_fp16", {}).get("summary_median")
            rows.append(
                [
                    mode,
                    *[
                        f"{metrics[name] * 1000:.3f}"
                        for name in ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
                    ],
                    reduction(reference["summary_median"]["decode_seconds"], metrics["decode_seconds"]),
                    reduction(reference["summary_median"]["total_seconds"], metrics["total_seconds"]),
                    reduction(same["decode_seconds"], metrics["decode_seconds"]) if same else "n/a",
                ]
            )
            audits = [layer for worker in result["cache_audit"] for layer in worker]
            equals = [r["tokens"] == c["tokens"] for r, c in zip(result["records"], reference["records"], strict=True)]
            if mode == "native":
                audit_rows.append([mode, *["n/a"] * 5, "control", "n/a"])
                continue
            audit_rows.append(
                [
                    mode,
                    sum(a["fp16_page_heads"] for a in audits),
                    sum(a["int8_page_heads"] for a in audits),
                    sum(a["int8_qk_tiles"] for a in audits),
                    sum(a["query_fallback_tiles"] for a in audits),
                    sum(a.get("int8_pv_tiles", 0) for a in audits),
                    f"{sum(equals)}/{len(equals)}",
                    result["host_decode_counts_before"] == result["host_decode_counts_after"],
                ]
            )
        sections.extend(
            [
                str(key),
                table(
                    [
                        "Mode",
                        "TTFT",
                        "Prefill barrier",
                        "Decode suffix",
                        "Total",
                        "Decode vs native",
                        "Total vs native",
                        "Decode vs FP16 Cube",
                    ],
                    rows,
                ),
                "Last active decode audit; token equality compares all requests in each round.",
                table(
                    [
                        "Mode",
                        "FP16 page-heads",
                        "INT8 page-heads",
                        "INT8 QK tiles",
                        "Q fallbacks",
                        "INT8 PV tiles",
                        "Token-equal rounds",
                        "No eager decode",
                    ],
                    audit_rows,
                ),
            ]
        )
    text = "\n\n".join(sections) + "\n"
    print(text)
    if args.output:
        args.output.write_text(text)


if __name__ == "__main__":
    main()

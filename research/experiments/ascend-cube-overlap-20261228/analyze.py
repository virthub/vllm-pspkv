# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize paired 910B3 kernel profiles and complete model requests."""

import argparse
import csv
import json
import statistics
from pathlib import Path

FIA = "stock_fia_fp16"
PSPKV = "selected_int8_pair_qk_pv_"
BASELINE = "group4_q_publish_row_bounds_q_batch"
ACTIVITY = {
    "cube_mac_percent": ("aic_mac_ratio", "aicore_time(us)"),
    "vector_percent": ("aiv_vec_ratio", "aiv_time(us)"),
    "cube_mte2_percent": ("aic_mte2_ratio", "aicore_time(us)"),
}
ACTIVITY_TIME = (
    "aicore_time(us)",
    "aic_mac_time(us)",
    "aiv_vec_time(us)",
    "aic_mte2_time(us)",
)
MODEL_METRICS = ("prefill_seconds", "decode_seconds", "total_seconds")


def load(path):
    return json.loads(path.read_text())


def producer_samples(path, label):
    csv_paths = list(path.rglob("kernel_details.csv"))
    if len(csv_paths) != 1:
        raise ValueError(f"Expected one kernel_details.csv in {path}")
    kernel_names = (
        ("fusedinferattentionscore", "flashattentionscore")
        if label == FIA
        else ("mixedquadcube", "mixedgroupedcube")
    )
    with csv_paths[0].open(newline="", encoding="utf-8-sig") as stream:
        samples = [
            row
            for row in csv.DictReader(stream)
            if any(name in row["Name"].lower() for name in kernel_names)
        ]
    if len(samples) != 3:
        raise ValueError(f"Expected three producer samples at {path}")
    return samples


def summarize_kernels(folder, batch):
    graph = load(folder / f"b{batch}-pmu.json")["records"][0]
    traces = folder / "pmu" / f"b{batch}-ctx32768"
    rows = {}
    for path in sorted(traces.iterdir()):
        label = path.name
        if label != FIA and not label.startswith(PSPKV):
            raise ValueError(f"Unexpected kernel directory {path}")
        samples = producer_samples(path, label)
        utilization = {}
        for name, (column, domain) in ACTIVITY.items():
            values = [
                float(row[column])
                for row in samples
                if row[column].strip() not in ("", "N/A", "--")
                and row[domain].strip() not in ("", "N/A", "--")
                and float(row[domain]) > 0
            ]
            if not values:
                raise ValueError(f"Incomplete PMU samples for {column} at {path}")
            utilization[name] = 100 * statistics.median(values)
        device_us = [float(row["Duration(us)"]) for row in samples]
        stage = FIA if label == FIA else label.removeprefix(PSPKV)
        rows[stage] = {
            "producer_median_us": statistics.median(device_us),
            "producer_samples_us": device_us,
            "graph_attention_median_us": graph["ms"][label] * 1000,
            "graph_attention_samples_us": [
                x * 1000 for x in graph["samples_ms"][label]
            ],
            "activity_median_us": {
                name: statistics.median(float(row[name]) for row in samples)
                for name in ACTIVITY_TIME
            },
            **utilization,
        }
    if FIA not in rows or BASELINE not in rows:
        raise ValueError(f"Missing same-round controls at {traces}")
    baseline = rows[BASELINE]
    for row in rows.values():
        row["graph_reduction_vs_pspkv_percent"] = 100 * (
            1 - row["graph_attention_median_us"] / baseline["graph_attention_median_us"]
        )
        row["activity_change_vs_pspkv_pp"] = {
            name: row[name] - baseline[name] for name in ACTIVITY
        }
    return rows


def summarize_actors(path):
    stages = {
        "aic": (
            "wait_q_and_score_buffer",
            "wait_p_and_query_protocol",
            "qk_path_and_prefetch",
        ),
        "aiv0": ("score_restore", "softmax_p_prepare", "pv_restore_accumulate"),
        "aiv1": ("query_prepare",),
    }
    output = {}
    for label, data in load(path)["records"][0]["stage_profiles"].items():
        output[label.removeprefix(PSPKV).removesuffix("_trace")] = {
            role: {
                stage: statistics.median(
                    row["stages"][stage]["total_us"]
                    for row in data["records"]
                    if row["role"] == role
                )
                for stage in names
            }
            for role, names in stages.items()
        }
    return output


def summarize_model(folder, batch, tokens, selected):
    labels = ("native_stock", "native_fused", "psp_before", "psp_after")
    runs = {
        label: load(folder / f"b{batch}-{label}-o{tokens}.json") for label in labels
    }
    refs = runs["native_fused"]
    for label, run in runs.items():
        if not run["validation"]["eligible_for_speedup"]:
            raise ValueError(f"Ineligible benchmark {label}, B{batch}, {tokens} output")
        if (
            run["batch"],
            run["input_tokens"],
            run["output_tokens"],
            run["splits"],
            run["kv_bytes"],
            run["prompt_sha256"],
            run["graph"],
        ) != (
            batch,
            32768,
            tokens,
            {1: 5, 8: 8}[batch],
            refs["kv_bytes"],
            refs["prompt_sha256"],
            True,
        ):
            raise ValueError(f"Mismatched workload {label}, B{batch}, {tokens} output")
        if label == "native_stock":
            if run.get("prefill_qk"):
                raise ValueError("The stock comparison has fused prefill")
        elif run.get("prefill_qk") != "fused_tile4":
            raise ValueError(f"{label} is missing matched prefill fusion")
        if label.startswith("psp_"):
            preset = BASELINE if label == "psp_before" else selected
            if (
                run["cube_optimization"],
                run["kv_policy"],
                run["prefill_writer"],
                run["decode_writer"],
                run["kv_nmse"],
                run["q_nmse"],
                run["p_nmse"],
            ) != (preset, "adaptive", "direct", "fused", 5e-5, 1e-4, 1e-4):
                raise ValueError(
                    f"{label} changed the expected precision or cache writer"
                )
            if run["host_decode_counts_before"] != run["host_decode_counts_after"]:
                raise ValueError(f"{label} used an eager decode fallback")

    generated = {
        label: [row["tokens"] for row in run["records"]] for label, run in runs.items()
    }
    if any(
        len(sets) != 3 or any(len(seq) != tokens for group in sets for seq in group)
        for sets in generated.values()
    ):
        raise ValueError(
            "Expected three measured rounds and complete output on each request"
        )
    reference = generated["native_fused"][0]
    variants = {
        label: {
            "all_outputs_match_native": all(
                group == reference for group in generated[label]
            ),
            "all_outputs_match_pspkv_before": all(
                group == generated["psp_before"][0] for group in generated[label]
            ),
            "seconds": run["summary_median"],
            "samples_seconds": {
                name: [row[name] for row in run["records"]] for name in MODEL_METRICS
            },
        }
        for label, run in runs.items()
    }
    selected_seconds = runs["psp_after"]["summary_median"]
    comparisons = {}
    for label in labels[:-1]:
        before = runs[label]["summary_median"]
        comparisons[label] = {
            name: {
                "seconds_saved": before[name] - selected_seconds[name],
                "percent_reduction": 100 * (1 - selected_seconds[name] / before[name]),
            }
            for name in MODEL_METRICS
        }
    return {"variants": variants, "psp_after_relative_to": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--selected-b1", required=True)
    parser.add_argument("--selected-b8", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profiles, models, actors = {}, {}, {}
    selected = {1: args.selected_b1, 8: args.selected_b8}
    for batch in (1, 8):
        profiles[batch] = {
            name: summarize_kernels(args.results / name, batch)
            for name in ("kernel", "p-publish")
        }
        actors[batch] = {
            name: summarize_actors(args.results / name / f"traces-b{batch}.json")
            for name in ("kernel", "p-publish")
        }
        models[batch] = {
            tokens: summarize_model(
                args.results / "model", batch, tokens, selected[batch]
            )
            for tokens in (32, 128, 512)
        }
    result = {
        "selected": selected,
        "kernels": profiles,
        "actors": actors,
        "model": models,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

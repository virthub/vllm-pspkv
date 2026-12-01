# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize phase ranges without adding their nested model-forward parent."""

import argparse
import csv
import json
import statistics
from pathlib import Path


def analyze(folder):
    reports = [json.loads(p.read_text()) for p in sorted(folder.glob("rank-*.json"))]
    if not reports or any(not r["complete"] for r in reports):
        raise ValueError("Incomplete run")
    world = reports[0]["world_size"]
    if {r["rank"] for r in reports} != set(range(world)):
        raise ValueError("Missing ranks")
    grouped = {}
    for report in reports:
        for row in report["cases"]:
            grouped.setdefault((row["mode"], row["round"]), []).append(row)
    result = {
        "name": folder.name,
        "model": reports[0]["model"],
        "shape": [reports[0]["arguments"][k] for k in ("input", "outputs", "batch")],
        "profile": reports[0]["arguments"]["profile"],
        "level": reports[0]["arguments"].get("profile_level", "all"),
        "modes": {},
    }
    for mode in ("fp32", "fp16"):
        selected = []
        rank_rows = []
        for (precision, _), peers in grouped.items():
            if precision != mode:
                continue
            if len(peers) != world or any(
                p["token_ids"] != peers[0]["token_ids"] for p in peers
            ):
                raise ValueError("Incomplete or inconsistent peers")
            selected.append(max(peers, key=lambda r: r["total_seconds"]))
            rank_rows.extend(peers)
        if not selected:
            raise ValueError("Missing precision")
        data = result["modes"][mode] = {}
        data["timing_ms"] = {
            k: statistics.mean(r[k] for r in selected) * 1000
            for k in (
                "ttft_seconds",
                "prefill_seconds",
                "decode_seconds",
                "total_seconds",
            )
        }
        data["component_scope"] = (
            "mean across all ranks and rounds; not a critical-path sum"
        )
        data["phases"] = {}
        selected = rank_rows
        for phase, timer in (("prefill", "ttft_seconds"), ("decode", "decode_seconds")):
            wall = statistics.mean(r[timer] for r in selected) * 1000
            keys = sorted(
                {
                    k
                    for r in selected
                    for k in r["profile_ms"]
                    if k.startswith(phase + ".") and not k.endswith(".model_forward")
                }
            )
            components = []
            for key in keys:
                measured = statistics.mean(
                    r["profile_ms"].get(key, 0) for r in selected
                )
                estimates = []
                for r in selected:
                    count = r.get("profile_counts", {}).get(key, 0)
                    opportunities = r.get("profile_opportunities", {}).get(key, count)
                    estimates.append(
                        r["profile_ms"].get(key, 0) * opportunities / count
                        if count
                        else 0
                    )
                estimate = statistics.mean(estimates)
                components.append(
                    {
                        "component": key.split(".", 1)[1],
                        "measured_ms": measured,
                        "estimated_ms": estimate,
                        "percent_of_phase": 100 * estimate / wall,
                        "counts": [
                            r.get("profile_counts", {}).get(key, 0) for r in selected
                        ],
                    }
                )
            if result["profile"] and result["level"] in {"all", "sampled"}:
                residual = wall - sum(c["estimated_ms"] for c in components)
                if result["level"] == "all" and residual < -max(1.0, wall * 0.01):
                    raise ValueError("Overlapping component ranges exceed phase")
                components.append(
                    {
                        "component": "other_host_rope_layout_sync",
                        "measured_ms": residual,
                        "estimated_ms": residual,
                        "percent_of_phase": 100 * residual / wall,
                    }
                )
            comm = sum(
                c["estimated_ms"]
                for c in components
                if c["component"]
                in ("kv_ring_communication", "decode_fp32_stats_allgather")
            )
            data["phases"][phase] = {
                "wall_ms": wall,
                "communication_ms": comm,
                "communication_percent": 100 * comm / wall,
                "components": components,
            }
        data["communication_percent_of_request"] = (
            100
            * sum(p["communication_ms"] for p in data["phases"].values())
            / data["timing_ms"]["total_seconds"]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [
        analyze(p) for p in sorted(args.root.iterdir()) if (p / "summary.json").exists()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "components.json").write_text(json.dumps(runs, indent=2))
    with (args.output / "components.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["run", "mode", "phase", "component", "estimated_ms", "phase_percent"]
        )
        for run in runs:
            print(run["name"])
            for mode, data in run["modes"].items():
                print(
                    mode,
                    "total_ms=",
                    round(data["timing_ms"]["total_seconds"], 3),
                    "communication_%=",
                    round(data["communication_percent_of_request"], 2),
                )
                for phase, values in data["phases"].items():
                    for c in values["components"]:
                        w.writerow(
                            [
                                run["name"],
                                mode,
                                phase,
                                c["component"],
                                c["estimated_ms"],
                                c["percent_of_phase"],
                            ]
                        )


if __name__ == "__main__":
    main()

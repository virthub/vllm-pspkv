# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize fresh CP measurements without mixing them with the legacy benchmark."""

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path


def summarize(directory, group_dirs=()):
    folders = [directory / name for name in group_dirs] if group_dirs else [directory]
    reports = []
    world = None
    for folder in folders:
        group_reports = [
            json.loads(p.read_text()) for p in sorted(folder.glob("rank-*.json"))
        ]
        if not group_reports or any(not r["complete"] for r in group_reports):
            raise ValueError("Missing or incomplete rank measurements")
        size = group_reports[0]["world_size"]
        if len(group_reports) != size or {r["rank"] for r in group_reports} != set(
            range(size)
        ):
            raise ValueError("Missing or duplicated ranks")
        if world is not None and size != world:
            raise ValueError("Different CP sizes between versions")
        world = size
        reports.extend(group_reports)
    for field in (
        "prompt_sha256",
        "library_sha256",
        "world_size",
        "compute_dtype",
        "allow_hf32",
        "model",
    ):
        if len({r[field] for r in reports}) != 1:
            raise ValueError(f"Mismatched {field}")
    if reports[0]["compute_dtype"] != "float32" or reports[0]["allow_hf32"]:
        raise ValueError("FP32/HF32 contract violated")
    config_keys = (
        "input",
        "outputs",
        "batch",
        "rounds",
        "query_tile",
        "kv_tile",
        "splits",
        "profile",
    )
    if len({tuple(r["arguments"][k] for k in config_keys) for r in reports}) != 1:
        raise ValueError("Mismatched measurement configuration")
    for field in ("cast_library_sha256", "writer_library_sha256"):
        if len({r.get(field) for r in reports}) != 1:
            raise ValueError(f"Mismatched {field}")
    for field in ("fused_cast", "fused_writer", "cache_lengths"):
        if len({r["arguments"].get(field, False) for r in reports}) != 1:
            raise ValueError(f"Mismatched {field}")
    index = {}
    for report in reports:
        expected_modes = report["arguments"]["modes"].split(",")
        if len(report["cases"]) != len(expected_modes) * report["arguments"]["rounds"]:
            raise ValueError("Missing planned measurements")
        for row in report["cases"]:
            if row["rank"] != report["rank"] or row["mode"] not in expected_modes:
                raise ValueError("Unexpected rank or precision")
            if not 0 <= row["round"] < report["arguments"]["rounds"]:
                raise ValueError("Unexpected round")
            if any(
                not math.isfinite(row[k]) or row[k] < 0
                for k in (
                    "ttft_seconds",
                    "prefill_seconds",
                    "decode_seconds",
                    "total_seconds",
                )
            ):
                raise ValueError("Non-finite or negative timings")
            key = (row["mode"], row["round"], row["rank"])
            if key in index:
                raise ValueError("Duplicated measurements")
            if (
                abs(row["ttft_seconds"] + row["decode_seconds"] - row["total_seconds"])
                > 1e-6
            ):
                raise ValueError("Stage accounting failed")
            if len(row["token_ids"]) != row["batch"] or any(
                len(x) != row["output_tokens"] for x in row["token_ids"]
            ):
                raise ValueError("Incomplete generation")
            index[key] = row
    modes = sorted({key[0] for key in index})
    rounds = sorted({key[1] for key in index})
    if len(index) != len(modes) * len(rounds) * world:
        raise ValueError("Missing modes or rounds on a rank")
    shapes = {
        (r["input_tokens"], r["output_tokens"], r["batch"]) for r in index.values()
    }
    if len(shapes) != 1:
        raise ValueError("Mismatched request shapes")
    result = dict(
        complete=True,
        model=reports[0]["model"],
        world_size=world,
        shape=next(iter(shapes)),
        modes={},
        quality={},
    )
    metrics = ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
    for mode in modes:
        rows = []
        for repeat in rounds:
            peers = [index[mode, repeat, rank] for rank in range(world)]
            if any(r["token_ids"] != peers[0]["token_ids"] for r in peers):
                raise ValueError("Ranks generated different tokens")
            rows.append(max(peers, key=lambda r: r["total_seconds"]))
        result["modes"][mode] = {
            m: statistics.mean(r[m] for r in rows) for m in metrics
        }
        result["modes"][mode]["ring_kv_sent_bytes_all_ranks"] = sum(
            index[mode, repeat, rank]["kv_sent_bytes"]
            for repeat in rounds
            for rank in range(world)
        ) // len(rounds)
        result["modes"][mode]["kv_bytes_all_ranks"] = sum(
            index[mode, rounds[0], rank]["local_kv_bytes"] for rank in range(world)
        )
    if set(modes) == {"fp32", "fp16"}:
        result["reduction_percent"] = {
            m: 100 * (1 - result["modes"]["fp16"][m] / result["modes"]["fp32"][m])
            for m in metrics
        }
        result["quality"]["generated_tokens_equal_each_round"] = [
            index["fp32", r, 0]["token_ids"] == index["fp16", r, 0]["token_ids"]
            for r in rounds
        ]
        a = result["modes"]["fp32"]["ring_kv_sent_bytes_all_ranks"]
        b = result["modes"]["fp16"]["ring_kv_sent_bytes_all_ranks"]
        if a != 2 * b:
            raise ValueError("Expected FP16 KV communication payload to be half FP32")
    result["rank0_quality_vs_single_card"] = [
        {k: v for k, v in row.items() if "single" in k or k in ("mode", "round")}
        for report in reports
        if report["rank"] == 0
        for row in report["cases"]
    ]
    result["startup_max_ns"] = {
        key: max(r["startup"][key] for r in reports)
        for key in reports[0].get("startup", {})
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--launch-start-ns", type=int, required=True)
    parser.add_argument("--group-dirs", default="")
    args = parser.parse_args()
    result = summarize(args.output_dir, tuple(filter(None, args.group_dirs.split(","))))
    result["startup_cumulative_seconds"] = {
        key: (value - args.launch_start_ns) / 1e9
        for key, value in result.pop("startup_max_ns").items()
    }
    result["cold_wall_seconds_through_summary"] = (
        time.time_ns() - args.launch_start_ns
    ) / 1e9
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2))
    print("\nCONTEXT PARALLEL: FP32 compute; FP16 KV storage/transport")
    print(f"Model: {result['model']}")
    print(f"CP={result['world_size']} input/output/batch={result['shape']}")
    print("Request times exclude loading; cold wall includes launch/loading/summary.")
    print("Prefill includes KV Cast and ring; timings use the slowest-total rank.")
    headers = ["Metric", "FP32 KV", "FP16 KV", "Latency reduction"]
    rows = []
    for metric in (
        "ttft_seconds",
        "prefill_seconds",
        "decode_seconds",
        "total_seconds",
    ):
        base = result["modes"].get("fp32", {}).get(metric)
        quant = result["modes"].get("fp16", {}).get(metric)
        reduction = result.get("reduction_percent", {}).get(metric)
        rows.append(
            [
                metric,
                f"{base:.6f}" if base is not None else "-",
                f"{quant:.6f}" if quant is not None else "-",
                f"{reduction:+.2f}%" if reduction is not None else "-",
            ]
        )
    widths = [max(len(str(row[i])) for row in [headers, *rows]) for i in range(4)]
    for row in [headers, *rows]:
        print(" | ".join(str(value).ljust(width) for value, width in zip(row, widths)))
    with (args.output_dir / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(
        "Ring KV bytes sent, all ranks:",
        {
            mode: r["ring_kv_sent_bytes_all_ranks"]
            for mode, r in result["modes"].items()
        },
    )
    print("Token equality:", result["quality"])
    print(
        f"Cold wall: {result['cold_wall_seconds_through_summary']:.3f} s; "
        f"<=30s: {result['cold_wall_seconds_through_summary'] <= 30}"
    )


if __name__ == "__main__":
    main()

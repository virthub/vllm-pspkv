# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Validate two simultaneous single-card runs and print the common TTFT tables."""

import argparse
import json
from pathlib import Path

from benchmark_fp32_ttft_npu import print_results, save_results, summarize_metrics


def merge_workers(directory):
    workers = []
    for mode in ("fp32", "fp16"):
        root = directory / mode
        state = json.loads((root / "worker-results.json").read_text())
        if state["status"] != "complete" or state["worker_mode"] != mode:
            raise ValueError(f"{mode} worker did not complete")
        manifest = json.loads((root / "manifest.json").read_text())
        workers.append((root, state, manifest))
    for key in ("plan", "source_sha256", "resource_sha256", "timing_scope"):
        if workers[0][2][key] != workers[1][2][key]:
            raise ValueError(f"Worker provenance differs: {key}")
    plan = workers[0][2]["plan"]
    if not plan or any(
        [r["case"] for r in state["results"]] != plan for _, state, _ in workers
    ):
        raise ValueError("Worker cases differ from the requested plan")
    results = []
    for case in plan:
        reports = [
            json.loads((root / (case["name"] + ".json")).read_text())
            for root, _, _ in workers
        ]
        fields = (
            "model",
            "compute_dtype",
            "allow_hf32",
            "linear_low_bits_check_passed",
            "quantize_after_prefill",
            "fused_writer",
            "prefill_query_tile",
            "ttft_policy",
            "output_checkpoints",
            "framework",
        )
        for key in fields:
            if reports[0][key] != reports[1][key]:
                raise ValueError(f"Worker measurement policy differs: {key}")
        for index, report in enumerate(reports):
            if not report.get("complete"):
                raise ValueError("Cannot merge an incomplete worker report")
            rows = [r for r in report["cases"] if not r["warmup"]]
            modes = {r["mode"] for r in rows}
            valid = (
                modes and modes <= {"fp32_cube", "fp32_torch"}
                if index == 0
                else modes == {"fp16_cube"}
            )
            if not valid or {r["round"] for r in rows} != set(range(case["rounds"])):
                raise ValueError("Worker modes or rounds do not match the plan")
            for row in rows:
                if len(row["token_ids"]) != case["batch"]:
                    raise ValueError("Generated batch size differs from plan")
        combined = dict(reports[0])
        combined["cases"] = reports[0]["cases"] + reports[1]["cases"]
        result = summarize_metrics(combined, case)
        result["execution"] = "simultaneous runs on separate physical cards"
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        results = merge_workers(args.output_dir)
    except (ValueError, KeyError, OSError) as exc:
        save_results(args.output_dir, [], [dict(error=str(exc))], "failed")
        raise
    save_results(args.output_dir, results, [], "complete")
    print("\nDUAL-CARD FINAL COMPARISON")
    print(
        "Separate cards, simultaneous execution; card differences may affect timings."
    )
    print_results([r for r in results if r["phase"] != "smoke"] or results)
    print(f"\nSaved JSON, CSV and logs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

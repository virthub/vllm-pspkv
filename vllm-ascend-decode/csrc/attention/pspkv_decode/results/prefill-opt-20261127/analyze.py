# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recompute full-model reductions and validity from preserved request rounds."""

import csv
import importlib.util
import json
import math
import statistics
from pathlib import Path


def evaluate_candidates(root, validity):
    performance = []
    for group in ("main", "inverse"):
        paths = sorted(root.glob(f"raw/pfa-{group}-*.json"))
        if not paths:
            continue
        records = {data["variant"]: data for data in (json.loads(path.read_text()) for path in paths)}
        native = records["native"]
        for variant, data in records.items():
            assert validity.comparison_validity(data)["eligible_for_speedup"]
            assert data["prompt_sha256"] == native["prompt_sha256"]
            medians = data["summary_median"]
            expected = native["records"][0]["tokens"]
            row = dict(
                group=group,
                variant=variant,
                **medians,
                equal_native_rounds=sum(item["tokens"] == expected for item in data["records"]),
                rounds=len(data["records"]),
                prefill_engine=data.get("prefill_engine"),
            )
            for reference in ("native", "writer_native"):
                baseline = records[reference]["summary_median"]["total_seconds"]
                row[f"total_reduction_vs_{reference}_pct"] = 100 * (baseline - medians["total_seconds"]) / baseline
            performance.append(row)
    quality = []
    paths = sorted(root.glob("raw/pfa-quality-*.json")) + sorted(root.glob("raw/quality-*.json"))
    groups = {}
    for path in paths:
        data = json.loads(path.read_text())
        assert validity.comparison_validity(data)["eligible_for_speedup"]
        key = (path.name.startswith("pfa-"), data["input_tokens"], data["output_tokens"], data["prompt_sha256"])
        groups.setdefault(key, {})[data["variant"]] = (path, data)
    for records in groups.values():
        native = records["native"][1]
        expected = native["records"][0]["tokens"]
        for variant, (path, data) in records.items():
            row = dict(
                file=path.name,
                variant=variant,
                input_tokens=data["input_tokens"],
                output_tokens=data["output_tokens"],
                rounds=len(data["records"]),
                equal_native_rounds=sum(item["tokens"] == expected for item in data["records"]),
            )
            if data.get("prompt_logprobs"):
                reference_nll = native["records"][0]["prompt_nll"][0]["token_nll"]
                candidate_nll = data["records"][0]["prompt_nll"][0]["token_nll"]
                assert len(reference_nll) == len(candidate_nll) == data["input_tokens"] - 1
                assert all(math.isfinite(value) for value in reference_nll + candidate_nll)
                deltas = [value - expected for value, expected in zip(candidate_nll, reference_nll)]
                row.update(
                    mean_nll=statistics.mean(candidate_nll),
                    native_mean_nll=statistics.mean(reference_nll),
                    mean_nll_delta=statistics.mean(deltas),
                    mean_absolute_token_nll_delta=statistics.mean(abs(value) for value in deltas),
                    max_absolute_token_nll_delta=max(abs(value) for value in deltas),
                )
            quality.append(row)
    return dict(performance=performance, quality=quality)


def main():
    root = Path(__file__).resolve().parent
    plugin = root.parents[4]
    spec = importlib.util.spec_from_file_location("validity", plugin / "benchmarks/pspkv_benchmark_validity.py")
    validity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validity)
    files = sorted(root.glob("raw/matrix-*.json")) + sorted(root.glob("raw/audit-*.json"))
    records = {}
    for path in files:
        data = json.loads(path.read_text())
        group = "audit" if path.name.startswith("audit-") else "matrix"
        key = (group, data["batch"], data["input_tokens"], data["variant"])
        assert key not in records, key
        assert validity.comparison_validity(data)["eligible_for_speedup"], path.name
        assert data["graph"] and data["output_tokens"] == 32
        assert data["host_decode_counts_before"] == data["host_decode_counts_after"]
        records[key] = (path, data)
    rows = []
    for (group, batch, length, variant), (path, data) in records.items():
        native = records[(group, batch, length, "native")][1]
        reference_tokens = native["records"][0]["tokens"]
        metrics = {
            name: statistics.median(row[name] for row in data["records"])
            for name in ("prefill_seconds", "decode_seconds", "total_seconds")
        }
        for name, value in metrics.items():
            assert abs(value - data["summary_median"][name]) < 1e-12, (path.name, name)
        total_samples = [row["total_seconds"] for row in data["records"]]
        row = dict(
            group=group,
            batch=batch,
            input=length,
            variant=variant,
            file=path.name,
            splits=data["splits"],
            writer=data.get("prefill_writer", "legacy"),
            optimization=data["cube_optimization"],
            rounds=len(data["records"]),
            **metrics,
            total_min=min(total_samples),
            total_max=max(total_samples),
            total_stdev=statistics.stdev(total_samples),
            token_equal_rounds=sum(r["tokens"] == reference_tokens for r in data["records"]),
            path=validity.quantization_evidence(data["engine"], data["cache_audit"])["status"],
        )
        assert row["token_equal_rounds"] == row["rounds"], path.name
        for reference in ("native", "previous_dual", "previous_deep", "matched_legacy"):
            other = records.get((group, batch, length, reference))
            row[f"total_reduction_vs_{reference}_pct"] = (
                100
                * (other[1]["summary_median"]["total_seconds"] - metrics["total_seconds"])
                / other[1]["summary_median"]["total_seconds"]
                if other
                else None
            )
        rows.append(row)
    rows.sort(key=lambda r: (r["group"], r["batch"], r["input"], r["variant"]))
    if rows:
        with (root / "model-summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = dict(records=rows, writer_matrix_all_valid=True, writer_matrix_tokens_equal_native=True)
    result["candidates"] = evaluate_candidates(root, validity)
    tuning = []
    for path in sorted(root.glob("raw/tune-*.json")):
        data = json.loads(path.read_text())
        assert validity.comparison_validity(data)["eligible_for_speedup"]
        tuning.append(dict(file=path.name, splits=data["splits"], **data["summary_median"]))
    result["batch8_tuning"] = tuning
    profile = root / "raw/profile-legacy.json"
    if profile.exists():
        result["prefill_profile"] = json.loads(profile.read_text())
    for filename in (
        "verify-prefill.json",
        "verify-prefill-edges.json",
        "profile-direct-events.json",
        "prefill-quant-real-tensor.json",
        "prefill-quant-real-head.json",
        "pfa-qualification.json",
        "pfa-centered-real-timing.json",
    ):
        path = root / "raw" / filename
        if path.exists():
            result[filename.removesuffix(".json")] = json.loads(path.read_text())
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in rows:
        if row["variant"] == "optimized":
            print(json.dumps(row))


if __name__ == "__main__":
    main()

"""Rebuild comparisons from the retained deep-pipeline experiment."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLUGIN = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(PLUGIN / "benchmarks"))
from pspkv_benchmark_validity import comparison_validity  # noqa: E402
from summarize_pspkv_mixed_opt import summarize  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def models(folder):
    (folder / "COMPARISON.md").write_text(summarize(folder))
    rows = []
    for path in sorted(folder.glob("model-*.json")):
        data = read(path)
        validity = comparison_validity(data)
        assert validity["eligible_for_speedup"], (path, validity)
        native = read(folder / f"model-native-{data['batch']}x{data['input_tokens']}.json")
        equal = [a["tokens"] == b["tokens"] for a, b in zip(data["records"], native["records"], strict=True)]
        row = dict(
            file=path.name,
            variant=data["variant"],
            batch=data["batch"],
            input=data["input_tokens"],
            output=data["output_tokens"],
            optimization=data["cube_optimization"],
            splits=data["splits"],
        )
        row.update(data["summary_median"])
        row.update(
            {
                key: validity["quantization"][key]
                for key in ("status", "int8_page_fraction", "int8_qk_tiles", "int8_pv_tiles")
            }
        )
        row.update(
            equal_native_rounds=sum(equal),
            rounds=len(equal),
            decode_min_seconds=min(r["decode_seconds"] for r in data["records"]),
            decode_max_seconds=max(r["decode_seconds"] for r in data["records"]),
            decode_stdev_seconds=statistics.stdev(r["decode_seconds"] for r in data["records"]),
            ttft_min_seconds=min(r["ttft_seconds"] for r in data["records"]),
            ttft_max_seconds=max(r["ttft_seconds"] for r in data["records"]),
        )
        rows.append(row)
    save_csv(folder / "model-summary.csv", rows)
    return rows


def profiles(folder):
    rows = []
    for path in sorted((folder / "profiles").rglob("kernel_details.csv")):
        label = path.relative_to(folder / "profiles").parts[1]
        groups = {}
        with path.open() as stream:
            for record in csv.DictReader(stream):
                groups.setdefault(record["Name"], []).append(record)
        for name, records in groups.items():
            row = dict(
                mode=label,
                name=name,
                samples=len(records),
                mean_duration_us=statistics.mean(float(r["Duration(us)"]) for r in records),
            )
            for field in (
                "aic_mac_ratio",
                "aic_mte1_ratio",
                "aic_mte2_ratio",
                "aic_fixpipe_ratio",
                "aic_scalar_ratio",
                "aiv_vec_ratio",
                "aiv_scalar_ratio",
                "aiv_mte2_ratio",
                "aiv_mte3_ratio",
                "aic_mte1_time(us)",
                "aic_mte2_time(us)",
                "aic_fixpipe_time(us)",
                "aiv_mte2_time(us)",
                "aiv_mte3_time(us)",
                "aic_icache_miss_rate",
                "aiv_icache_miss_rate",
            ):
                values = [float(r[field]) for r in records if r.get(field) not in (None, "N/A", "")]
                row[field] = statistics.mean(values) if values else None
            rows.append(row)
    (folder / "profile-summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def audit():
    folder = ROOT / "audit"
    assert (folder / "exit-code").read_text().strip() == "0"
    environment = read(folder / "environment.json")
    for name, digest in environment["source_sha256"].items():
        assert hashlib.sha256((PLUGIN / name).read_bytes()).hexdigest() == digest, name
    results = {}
    for batch in (1, 8):
        results[str(batch)] = {}
        reference = read(ROOT / "model" / f"model-native-{batch}x32768.json")["records"][0]["tokens"]
        for variant in ("previous_int8", "optimized_int8"):
            data = read(folder / f"model-{variant}-{batch}x32768.json")
            primary = read(ROOT / "model" / f"model-{variant}-{batch}x32768.json")
            assert comparison_validity(data)["eligible_for_speedup"], data["validation"]
            for key in (
                "library_sha256",
                "graph",
                "cube_optimization",
                "kv_policy",
                "kv_nmse",
                "q_nmse",
                "p_nmse",
                "input_tokens",
                "output_tokens",
                "batch",
                "splits",
                "kv_bytes",
                "prompt_sha256",
            ):
                assert data[key] == primary[key], (variant, key)
            assert len(data["records"]) == 3
            assert all(r["tokens"] == reference for r in data["records"])
            summary = dict(data["summary_median"])
            summary.update(
                decode_min_seconds=min(r["decode_seconds"] for r in data["records"]),
                decode_max_seconds=max(r["decode_seconds"] for r in data["records"]),
                decode_samples_seconds=[r["decode_seconds"] for r in data["records"]],
                output_equal_native=True,
            )
            results[str(batch)][variant] = summary
    (folder / "audit-summary.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    assert (ROOT / "results/validation-exit-code").read_text().strip() == "0"
    assert (ROOT / "model/exit-code").read_text().strip() == "0"
    rows = models(ROOT / "model")
    profiles(ROOT / "model")
    assert (ROOT / "quality-long/exit-code").read_text().strip() == "0"
    env = read(ROOT / "results/environment.json")
    for name, digest in env["source_sha256"].items():
        assert hashlib.sha256((PLUGIN / name).read_bytes()).hexdigest() == digest, name
    for path in list((ROOT / "model").glob("*.json")) + list((ROOT / "quality-long").glob("*.json")):
        if not path.name.startswith(("model-", "quality-")):
            continue
        data = read(path)
        assert comparison_validity(data)["eligible_for_speedup"], path
        variant = data["variant"]
        expected = (
            env["library_sha256"]["libpspkv-mixed-cube-previous.so"]
            if variant.startswith("previous")
            else env["library_sha256"]["libpspkv-mixed-cube.so"]
            if variant.startswith("optimized")
            else None
        )
        assert data["library_sha256"] == expected, path
    if (ROOT / "audit").exists():
        audit()
    print("Verified model comparisons", len(rows), "and source/library provenance")


if __name__ == "__main__":
    main()

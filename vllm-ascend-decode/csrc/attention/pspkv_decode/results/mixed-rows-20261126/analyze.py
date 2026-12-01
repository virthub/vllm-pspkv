"""Rebuild this experiment's comparison artifacts from retained raw data."""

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


def model_summary(folder):
    (folder / "COMPARISON.md").write_text(summarize(folder))
    rows = []
    for path in sorted(folder.glob("model-*.json")):
        data = read(path)
        validity = comparison_validity(data)
        assert not validity["issues"], (path, validity)
        row = dict(
            file=path.name,
            variant=data["variant"],
            batch=data["batch"],
            input=data["input_tokens"],
            output=data["output_tokens"],
            optimization=data["cube_optimization"],
        )
        row.update(data["summary_median"])
        row.update(
            {
                name: validity["quantization"][name]
                for name in ("status", "int8_page_fraction", "int8_qk_tiles", "int8_pv_tiles")
            }
        )
        for name in ("query_single_tiles", "query_pair_tiles", "probability_single_tiles", "probability_pair_tiles"):
            row[name] = sum(a.get(name, 0) for worker in data["cache_audit"] for a in worker)
        native = read(folder / f"model-native-{data['batch']}x{data['input_tokens']}.json")
        row["token_equal_to_native_rounds"] = sum(
            a["tokens"] == b["tokens"] for a, b in zip(data["records"], native["records"], strict=True)
        )
        row["rounds"] = len(data["records"])
        rows.append(row)
    save_csv(folder / "model-summary.csv", rows)
    return rows


def profile_summary(folder):
    output = []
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
                "aic_mte2_ratio",
                "aic_scalar_ratio",
                "aiv_vec_ratio",
                "aiv_scalar_ratio",
                "aiv_mte2_ratio",
                "aiv_mte3_ratio",
            ):
                values = [float(r[field]) for r in records if r.get(field) not in (None, "N/A", "")]
                row[field] = statistics.mean(values) if values else None
            output.append(row)
    (folder / "profile-summary.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


def main():
    models = model_summary(ROOT)
    final_models = model_summary(ROOT / "final-model")
    rows = []
    for record in read(ROOT / "kernel-ablation-r2.json")["records"]:
        baseline = record["ms"]["selected_int8_pair_qk_pv_all"]
        for opt in ("all", "rows", "query", "rows_query", "pmax", "rows_pmax", "codec"):
            name = "selected_int8_pair_qk_pv_" + opt
            rows.append(
                dict(
                    batch=record["batch"],
                    input=record["input_tokens"],
                    optimization=opt,
                    int8_ms=record["ms"][name],
                    fp16_ms=record["ms"]["same_cube_fp16_" + opt],
                    reduction_vs_same_library_all_pct=100 * (1 - record["ms"][name] / baseline),
                    query_single_tiles=record["diagnostics"][name]["query_single_tiles"],
                    query_pair_tiles=record["diagnostics"][name]["query_pair_tiles"],
                )
            )
    save_csv(ROOT / "kernel-summary.csv", rows)
    quality = []
    for task in ("arithmetic", "retrieval"):
        native = read(ROOT / f"quality-{task}-native.json")
        previous = read(ROOT / f"quality-{task}-previous_int8.json")
        for label, path in (
            ("native", ROOT / f"quality-{task}-native.json"),
            ("previous_int8", ROOT / f"quality-{task}-previous_int8.json"),
            ("codec", ROOT / f"quality-{task}-optimized_int8.json"),
            ("rows_pmax", ROOT / "final-model" / f"quality-{task}-optimized_int8.json"),
        ):
            data = read(path)
            validity = comparison_validity(data)
            assert not validity["issues"], (path, validity)
            quality.append(
                dict(
                    task=task,
                    mode=label,
                    file=str(path.relative_to(ROOT)),
                    equal_native=[
                        a["tokens"] == b["tokens"] for a, b in zip(data["records"], native["records"], strict=True)
                    ],
                    equal_previous=[
                        a["tokens"] == b["tokens"] for a, b in zip(data["records"], previous["records"], strict=True)
                    ],
                    repetition_4gram=[r["repetition_4gram"] for r in data["records"]],
                    text=[r["text"] for r in data["records"]],
                )
            )
    (ROOT / "quality-summary.json").write_text(json.dumps(quality, ensure_ascii=False, indent=2) + "\n")
    profiles = profile_summary(ROOT) + profile_summary(ROOT / "final-model")
    env = read(ROOT / "final-model/environment.json")
    for name, digest in env["source_sha256"].items():
        assert hashlib.sha256((PLUGIN / name).read_bytes()).hexdigest() == digest, name
    print(
        json.dumps(
            dict(
                exploratory_model_configs=len(models),
                final_model_configs=len(final_models),
                quality_configs=len(quality),
                profile_groups=len(profiles),
                source_hashes_match=True,
            )
        )
    )


if __name__ == "__main__":
    main()

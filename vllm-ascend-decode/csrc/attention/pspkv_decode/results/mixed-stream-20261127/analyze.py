"""Rebuild comparisons from the retained stream/residency experiment."""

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


def main():
    serial = models(ROOT / "serial-model")
    extra = models(ROOT / "extended-model")
    audit = models(ROOT / "native-audit")
    recheck = models(ROOT / "short-recheck")
    for folder in (ROOT / "serial-model", ROOT / "extended-model", ROOT / "native-audit", ROOT / "short-recheck"):
        assert (folder / "exit-code").read_text().strip() == "0", folder
    quality = []
    for task in ("arithmetic", "retrieval"):
        native = read(ROOT / "serial-model" / f"quality-{task}-native.json")
        previous = read(ROOT / "serial-model" / f"quality-{task}-previous_int8.json")
        for variant in ("native", "previous_int8", "optimized_int8"):
            data = read(ROOT / "serial-model" / f"quality-{task}-{variant}.json")
            validity = comparison_validity(data)
            assert validity["eligible_for_speedup"], validity
            quality.append(
                dict(
                    task=task,
                    variant=variant,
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
    profiles(ROOT / "serial-model")
    for folder in (ROOT, ROOT / "serial-model", ROOT / "extended-model", ROOT / "short-recheck"):
        env = read(folder / "environment.json")
        for name, digest in env["source_sha256"].items():
            assert hashlib.sha256((PLUGIN / name).read_bytes()).hexdigest() == digest, (folder, name)
    libraries = read(ROOT / "environment.json")["library_sha256"]
    old_library = libraries["libpspkv-mixed-cube-previous.so"]
    new_library = libraries["libpspkv-mixed-cube.so"]
    for folder in ("serial-model", "extended-model", "native-audit", "short-recheck"):
        for path in (ROOT / folder).glob("*.json"):
            if not path.name.startswith(("model-", "quality-")):
                continue
            data = read(path)
            variant = data["variant"]
            expected = (
                {old_library}
                if variant.startswith("previous")
                else {new_library}
                if variant.startswith("optimized")
                else {None}
            )
            assert data["library_sha256"] in expected, path
    for check in read(ROOT / "cpu-validation.json")["tests"]:
        assert check["passed"], check
        assert hashlib.sha256((PLUGIN / check["file"]).read_bytes()).hexdigest() == check["sha256"], check
    kernel_rows = []
    for record in read(ROOT / "kernel-stream.json")["records"]:
        for name in ("rows", "rows_pmax", "stream", "resident", "stream_resident"):
            kernel_rows.append(
                dict(
                    batch=record["batch"],
                    input=record["input_tokens"],
                    optimization=name,
                    fp16_ms=record["ms"]["same_cube_fp16_" + name],
                    int8_ms=record["ms"]["selected_int8_pair_qk_pv_" + name],
                    native_fia_ms=record["ms"]["stock_fia_fp16"],
                )
            )
    save_csv(ROOT / "kernel-summary.csv", kernel_rows)
    tuning = []
    for path in sorted((ROOT / "extended-model").glob("kernel-split*.json")):
        for record in read(path)["records"]:
            for name in ("rows_pmax", "stream_resident"):
                tuning.append(
                    dict(
                        batch=record["batch"],
                        input=record["input_tokens"],
                        splits=record["splits"],
                        optimization=name,
                        fp16_ms=record["ms"]["same_cube_fp16_" + name],
                        int8_ms=record["ms"]["selected_int8_pair_qk_pv_" + name],
                    )
                )
    save_csv(ROOT / "split-summary.csv", tuning)
    short = []
    for path in sorted((ROOT / "short-recheck").glob("kernel-*.json")):
        for record in read(path)["records"]:
            for name in ("rows_pmax", "stream", "stream_resident"):
                short.append(
                    dict(
                        fixture=path.stem.removeprefix("kernel-"),
                        batch=record["batch"],
                        input=record["input_tokens"],
                        splits=record["splits"],
                        optimization=name,
                        fp16_ms=record["ms"]["same_cube_fp16_" + name],
                        int8_ms=record["ms"]["selected_int8_pair_qk_pv_" + name],
                        native_fia_ms=record["ms"]["stock_fia_fp16"],
                    )
                )
    save_csv(ROOT / "short-summary.csv", short)
    verify = read(ROOT / "verify-stream.json")
    summary = dict(
        performance_configs=len(serial) + len(extra),
        audit_configs=len(audit),
        recheck_configs=len(recheck),
        quality_configs=len(quality),
        cpu_checks=read(ROOT / "cpu-validation.json")["total"],
        npu_checks=len(verify["checks"]),
        writer_head_checks=verify["writer_head_tiles"],
        source_hashes_match=True,
        library_hashes_match=True,
        all_performance_outputs_equal=all(r["equal_native_rounds"] == r["rounds"] for r in serial + extra + recheck),
        selected_quality_equal=all(all(r["equal_native"]) for r in quality if r["variant"] == "optimized_int8"),
        selected_quality_unchanged=all(all(r["equal_previous"]) for r in quality if r["variant"] == "optimized_int8"),
        controllers_exit_zero=True,
    )
    (ROOT / "verification-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

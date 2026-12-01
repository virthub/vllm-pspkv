"""Rebuild V-scale comparisons, including negative cases and source epochs."""

import csv
import hashlib
import json
import statistics
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLUGIN = ROOT.parents[4]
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


def source_check(environment, epoch):
    snapshot = {}
    if epoch == "cold":
        with tarfile.open(ROOT / "snapshots/cold-source.tar.gz") as archive:
            snapshot = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    for name, digest in environment["source_sha256"].items():
        contents = snapshot[name] if name in snapshot else (PLUGIN / name).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == digest, (epoch, name)


def micro(folder):
    rows = []
    for path in sorted(folder.glob("kernel-s*.json")):
        for case in read(path)["records"]:
            old = case["ms"]["selected_int8_pair_qk_pv_deep"]
            for name in ("vscale", "vscale_warm"):
                key = f"selected_int8_pair_qk_pv_{name}"
                if key not in case["ms"]:
                    continue
                d = case["diagnostics"][key]
                assert not d["status_nonzero"] and not d["budget_violation"]
                assert d["int8_qk_tiles"] > 0 and d["int8_pv_tiles"] > 0
                rows.append(
                    dict(
                        batch=case["batch"],
                        input=case["input_tokens"],
                        splits=case["splits"],
                        optimization=name,
                        old_ms=old,
                        new_ms=case["ms"][key],
                        reduction_pct=100 * (1 - case["ms"][key] / old),
                        old_samples_ms=json.dumps(case["samples_ms"]["selected_int8_pair_qk_pv_deep"]),
                        new_samples_ms=json.dumps(case["samples_ms"][key]),
                    )
                )
    save_csv(folder / "micro-summary.csv", rows)


def model_summary(folder, epoch):
    environment = read(folder / "environment.json")
    source_check(environment, epoch)
    experiment = read(ROOT / "experiment.json")
    assert environment["library_sha256"]["libpspkv-mixed-cube-previous.so"] == experiment["previous"]["library_sha256"]
    assert environment["library_sha256"]["libpspkv-mixed-cube.so"] == experiment[epoch]["library_sha256"]
    (folder / "COMPARISON.md").write_text(summarize(folder))
    rows = []
    for path in sorted(folder.glob("model-*.json")):
        data = read(path)
        validity = comparison_validity(data)
        assert validity["eligible_for_speedup"], (path, validity)
        assert data["output_tokens"] == 32 and data["graph"]
        for name, digest in data["source_sha256"].items():
            assert environment["source_sha256"][name] == digest, (path, name)
        variant = data["variant"]
        expected = (
            environment["library_sha256"]["libpspkv-mixed-cube-previous.so"]
            if variant.startswith("previous")
            else environment["library_sha256"]["libpspkv-mixed-cube.so"]
            if variant.startswith("optimized")
            else None
        )
        assert data["library_sha256"] == expected
        shape = f"{data['batch']}x{data['input_tokens']}"
        native = read(folder / f"model-native-{shape}.json")
        previous = read(folder / f"model-previous_int8-{shape}.json")
        equal = [a["tokens"] == b["tokens"] for a, b in zip(data["records"], native["records"], strict=True)]
        for key in ("prompt_sha256", "output_tokens", "graph", "splits", "kv_bytes"):
            assert data[key] == native[key], (path, key)
        if variant != "native":
            for key in ("prefill_writer", "prefill_engine", "kv_nmse", "q_nmse", "p_nmse"):
                assert data[key] == previous[key], (path, key)
        samples = [r["decode_seconds"] for r in data["records"]]
        rows.append(
            dict(
                variant=variant,
                batch=data["batch"],
                input=data["input_tokens"],
                output=data["output_tokens"],
                splits=data["splits"],
                **data["summary_median"],
                decode_stdev_seconds=statistics.stdev(samples),
                decode_samples_seconds=json.dumps(samples),
                equal_native_rounds=sum(equal),
                rounds=len(equal),
                int8_page_fraction=validity["quantization"]["int8_page_fraction"],
                int8_qk_tiles=validity["quantization"]["int8_qk_tiles"],
                int8_pv_tiles=validity["quantization"]["int8_pv_tiles"],
            )
        )
    shapes = [(1, 512), (1, 32768), (8, 512), (8, 32768)] if epoch == "cold" else [(1, 32768), (8, 32768)]
    variants = {"native", "previous_int8", "optimized_int8", "optimized_fp16"}
    if epoch == "cold":
        variants.add("previous_fp16")
    assert {(r["batch"], r["input"], r["variant"]) for r in rows} == {
        (batch, length, variant) for batch, length in shapes for variant in variants
    }
    save_csv(folder / "model-summary.csv", rows)
    return rows


def audit(folder):
    result = []
    for path in sorted(folder.glob("audit-*.json")):
        data = read(path)
        main = read(folder / path.name.replace("audit-", "model-"))
        assert comparison_validity(data)["eligible_for_speedup"]
        for key in (
            "library_sha256", "cube_optimization", "prefill_writer", "prefill_engine",
            "kv_policy", "graph", "splits", "kv_bytes", "prompt_sha256",
            "input_tokens", "output_tokens", "batch", "kv_nmse", "q_nmse", "p_nmse",
        ):
            assert data[key] == main[key], (path, key)
        native = read(folder / f"model-native-{data['batch']}x{data['input_tokens']}.json")
        assert all(r["tokens"] == native["records"][0]["tokens"] for r in data["records"])
        result.append(
            dict(
                variant=data["variant"], batch=data["batch"], input=data["input_tokens"],
                **data["summary_median"],
                decode_samples_seconds=json.dumps([r["decode_seconds"] for r in data["records"]]),
            )
        )
    if result:
        save_csv(folder / "audit-summary.csv", result)


def quality(folder):
    rows = []
    for path in sorted(folder.glob("quality-*.json")):
        data = read(path)
        assert comparison_validity(data)["eligible_for_speedup"]
        task = path.name.split("-")[1]
        native = read(folder / f"quality-{task}-native.json")
        previous = read(folder / f"quality-{task}-previous_int8.json")
        rows.append(
            dict(
                task=task,
                variant=data["variant"],
                rounds=len(data["records"]),
                output=data["output_tokens"],
                equal_native_rounds=sum(
                    r["tokens"] == n["tokens"]
                    for r, n in zip(data["records"], native["records"], strict=True)
                ),
                equal_previous_rounds=sum(
                    r["tokens"] == n["tokens"]
                    for r, n in zip(data["records"], previous["records"], strict=True)
                ),
                mean_repeated_4gram_fraction=statistics.mean(
                    value for r in data["records"] for value in r["repetition_4gram"]
                ),
            )
        )
    assert len(rows) == 6
    save_csv(folder / "quality-summary.csv", rows)


def profiles(folder):
    rows = []
    for path in sorted((folder / "profiles").rglob("kernel_details.csv")):
        mode = path.relative_to(folder / "profiles").parts[1]
        grouped = {}
        with path.open() as stream:
            for record in csv.DictReader(stream):
                grouped.setdefault(record["Name"], []).append(record)
        for name, records in grouped.items():
            row = dict(mode=mode, name=name, samples=len(records))
            for field in (
                "Duration(us)", "aic_mac_ratio", "aic_mte2_ratio", "aiv_vec_ratio",
                "aiv_scalar_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio",
                "aic_mte2_time(us)", "aiv_mte2_time(us)", "aiv_mte3_time(us)",
            ):
                values = [float(r[field]) for r in records if r.get(field) not in (None, "", "N/A")]
                row[field] = statistics.mean(values) if values else None
            rows.append(row)
    (folder / "profile-summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    for epoch, folder in (("cold", ROOT / "validation"), ("warm", ROOT / "warm-validation/results")):
        assert (folder / "validation-exit-code").read_text().strip() == "0"
        source_check(read(folder / "environment.json"), epoch)
        checks = read(folder / "verify-vscale.json")
        assert checks["passed"]
        for case in checks["records"]:
            assert all(r["relay_value_unmodified"] and r["outputs_bitwise_equal"] for r in case["checks"])
        micro(folder)
    for epoch, folder in (("cold", ROOT / "model"), ("warm", ROOT / "warm-model")):
        assert (folder / "exit-code").read_text().strip() == "0"
        model_summary(folder, epoch)
        audit(folder)
    quality(ROOT / "model")
    profiles(ROOT / "model")
    print("Verified both source epochs, libraries, fixed controls and retained comparisons.")


if __name__ == "__main__":
    main()

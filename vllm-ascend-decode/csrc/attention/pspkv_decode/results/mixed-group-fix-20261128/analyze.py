"""Rebuild compact grouped exchange comparisons from retained measurements."""

import csv
import hashlib
import json
import math
import statistics
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLUGIN = ROOT.parents[4]
sys.path.insert(0, str(PLUGIN / "benchmarks"))
from pspkv_benchmark_validity import comparison_validity  # noqa: E402
from summarize_pspkv_mixed_opt import summarize  # noqa: E402


def read(path):
    return json.loads(path.read_text())


def csv_save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources(folder):
    environment = read(folder / "environment.json")
    # Later experiments intentionally change the working tree. The retained
    # source closure is the authoritative input to this historical library.
    with tarfile.open(ROOT / "source-final.tar.gz") as archive:
        snapshot = {member.name: archive.extractfile(member).read() for member in archive if member.isfile()}
    for name, digest in environment["source_sha256"].items():
        contents = snapshot[name] if name in snapshot else (PLUGIN / name).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == digest, name
    return environment


def model_comparison(folder):
    # The shared formatter pairs only the five main-control variant names.
    # Serial ablations have their own matched FP16 control and remain in the
    # complete model-summary.csv; do not pair them with previous_fp16.
    with tempfile.TemporaryDirectory(prefix="pspkv-group-summary-") as temporary:
        controls = Path(temporary)
        for path in sorted(folder.glob("model-*.json")):
            if not read(path)["variant"].startswith("grouped_serial_"):
                (controls / path.name).symlink_to(path.resolve())
        return summarize(controls)


def models(folder):
    environment = sources(folder)
    expected_libraries = read(ROOT / "experiment.json")["library_sha256"]
    for name, digest in expected_libraries.items():
        assert environment["library_sha256"][name] == digest
    rows, observed = [], set()
    for path in sorted(folder.glob("model-*.json")):
        data = read(path)
        validity = comparison_validity(data)
        assert validity["eligible_for_speedup"], (path, validity)
        assert data["graph"] and data["output_tokens"] == 32
        assert not data.get("decode_logprobs") and not data.get("prompt_logprobs")
        for name, digest in data["source_sha256"].items():
            assert environment["source_sha256"][name] == digest, (path, name)
        variant = data["variant"]
        expected = (
            expected_libraries["libpspkv-mixed-cube-previous.so"]
            if variant.startswith("previous")
            else None
            if variant == "native"
            else expected_libraries["libpspkv-mixed-cube.so"]
        )
        assert data["library_sha256"] == expected
        shape = f"{data['batch']}x{data['input_tokens']}"
        native = read(folder / f"model-native-{shape}.json")
        old = read(folder / f"model-previous_int8-{shape}.json")
        for key in ("prompt_sha256", "output_tokens", "splits", "kv_bytes"):
            assert data[key] == native[key], (path, key)
        if variant != "native":
            for key in ("prefill_writer", "prefill_engine", "kv_nmse", "q_nmse", "p_nmse"):
                assert data[key] == old[key], (path, key)
        equal = [r["tokens"] == n["tokens"] for r, n in zip(data["records"], native["records"], strict=True)]
        samples = [r["decode_seconds"] for r in data["records"]]
        q = validity["quantization"]
        if variant.endswith("int8"):
            assert q["status"] == "int8_compute_active" and q["int8_qk_tiles"] > 0 and q["int8_pv_tiles"] > 0, path
        counts = {
            name: sum(layer.get("grouped_" + name, 0) for layer in data["cache_audit"][-1])
            if data["cache_audit"]
            else 0
            for name in ("qk_joined", "pv_joined", "qk_serial", "pv_serial", "groups", "pages")
        }
        rows.append(
            dict(
                variant=variant,
                batch=data["batch"],
                input=data["input_tokens"],
                output=32,
                splits=data["splits"],
                **data["summary_median"],
                decode_min_seconds=min(samples),
                decode_max_seconds=max(samples),
                decode_stdev_seconds=statistics.stdev(samples),
                decode_samples_seconds=json.dumps(samples),
                equal_native_rounds=sum(equal),
                rounds=len(equal),
                int8_page_fraction=q["int8_page_fraction"],
                int8_qk_tiles=q["int8_qk_tiles"],
                int8_pv_tiles=q["int8_pv_tiles"],
                **{"grouped_" + k: v for k, v in counts.items()},
            )
        )
        observed.add((data["batch"], data["input_tokens"], variant))
    variants = ("native", "previous_fp16", "previous_int8", "optimized_fp16", "optimized_int8")
    required = {(b, n, v) for b, n in ((1, 512), (1, 32768), (8, 512), (8, 32768)) for v in variants}
    assert observed == required
    csv_save(folder / "model-summary.csv", rows)
    (folder / "COMPARISON.md").write_text(model_comparison(folder))


def audits(folder):
    rows = []
    for path in sorted(folder.glob("audit-*.json")):
        data = read(path)
        main = read(folder / path.name.replace("audit-", "model-"))
        validity = comparison_validity(data)
        assert validity["eligible_for_speedup"], path
        assert validity["quantization"]["status"] == "int8_compute_active", path
        for key in (
            "library_sha256",
            "cube_optimization",
            "prefill_writer",
            "prefill_engine",
            "graph",
            "splits",
            "kv_bytes",
            "prompt_sha256",
            "input_tokens",
            "output_tokens",
            "batch",
            "kv_policy",
            "kv_nmse",
            "q_nmse",
            "p_nmse",
        ):
            assert data[key] == main[key], (path, key)
        native = read(folder / f"model-native-{data['batch']}x{data['input_tokens']}.json")
        samples = [r["decode_seconds"] for r in data["records"]]
        rows.append(
            dict(
                variant=data["variant"],
                batch=data["batch"],
                **data["summary_median"],
                decode_min_seconds=min(samples),
                decode_max_seconds=max(samples),
                decode_samples_seconds=json.dumps(samples),
                equal_native_rounds=sum(r["tokens"] == native["records"][0]["tokens"] for r in data["records"]),
                rounds=len(data["records"]),
            )
        )
    assert len(rows) == 4
    csv_save(folder / "audit-summary.csv", rows)


def micro(folder):
    rows = []
    for path in sorted(folder.glob("screen-r*-s*.json")):
        experiment = read(path)
        for case in experiment["records"]:
            for optimization in case["optimizations"].split(","):
                if optimization == "group2":
                    continue
                for family in ("same_cube_fp16", "selected_int8_pair_qk_pv"):
                    key = family + "_" + optimization
                    baseline = case["ms"][family + "_group2"]
                    diagnostics = case["diagnostics"][key]
                    assert not diagnostics["status_nonzero"] and not diagnostics["budget_violation"]
                    rows.append(
                        dict(
                            source=path.name,
                            library_sha256=experiment["library_sha256"],
                            batch=case["batch"],
                            input=case["input_tokens"],
                            splits=case["splits"],
                            family=family,
                            optimization=optimization,
                            old_ms=baseline,
                            new_ms=case["ms"][key],
                            reduction_pct=100 * (1 - case["ms"][key] / baseline),
                            samples_ms=json.dumps(case["samples_ms"][key]),
                        )
                    )
    assert rows
    csv_save(folder / "micro-summary.csv", rows)


def quality(folder):
    environment = sources(folder)
    experiment = read(ROOT / "experiment.json")
    rows = []
    for path in sorted(folder.glob("quality-*.json")):
        data = read(path)
        assert comparison_validity(data)["eligible_for_speedup"]
        assert data["decode_logprobs"] and data["graph"]
        for name, digest in data["source_sha256"].items():
            assert environment["source_sha256"][name] == digest
        expected_library = (
            None
            if data["variant"] == "native"
            else experiment["library_sha256"][
                "libpspkv-mixed-cube-previous.so" if data["variant"] == "previous_int8" else "libpspkv-mixed-cube.so"
            ]
        )
        assert data["library_sha256"] == expected_library
        task = path.name.split("-")[1]
        native = read(folder / f"quality-{task}-native.json")
        old = read(folder / f"quality-{task}-previous_int8.json")
        for key in ("input_tokens", "output_tokens", "batch", "splits", "kv_bytes", "prompt_sha256"):
            assert data[key] == old[key] == native[key], (path, key)
        equal_native, equal_old = 0, 0
        mean_deltas, absolute_deltas, maximum_deltas = [], [], []
        finite = True
        for actual, expected, stock in zip(data["records"], old["records"], native["records"], strict=True):
            equal_native += actual["tokens"] == stock["tokens"]
            equal_old += actual["tokens"] == expected["tokens"]
            observed = actual["decode_nll"][0]["token_nll"][1:]
            reference = expected["decode_nll"][0]["token_nll"][1:]
            assert len(observed) == len(reference) == 191
            finite = finite and all(math.isfinite(value) for value in observed + reference)
            if actual["tokens"] == expected["tokens"] and finite:
                differences = [a - b for a, b in zip(observed, reference, strict=True)]
                mean_deltas.append(abs(statistics.mean(differences)))
                absolute_deltas.append(statistics.mean(abs(x) for x in differences))
                maximum_deltas.append(max(abs(x) for x in differences))
        mean_delta = max(mean_deltas) if mean_deltas else None
        absolute_delta = max(absolute_deltas) if absolute_deltas else None
        rows.append(
            dict(
                task=task,
                variant=data["variant"],
                rounds=len(data["records"]),
                output=data["output_tokens"],
                equal_native_rounds=equal_native,
                equal_old_rounds=equal_old,
                finite_decode_nll=finite,
                max_abs_mean_nll_delta=mean_delta,
                max_mean_abs_token_nll_delta=absolute_delta,
                max_abs_token_nll_delta=max(maximum_deltas) if maximum_deltas else None,
                quality_gate_passed=bool(
                    finite
                    and equal_old == len(data["records"])
                    and mean_delta is not None
                    and mean_delta <= 1e-4
                    and absolute_delta <= 1e-3
                ),
            )
        )
    assert len(rows) == 9
    csv_save(folder / "quality-summary.csv", rows)


def profiles(folder):
    rows = []
    for profile in sorted(folder.glob("profiles-b*")):
        for path in sorted(profile.rglob("kernel_details.csv")):
            mode = path.relative_to(profile).parts[1]
            grouped = {}
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    grouped.setdefault(row["Name"], []).append(row)
            for name, records in grouped.items():
                result = dict(
                    batch=int(profile.name.removeprefix("profiles-b")),
                    mode=mode,
                    name=name,
                    samples=len(records),
                )
                for field in (
                    "Duration(us)",
                    "aic_mac_ratio",
                    "aic_mte2_ratio",
                    "aiv_vec_ratio",
                    "aiv_scalar_ratio",
                    "aiv_mte2_ratio",
                    "aiv_mte3_ratio",
                    "aic_mte2_time(us)",
                    "aiv_mte2_time(us)",
                    "aiv_mte3_time(us)",
                ):
                    values = [float(r[field]) for r in records if r.get(field) not in (None, "", "N/A")]
                    result[field] = statistics.mean(values) if values else None
                rows.append(result)
    assert len({(r["batch"], r["mode"]) for r in rows}) == 10
    (folder / "profile-summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def short_audit():
    folder = ROOT / "short-audit"
    assert (folder / "exit-code").read_text().strip() == "0"
    environment = sources(folder)
    rows = []
    for variant in ("optimized_int8", "previous_int8"):
        data = read(folder / f"short-{variant}.json")
        assert comparison_validity(data)["eligible_for_speedup"]
        assert data["input_tokens"] == 512 and data["batch"] == 1 and len(data["records"]) == 5
        assert data["graph"] and not data["decode_logprobs"]
        experiment = read(ROOT / "experiment.json")
        library = "libpspkv-mixed-cube.so" if variant == "optimized_int8" else "libpspkv-mixed-cube-previous.so"
        assert data["library_sha256"] == experiment["library_sha256"][library]
        for name, digest in data["source_sha256"].items():
            assert environment["source_sha256"][name] == digest
        samples = [r["decode_seconds"] for r in data["records"]]
        rows.append(dict(variant=variant, **data["summary_median"], decode_samples_seconds=samples))
    new = read(folder / "short-optimized_int8.json")
    old = read(folder / "short-previous_int8.json")
    assert new["prompt_sha256"] == old["prompt_sha256"]
    assert all(a["tokens"] == b["tokens"] for a, b in zip(new["records"], old["records"], strict=True))
    csv_save(folder / "short-summary.csv", rows)
    return rows


def main():
    folder = ROOT / "main"
    experiment = read(ROOT / "experiment.json")
    revision = experiment["accepted_revision"]
    assert (folder / f"screen-r{revision}-exit-code").read_text().strip() == "0"
    assert (folder / "accepted-exit-code").read_text().strip() == "0"
    assert (folder / "model-final-exit-code").read_text().strip() == "0"
    assert (ROOT / "quality/exit-code").read_text().strip() == "0"
    generic = read(folder / f"verify-r{revision}-full.json")
    assert len(generic["checks"]) >= 4096
    focused = read(folder / f"group-r{revision}-exact-full.json")
    assert focused["passed"] and all(case["max_abs_old"] == 0 for case in focused["checks"])
    replay = read(folder / f"group-r{revision}-replay.json")
    assert replay["passed"]
    poisoned = [case for case in replay["records"] if case.get("old_page_controls_poisoned_and_untouched")]
    assert poisoned
    models(folder)
    audits(folder)
    micro(folder)
    quality(ROOT / "quality")
    profiles(folder)
    short_rows = short_audit()
    with (folder / "model-summary.csv").open() as stream:
        model_rows = list(csv.DictReader(stream))
    with (folder / "audit-summary.csv").open() as stream:
        audit_rows = list(csv.DictReader(stream))
    with (ROOT / "quality/quality-summary.csv").open() as stream:
        quality_rows = list(csv.DictReader(stream))
    assert all(row["equal_native_rounds"] == row["rounds"] for row in model_rows + audit_rows)
    indexed = {(int(row["batch"]), int(row["input"]), row["variant"]): row for row in model_rows}
    matrix = []
    for batch, length in ((1, 512), (1, 32768), (8, 512), (8, 32768)):
        old, new, native, fp16 = [
            indexed[batch, length, name] for name in ("previous_int8", "optimized_int8", "native", "optimized_fp16")
        ]
        matrix.append(
            dict(
                batch=batch,
                input=length,
                old_total_seconds=float(old["total_seconds"]),
                new_total_seconds=float(new["total_seconds"]),
                native_total_seconds=float(native["total_seconds"]),
                old_decode_seconds=float(old["decode_seconds"]),
                new_decode_seconds=float(new["decode_seconds"]),
                native_decode_seconds=float(native["decode_seconds"]),
                fp16_decode_seconds=float(fp16["decode_seconds"]),
                total_reduction_pct=100 * (1 - float(new["total_seconds"]) / float(old["total_seconds"])),
                decode_reduction_pct=100 * (1 - float(new["decode_seconds"]) / float(old["decode_seconds"])),
                total_slower_than_native_pct=100 * (float(new["total_seconds"]) / float(native["total_seconds"]) - 1),
            )
        )
    result = dict(
        matrix=matrix,
        main_models=len(model_rows),
        inverse_models=len(audit_rows),
        quality=quality_rows,
        validation_checks=len(generic["checks"]),
        focused_exact_checks=len(focused["checks"]),
        replay_mutations=len(replay["records"]),
        poisoned_page_control_cases=len(poisoned),
        experiment=experiment,
        short_audit=short_rows,
    )
    inverse = []
    for batch in (1, 8):
        cases = {row["variant"]: row for row in audit_rows if int(row["batch"]) == batch}
        old, new = cases["previous_int8"], cases["optimized_int8"]
        inverse.append(
            dict(
                batch=batch,
                decode_reduction_pct=100 * (1 - float(new["decode_seconds"]) / float(old["decode_seconds"])),
                total_reduction_pct=100 * (1 - float(new["total_seconds"]) / float(old["total_seconds"])),
            )
        )
    result["inverse"] = inverse
    result["stable_long_total_gain_established"] = all(
        row["total_reduction_pct"] >= 0.5 and row["decode_reduction_pct"] >= 1.0 for row in inverse
    ) and all(
        row["total_reduction_pct"] >= 0.5 and row["decode_reduction_pct"] >= 1.0
        for row in matrix
        if row["input"] == 32768
    )
    result["quality_gate_passed"] = all(
        row["quality_gate_passed"] == "True" for row in quality_rows if row["variant"] == "optimized_int8"
    )
    result["recommendation"] = (
        "Keep group2; candidate remains experimental."
        if not (result["stable_long_total_gain_established"] and result["quality_gate_passed"])
        else "Use "
        + experiment["new_preset"]
        + " only for the tested long-input settings; retain scenario-specific selection."
    )
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("Verified pipeline source/library provenance, 20 model controls, inverse audit and regressions.")


if __name__ == "__main__":
    main()

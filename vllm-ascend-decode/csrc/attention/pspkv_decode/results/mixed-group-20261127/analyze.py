"""Rebuild full grouped-attention comparisons from retained measurements."""

import csv
import hashlib
import json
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
    with tarfile.open(ROOT / "source-closure.tar.gz") as archive:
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
    required |= {(b, 32768, v) for b in (1, 8) for v in ("grouped_serial_fp16", "grouped_serial_int8")}
    assert observed == required
    csv_save(folder / "model-summary.csv", rows)
    (folder / "COMPARISON.md").write_text(model_comparison(folder))


def audits(folder):
    rows = []
    for path in sorted(folder.glob("audit-*.json")):
        data = read(path)
        main = read(folder / path.name.replace("audit-", "model-"))
        assert comparison_validity(data)["eligible_for_speedup"], path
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
    for path in sorted(folder.glob("kernel-s*.json")):
        for data in read(path)["records"]:
            ms = data["ms"]
            old = ms["selected_int8_pair_qk_pv_vscale_warm"]
            for name in ("group2_serial", "group2"):
                mode = "selected_int8_pair_qk_pv_" + name
                diagnostics = data["diagnostics"][mode]
                assert not diagnostics["status_nonzero"] and not diagnostics["budget_violation"]
                if name == "group2_serial":
                    assert diagnostics["grouped_qk_joined"] == diagnostics["grouped_pv_joined"] == 0
                elif data["input_tokens"] >= 32768:
                    assert diagnostics["grouped_qk_joined"] > 0 and diagnostics["grouped_pv_joined"] > 0
                rows.append(
                    dict(
                        batch=data["batch"],
                        input=data["input_tokens"],
                        splits=data["splits"],
                        optimization=name,
                        old_ms=old,
                        new_ms=ms[mode],
                        reduction_pct=100 * (1 - ms[mode] / old),
                        matched_fp16_ms=ms["same_cube_fp16_" + name],
                        samples_ms=json.dumps(data["samples_ms"][mode]),
                        **{k: v for k, v in diagnostics.items() if k.startswith("grouped_")},
                    )
                )
    assert len(rows) == 24
    csv_save(folder / "micro-summary.csv", rows)


def quality(folder):
    sources(folder)
    rows = []
    for path in sorted(folder.glob("quality-*.json")):
        data = read(path)
        assert comparison_validity(data)["eligible_for_speedup"]
        task = path.name.split("-")[1]
        native = read(folder / f"quality-{task}-native.json")
        old = read(folder / f"quality-{task}-previous_int8.json")
        rows.append(
            dict(
                task=task,
                variant=data["variant"],
                rounds=len(data["records"]),
                output=data["output_tokens"],
                equal_native_rounds=sum(
                    r["tokens"] == n["tokens"] for r, n in zip(data["records"], native["records"], strict=True)
                ),
                equal_old_rounds=sum(
                    r["tokens"] == o["tokens"] for r, o in zip(data["records"], old["records"], strict=True)
                ),
                repeated_4gram_fraction=statistics.mean(x for r in data["records"] for x in r["repetition_4gram"]),
            )
        )
    assert len(rows) == 6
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
                    batch=int(profile.name.removeprefix("profiles-b")), mode=mode, name=name, samples=len(records)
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
    assert len({(r["batch"], r["mode"]) for r in rows}) == 12
    (folder / "profile-summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    folder = ROOT / "main"
    assert (folder / "validation-exit-code").read_text().strip() == "0"
    assert (folder / "model-exit-code").read_text().strip() == "0"
    assert (ROOT / "quality/exit-code").read_text().strip() == "0"
    assert len(read(folder / "verify-full.json")["checks"]) == 3840
    focused = read(folder / "group-full.json")
    assert focused["passed"] and len(focused["checks"]) == 360
    models(folder)
    audits(folder)
    micro(folder)
    quality(ROOT / "quality")
    profiles(folder)
    print("Verified grouped attention source/library provenance, 24 model controls, inverse audit and regressions.")


if __name__ == "__main__":
    main()

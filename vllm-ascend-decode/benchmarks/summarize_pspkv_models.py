# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Export the measured model matrix without filling missing measurements."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

MODEL_CASES = (
    ("qwen3-06b", "Qwen3-0.6B"),
    ("qwen3-17b", "Qwen3-1.7B"),
    ("qwen25-15b", "Qwen2.5-1.5B"),
    ("qwen3-4b", "Qwen3-4B"),
)


def validate_measurements(base, quant, require_writer=False):
    for data in (base, quant):
        if not data.get("complete"):
            raise ValueError("Incomplete measurement")
        for record in data["records"]:
            prefill, decode, total = (record[name] for name in ("prefill_seconds", "decode_seconds", "total_seconds"))
            if not all(math.isfinite(x) and x >= 0 for x in (prefill, decode, total)) or total == 0:
                raise ValueError("Nonfinite or invalid latency")
            if not math.isclose(prefill + decode, total, abs_tol=1e-7, rel_tol=1e-7):
                raise ValueError("Phase times do not sum to total")
            if any(len(tokens) != data["output_tokens"] for tokens in record["tokens"]):
                raise ValueError("Mismatched output work")
    if not quant["custom_decode_calls"] or any(
        not row["counts"] or any(count <= 0 for count in row["counts"]) for row in quant["custom_decode_calls"]
    ):
        raise ValueError("Missing timed custom kernel execution evidence")
    if require_writer:
        attention = {row["round"]: row["counts"] for row in quant["custom_decode_calls"]}
        writes = {row["round"]: row["counts"] for row in quant.get("custom_writer_calls", [])}
        if not writes or writes != attention:
            raise ValueError("Missing or inconsistent fused writer execution evidence")


def sample_stdev(records, metric):
    return statistics.stdev(r[metric] * 1000 for r in records) if len(records) > 1 else None


def summarize(root, implementation="original"):
    rows, checks = [], []
    for slug, name in MODEL_CASES:
        paths = [root / slug / precision / "models.json" for precision in ("fp16", "int8")]
        if not all(path.exists() for path in paths):
            print(f"MISSING: {name}: {[str(p) for p in paths if not p.exists()]}", flush=True)
            continue
        base, quant = [json.loads(path.read_text()) for path in paths]
        for field in ("prompt_sha256", "input_tokens", "output_tokens", "batch", "controls"):
            if base[field] != quant[field]:
                raise ValueError(f"Unmatched controls: {name}: {field}")
        expected = "optimized_fused_write" if implementation == "optimized" else "original"
        if quant.get("custom_implementation", "original") != expected:
            raise ValueError(f"Wrong kernel implementation: {name}: expected {expected}")
        custom_mode = "optimized_c8_decode" if implementation == "optimized" else "custom_c8_decode"
        validate_measurements(base, quant, require_writer=implementation == "optimized")
        samples = {
            mode: [r for r in data["records"] if r["mode"] == mode]
            for data, mode in ((base, "stock_fp16"), (quant, "stock_c8_fia"), (quant, custom_mode))
        }
        for label, metric in (
            ("prefill / TTFT", "prefill_seconds"),
            ("decode (63 steps)", "decode_seconds"),
            ("total", "total_seconds"),
        ):
            measured = {mode: statistics.mean(r[metric] for r in records) * 1000 for mode, records in samples.items()}
            raw, fia, custom = (measured[mode] for mode in ("stock_fp16", "stock_c8_fia", custom_mode))
            rows.append(
                dict(
                    model=name,
                    phase=label,
                    fp16_ms=raw,
                    int8_fia_ms=fia,
                    int8_custom_ms=custom,
                    reduction_vs_fp16_pct=100 * (1 - custom / raw),
                    reduction_vs_int8_fia_pct=100 * (1 - custom / fia),
                    fp16_stdev_ms=sample_stdev(samples["stock_fp16"], metric),
                    custom_stdev_ms=sample_stdev(samples[custom_mode], metric),
                )
            )
        checks.append(
            dict(
                model=name,
                int8_fia_custom_equal=quant["stock_vs_custom_equal"],
                fp16_custom_equal=[r["tokens"] == samples["stock_fp16"][0]["tokens"] for r in samples[custom_mode]],
                timed_custom_calls=quant["custom_decode_calls"],
                calibration=quant["calibration"],
                custom_implementation=expected,
                timed_writer_calls=quant.get("custom_writer_calls", []),
            )
        )
    custom_label = "Optimized INT8" if implementation == "optimized" else "Custom INT8"
    header = f"| Model | Phase | FP16 KV ms | INT8 FIA ms | {custom_label} ms | vs FP16 | vs INT8 FIA |"
    lines = [header, "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['phase']} | {row['fp16_ms']:.2f} | "
            f"{row['int8_fia_ms']:.2f} | {row['int8_custom_ms']:.2f} | "
            f"{row['reduction_vs_fp16_pct']:+.2f}% | {row['reduction_vs_int8_fia_pct']:+.2f}% |"
        )
    table = "\n".join(lines)
    print(table, flush=True)
    print("Positive percentage = latency reduction. 64 outputs = 1 prefill token + 63 decode steps.", flush=True)
    print("FP16 model; B=1; 512 input tokens; block=128; eager in all modes; means of measured rounds.", flush=True)
    print(
        "Prefill/TTFT includes frontend through first CPU-visible token; total excludes model loading/warmup.",
        flush=True,
    )
    print(
        "INT8 fixture is uncalibrated; token equality against C8/FIA does not prove original model quality.", flush=True
    )
    for check in checks:
        print("QUALITY_CHECK", json.dumps(check), flush=True)
    (root / "comparison.md").write_text(table + "\n")
    (root / "comparison.json").write_text(
        json.dumps(dict(implementation=implementation, rows=rows, checks=checks), indent=2) + "\n"
    )
    if rows:
        with (root / "comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return len(checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--decode-samples", action="store_true")
    parser.add_argument("--implementation", choices=("original", "optimized"), default="original")
    args = parser.parse_args()
    completed = summarize(args.root, implementation=args.implementation)
    if completed != len(MODEL_CASES):
        raise SystemExit(f"Incomplete: {completed}/{len(MODEL_CASES)} models measured")
    if args.decode_samples:
        decode_samples(args.root)


def decode_samples(root):
    # Optional, untimed tokenizer-only decoding; no model/device is created.
    from tokenizers import Tokenizer

    samples = []
    for slug, name in MODEL_CASES:
        for precision in ("fp16", "int8"):
            data = json.loads((root / slug / precision / "models.json").read_text())
            tokenizer = Tokenizer.from_file(str(Path(data["model"]) / "tokenizer.json"))
            for mode in sorted({r["mode"] for r in data["records"]}):
                record = next(r for r in data["records"] if r["mode"] == mode)
                text = tokenizer.decode(record["tokens"][0], skip_special_tokens=False)
                samples.append(dict(model=name, mode=mode, text=text))
                print("GENERATION_SAMPLE", json.dumps(samples[-1], ensure_ascii=False), flush=True)
    (root / "generation_samples.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

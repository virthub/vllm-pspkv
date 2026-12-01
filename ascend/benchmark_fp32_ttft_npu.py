# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run live FP32/FP16-KV latency comparisons and print terminal tables.

Use a uv-managed torch-npu environment. --dry-run needs only the standard
library. All timings are process-local, excluding model loading and HTTP.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from analyze_fp32_output_sweep import distribution, summarize

HERE = Path(__file__).resolve().parent
METRICS = ("ttft_seconds", "prefill_compute_seconds", "decode_seconds", "total_seconds")


def csv_ints(value):
    values = sorted({int(n) for n in value.split(",")})
    if not values or min(values) < 1:
        raise argparse.ArgumentTypeError("expected positive comma-separated integers")
    return values


def checkpoints(requested, maximum):
    return sorted({n for n in requested if n <= maximum} | {maximum})


def make_plan(args):
    cases = []
    if not args.skip_smoke or args.phase == "smoke":
        cases.append(
            dict(
                name="smoke",
                phase="smoke",
                length=135,
                batch=1,
                outputs=16,
                checkpoints=[8, 16],
                tile=64,
                rounds=1,
            )
        )
    if args.phase in ("all", "batch"):
        for batch in args.batches:
            cases.append(
                dict(
                    name=f"batch-b{batch}",
                    phase="batch",
                    length=args.batch_input,
                    batch=batch,
                    outputs=args.batch_outputs,
                    checkpoints=checkpoints(args.batch_checkpoints, args.batch_outputs),
                    tile=args.batch_query_tile,
                    rounds=args.rounds,
                )
            )
    if args.phase in ("all", "long"):
        cases.append(
            dict(
                name="long-output",
                phase="long",
                length=args.long_input,
                batch=1,
                outputs=args.long_outputs,
                checkpoints=checkpoints(args.long_checkpoints, args.long_outputs),
                tile=args.long_query_tile,
                rounds=args.rounds,
            )
        )
    for case in cases:
        case["capacity"] = (case["length"] + case["outputs"] + 127) // 128 * 128
    return cases


def run_child(command, log_path, label, echo_records=True):
    print(f"\n[{label}] running; log={log_path}", flush=True)
    with (
        log_path.open("w") as log,
        subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as child,
    ):
        for line in child.stdout:
            log.write(line)
            log.flush()
            if echo_records and line.startswith("{") and len(line) < 2500:
                print(line.rstrip(), flush=True)
        code = child.wait()
    if code:
        raise RuntimeError(f"{label} failed (exit {code}); inspect {log_path}")


def tune(args, case):
    splits = dict(fp32_cube=args.fp32_splits, fp16_cube=args.fp16_splits)
    if case["phase"] == "smoke":
        return dict(fp32_cube=4, fp16_cube=4), None
    if args.no_tune:
        return splits, None
    # Middle generated token, including its partially filled final tile.
    effective = case["length"] + (case["outputs"] - 1) // 2
    output = args.output_dir / f"{case['name']}-tuning.json"
    command = [
        sys.executable,
        str(HERE / "check_fp32_vector_npu.py"),
        "--library",
        str(args.cube_library),
        "--backend",
        "cube",
        "--benchmark",
        "--eager-benchmark",
        "--benchmark-cases",
        f"{effective}:{case['batch']}",
        "--benchmark-extra-capacity",
        str(case["capacity"] - effective),
        "--benchmark-splits",
        ",".join(map(str, range(1, 33))),
        "--output",
        str(output),
    ]
    run_child(command, output.with_suffix(".log"), case["name"] + " tuning", False)
    report = json.loads(output.read_text())
    if not report.get("passed"):
        raise RuntimeError(f"Incomplete tuning: {output}")
    row = report["cases"][0]
    best = {}
    for mode, dtype in (("fp32_cube", "torch.float32"), ("fp16_cube", "torch.float16")):
        item = min(
            (m for m in row["modes"] if m["dtype"] == dtype),
            key=lambda m: m["timing"]["median_ms"],
        )
        splits[mode] = item["splits"]
        best[mode] = item["timing"]["median_ms"]
    best["fp32_torch"] = row["torch_fp32_grouped_bmm"]["median_ms"]
    print(f"[{case['name']}] selected splits={splits}, kernel_ms={best}", flush=True)
    return splits, best


def validate_report(report, case):
    if not report.get("complete") or report.get("allow_hf32"):
        raise ValueError("Run incomplete or HF32 enabled")
    if not report.get("linear_low_bits_check_passed"):
        raise ValueError("Strict FP32 linear check did not pass")
    if report.get("ttft_policy") != "first CPU token after cache conversion":
        raise ValueError("TTFT policy does not match this experiment")
    rows = [r for r in report["cases"] if not r["warmup"]]
    for row in rows:
        if (row["input_tokens"], row["batch"], row["output_tokens"]) != (
            case["length"],
            case["batch"],
            case["outputs"],
        ):
            raise ValueError("Requested shape and measured shape differ")
        if "ttft_seconds" not in row:
            raise ValueError(
                "Missing fresh TTFT measurement; historical logs cannot supply it"
            )
        if (
            abs(row["ttft_seconds"] + row["decode_seconds"] - row["total_seconds"])
            > 1e-6
        ):
            raise ValueError("TTFT + decode != total")
        expected = sum(
            row[m]
            for m in (
                "prefill_compute_seconds",
                "cache_conversion_seconds",
                "first_token_transfer_seconds",
            )
        )
        if abs(row["ttft_seconds"] - expected) > 1e-6:
            raise ValueError("TTFT stage accounting failed")
        for point in row["decode_checkpoints"]:
            if (
                abs(
                    point["total_seconds"]
                    - point["decode_seconds"]
                    - row["ttft_seconds"]
                )
                > 1e-6
            ):
                raise ValueError("Checkpoint stage accounting failed")
    hashes = {r["prompt_token_sha256"] for r in rows}
    if len(hashes) != 1:
        raise ValueError("Input tokens differ between modes or repetitions")
    return rows


def summarize_metrics(report, case):
    rows = validate_report(report, case)
    result = summarize(report)
    for point in result["results"]:
        for mode, data in point["modes"].items():
            rs = [r for r in rows if r["mode"] == mode]
            for metric in ("ttft_seconds", "prefill_compute_seconds"):
                data[metric] = distribution([r[metric] for r in rs])
            if point["output_tokens"] == case["outputs"]:
                # Include final full-output CPU transfer, not just the last checkpoint.
                for metric in ("decode_seconds", "total_seconds"):
                    data[metric] = distribution([r[metric] for r in rs])
                data["decode_plus_conversion_seconds"] = distribution(
                    [r["decode_seconds"] + r["cache_conversion_seconds"] for r in rs]
                )
            data["cache_conversion_seconds"] = distribution(
                [r["cache_conversion_seconds"] for r in rs]
            )
        for key in list(point):
            if key.endswith(
                (
                    "_mean_latency_reduction",
                    "_paired_latency_reductions",
                    "_reference_mode",
                )
            ):
                del point[key]
        point["comparison"] = {}
        for metric in METRICS:
            baseline = min(
                result["fp32_control_modes"],
                key=lambda mode: point["modes"][mode][metric]["mean"],
            )
            base = point["modes"][baseline][metric]
            quant = point["modes"][result["candidate_mode"]][metric]
            point["comparison"][metric] = dict(
                baseline_mode=baseline,
                fp32_seconds=base["mean"],
                fp16_seconds=quant["mean"],
                reduction_percent=100 * (1 - quant["mean"] / base["mean"]),
                paired_reduction_percent=[
                    100 * (1 - q / b) for b, q in zip(base["values"], quant["values"])
                ],
            )
    result.update(
        name=case["name"],
        phase=case["phase"],
        prompt_token_sha256=rows[0]["prompt_token_sha256"],
        ttft_policy=report["ttft_policy"],
    )
    return result


def print_table(headers, rows):
    text_rows = [[str(v) for v in row] for row in rows]
    widths = [
        max(len(h), *(len(r[i]) for r in text_rows)) for i, h in enumerate(headers)
    ]
    fmt = " | ".join(f"{{:<{width}}}" for width in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * width for width in widths))
    for row in text_rows:
        print(fmt.format(*row))


def print_results(results):
    if not results:
        return
    print("\nTimes: seconds. Positive delta = FP16 latency reduction.")
    print("Each FP32 metric uses the fastest measured FP32 control for that metric.")
    print(
        "TTFT includes KV conversion and first CPU token; excludes model loading/HTTP."
    )
    print("Input is pre-tokenized and already on NPU when the timed request starts.")
    for title, metrics in (
        ("TOTAL METRICS", ("ttft_seconds", "total_seconds")),
        ("PREFILL / DECODE", ("prefill_compute_seconds", "decode_seconds")),
    ):
        print(f"\n{title}")
        headers = ["Case", "Input", "B", "Out"]
        for metric in metrics:
            short = metric.replace("_compute", "").replace("_seconds", "")
            headers.extend([short + "32", short + "16", "delta%"])
        rows = []
        for result in results:
            for point in result["results"]:
                row = [
                    result["name"],
                    result["input_tokens"],
                    result["batch"],
                    point["output_tokens"],
                ]
                for metric in metrics:
                    c = point["comparison"][metric]
                    row.extend(
                        [
                            f"{c['fp32_seconds']:.3f}",
                            f"{c['fp16_seconds']:.3f}",
                            f"{c['reduction_percent']:+.2f}",
                        ]
                    )
                rows.append(row)
        print_table(headers, rows)
    print(
        "\nCheckpoint rows are cumulative prefixes of one generation, "
        "not independent requests."
    )
    print(
        "Prefill uses FP32 in both paths; small prefill/TTFT changes "
        "include run variation."
    )
    print("Output prefix equality (all requests and FP32 controls):")
    for result in results:
        equality = [
            f"{p['output_tokens']} tokens: "
            f"{sum(p['generated_prefix_equal_each_round'])}/{result['rounds']} rounds"
            for p in result["results"]
        ]
        print(f"  {result['name']}: " + "; ".join(equality))
    sys.stdout.flush()


def save_results(directory, results, failures, status):
    (directory / "summary.json").write_text(
        json.dumps(dict(status=status, results=results, failures=failures), indent=2)
        + "\n"
    )
    with (directory / "comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case",
                "input",
                "batch",
                "output",
                "metric",
                "fp32_mode",
                "fp32_seconds",
                "fp16_seconds",
                "latency_reduction_percent",
            ]
        )
        for result in results:
            for point in result["results"]:
                for metric, c in point["comparison"].items():
                    writer.writerow(
                        [
                            result["name"],
                            result["input_tokens"],
                            result["batch"],
                            point["output_tokens"],
                            metric,
                            c["baseline_mode"],
                            c["fp32_seconds"],
                            c["fp16_seconds"],
                            c["reduction_percent"],
                        ]
                    )


def experiment_command(args, case, splits, modes, output):
    command = [
        sys.executable,
        str(HERE / "fp32_model_experiment.py"),
        "--model",
        str(args.model),
        "--library",
        str(args.library),
        "--cube-library",
        str(args.cube_library),
        "--writer-library",
        str(args.writer_library),
        "--text",
        str(args.text),
        "--modes",
        ",".join(modes),
        "--reference-mode",
        modes[0],
        "--quantize-after-prefill",
        "--measure-ttft",
        "--prefill-query-tile",
        str(case["tile"]),
        "--cases",
        f"{case['length']}:{case['batch']}",
        "--outputs",
        str(case["outputs"]),
        "--output-checkpoints",
        ",".join(map(str, case["checkpoints"])),
        "--rounds",
        str(case["rounds"]),
        "--warmup-rounds",
        "0" if case["phase"] == "smoke" else "1",
        "--warmup-tokens",
        "4096",
        "--split-overrides",
        ",".join(f"{mode}:{n}" for mode, n in splits.items()),
        "--output",
        str(output),
    ]
    return command


def run_worker(args, plan):
    """Write raw measurements for one precision; comparison happens after merging."""
    state = dict(
        status="running", worker_mode=args.worker_mode, results=[], failures=[]
    )
    path = args.output_dir / "worker-results.json"
    try:
        for case in plan:
            splits, micro = tune(args, case)
            modes = ["fp16_cube"]
            if args.worker_mode == "fp32":
                modes = ["fp32_cube"]
                if case["phase"] != "long" or (
                    micro and micro["fp32_torch"] < micro["fp32_cube"]
                ):
                    modes.insert(0, "fp32_torch")
            output = args.output_dir / (case["name"] + ".json")
            command = experiment_command(args, case, splits, modes, output)
            run_child(command, output.with_suffix(".log"), case["name"])
            rows = validate_report(json.loads(output.read_text()), case)
            if len(rows) != len(modes) * case["rounds"]:
                raise ValueError("Missing worker measurements")
            state["results"].append(dict(case=case, selected_splits=splits))
            path.write_text(json.dumps(state, indent=2) + "\n")
        state["status"] = "complete"
    except Exception as exc:
        state["status"] = "failed"
        state["failures"].append(str(exc))
        raise
    finally:
        path.write_text(json.dumps(state, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("all", "long", "batch", "smoke"), default="all"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507"),
    )
    parser.add_argument(
        "--library", type=Path, default=Path("/run32/libfp32vector-v8.so")
    )
    parser.add_argument(
        "--cube-library", type=Path, default=Path("/run32/libfp32cube-v4.so")
    )
    parser.add_argument(
        "--writer-library", type=Path, default=Path("/run32/libfp32writer.so")
    )
    parser.add_argument("--text", type=Path, default=Path("/run32/text.txt"))
    parser.add_argument("--long-input", type=int, default=131072)
    parser.add_argument("--long-outputs", type=int, default=8192)
    parser.add_argument(
        "--long-checkpoints",
        type=csv_ints,
        default=csv_ints("512,1024,2048,4096,6144,8192"),
    )
    parser.add_argument("--batch-input", type=int, default=16384)
    parser.add_argument("--batch-outputs", type=int, default=1024)
    parser.add_argument("--batch-checkpoints", type=csv_ints, default=[512, 1024])
    parser.add_argument("--batches", type=csv_ints, default=[1, 2, 4, 8])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--long-query-tile", type=int, choices=(32, 64, 128, 256), default=256
    )
    parser.add_argument(
        "--batch-query-tile", type=int, choices=(32, 64, 128, 256), default=64
    )
    parser.add_argument("--fp32-splits", type=int, default=32)
    parser.add_argument("--fp16-splits", type=int, default=32)
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker-mode", choices=("fp32", "fp16"))
    args = parser.parse_args()
    if min(args.long_input, args.batch_input, args.rounds) < 1:
        parser.error("input lengths and rounds must be positive")
    if min(args.long_outputs, args.batch_outputs) < 2:
        parser.error("output lengths must be at least 2")
    if not 1 <= args.fp32_splits <= 32 or not 1 <= args.fp16_splits <= 32:
        parser.error("splits must be in [1,32]")
    plan = make_plan(args)
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    plan=plan,
                    tune_splits=not args.no_tune,
                    ttft_policy="first CPU token after cache conversion",
                ),
                indent=2,
            )
        )
        return
    for path in (
        args.model,
        args.library,
        args.cube_library,
        args.writer_library,
        args.text,
    ):
        if not path.exists():
            parser.error(f"Required resource does not exist: {path}")
    model_config = json.loads((args.model / "config.json").read_text())
    maximum = model_config.get("max_position_embeddings")
    if maximum and any(c["length"] + c["outputs"] > maximum for c in plan):
        parser.error(f"A requested context exceeds max_position_embeddings={maximum}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / (c["name"] + ".json")).exists() for c in plan):
        parser.error("Output already contains run data; select a new directory")
    provenance = dict(
        argv=sys.argv,
        python=sys.executable,
        plan=plan,
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                HERE / "fp32_model_experiment.py",
                HERE / "check_fp32_vector_npu.py",
                HERE / "analyze_fp32_output_sweep.py",
            )
        },
        resource_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                args.library,
                args.cube_library,
                args.writer_library,
                args.text,
                args.model / "config.json",
            )
        },
        prompt_replication="identical token input in every sequence and mode",
        timing_scope="process-local model execution; tokenization, initial input "
        "transfer, model loading and HTTP excluded",
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    if args.worker_mode:
        run_worker(args, plan)
        return
    results, failures, hashes = [], [], {}
    for case in plan:
        try:
            splits, micro = tune(args, case)
            modes = ["fp32_cube", "fp16_cube"]
            if case["phase"] != "long" or (
                micro and micro["fp32_torch"] < micro["fp32_cube"]
            ):
                modes.insert(0, "fp32_torch")
            output = args.output_dir / (case["name"] + ".json")
            command = experiment_command(args, case, splits, modes, output)
            run_child(command, output.with_suffix(".log"), case["name"])
            result = summarize_metrics(json.loads(output.read_text()), case)
            old = hashes.setdefault(case["length"], result["prompt_token_sha256"])
            if old != result["prompt_token_sha256"]:
                raise ValueError(
                    "Same input length has different input tokens across batches"
                )
            result["selected_splits"] = splits
            results.append(result)
            print_results([result])
        except (RuntimeError, ValueError, OSError) as exc:
            failures.append(dict(case=case["name"], error=str(exc)))
            save_results(args.output_dir, results, failures, "failed")
            print(f"[FAILED] {case['name']}: {exc}", flush=True)
            if not args.keep_going:
                raise
        save_results(args.output_dir, results, failures, "running")
    save_results(
        args.output_dir,
        results,
        failures,
        "complete" if not failures else "completed_with_failures",
    )
    print("\nFINAL COMPARISON")
    print_results([r for r in results if r["phase"] != "smoke"] or results)
    print(f"\nSaved JSON, CSV and logs: {args.output_dir}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

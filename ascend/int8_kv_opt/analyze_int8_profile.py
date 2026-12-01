# SPDX-License-Identifier: Apache-2.0
"""Summarize NPU-only profiles of baseline FP16 KV vs INT8 KV (batch=1).

Reads the trace layout produced by profile_int8.py:
  <root>/<mode>-prefill/ASCEND_PROFILER_OUTPUT/
  <root>/<mode>-full/ASCEND_PROFILER_OUTPUT/
"""

import contextlib
import csv
import json
import pathlib
import sys
from collections import Counter, defaultdict

RATIO_COLS = (
    "aic_mac_ratio",
    "aic_scalar_ratio",
    "aic_mte1_ratio",
    "aic_mte2_ratio",
    "aic_fixpipe_ratio",
    "aiv_vec_ratio",
    "cube_utilization(%)",
)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def pick(row, *names):
    keys = {key.strip(): key for key in row}
    for name in names:
        if name in keys:
            return row[keys[name]]
    raise KeyError(f"none of {names} in {list(row)}")


def load_trace(root, mode, tag):
    trace_dir = root / f"{mode}-{tag}"
    bases = sorted(trace_dir.glob("*/ASCEND_PROFILER_OUTPUT"))
    base = bases[0] if bases else trace_dir / "ASCEND_PROFILER_OUTPUT"
    step = read_csv(base / "step_trace_time.csv")[0]
    op_rows = read_csv(base / "op_statistic.csv")
    kernel_rows = read_csv(base / "kernel_details.csv")
    return step, op_rows, kernel_rows


def op_totals(rows):
    cores = defaultdict(float)
    counts = Counter()
    by_op = defaultdict(float)
    for row in rows:
        us = float(pick(row, "Total Time(us)", "Total Time(μs)"))
        cores[pick(row, "Core Type")] += us
        counts[pick(row, "Core Type")] += int(pick(row, "Count"))
        by_op[pick(row, "OP Type")] += us
    return cores, counts, by_op


def kernel_totals(rows):
    engines = defaultdict(float)
    counts = Counter()
    weighted = {name: 0.0 for name in RATIO_COLS}
    total_duration = 0.0
    for row in rows:
        duration = float(pick(row, "Duration(us)", "Duration(μs)"))
        engines[pick(row, "Accelerator Core")] += duration
        counts[pick(row, "Accelerator Core")] += 1
        total_duration += duration
        for name in RATIO_COLS:
            with contextlib.suppress(TypeError, ValueError):
                weighted[name] += duration * float(row.get(name) or 0.0)
    ratios = {
        name: (value / total_duration if total_duration else 0.0)
        for name, value in weighted.items()
    }
    return engines, counts, ratios, total_duration


def summarize(step, op_rows, kernel_rows):
    cores, core_counts, by_op = op_totals(op_rows)
    engines, engine_counts, ratios, _ = kernel_totals(kernel_rows)
    step = {key.strip(): value for key, value in step.items()}
    return {
        "stage_ms": float(step["Stage"]) / 1e3,
        "computing_ms": float(step["Computing"]) / 1e3,
        "communication_ms": float(step["Communication(Not Overlapped)"]) / 1e3,
        "free_ms": float(step["Free"]) / 1e3,
        "bubble_ms": float(step.get("Bubble", 0.0)) / 1e3,
        "core_ms": {k: v / 1e3 for k, v in cores.items()},
        "core_counts": dict(core_counts),
        "engine_ms": {k: v / 1e3 for k, v in engines.items()},
        "engine_counts": dict(engine_counts),
        "op_ms": {k: v / 1e3 for k, v in by_op.items()},
        "weighted_ratios": ratios,
    }


def decode_of(full, prefill, steps):
    out = {}
    for key in ("stage_ms", "computing_ms", "communication_ms", "free_ms", "bubble_ms"):
        out[key] = (full[key] - prefill[key]) / steps
    out["core_ms"] = {
        k: (full["core_ms"].get(k, 0.0) - prefill["core_ms"].get(k, 0.0)) / steps
        for k in set(full["core_ms"]) | set(prefill["core_ms"])
    }
    out["engine_ms"] = {
        k: (full["engine_ms"].get(k, 0.0) - prefill["engine_ms"].get(k, 0.0)) / steps
        for k in set(full["engine_ms"]) | set(prefill["engine_ms"])
    }
    out["op_ms"] = {
        k: (full["op_ms"].get(k, 0.0) - prefill["op_ms"].get(k, 0.0)) / steps
        for k in set(full["op_ms"]) | set(prefill["op_ms"])
    }
    out["core_counts"] = {
        k: (full["core_counts"].get(k, 0) - prefill["core_counts"].get(k, 0)) / steps
        for k in set(full["core_counts"]) | set(prefill["core_counts"])
    }
    out["engine_counts"] = {
        k: (
            full["engine_counts"].get(k, 0) - prefill["engine_counts"].get(k, 0)
        ) / steps
        for k in set(full["engine_counts"]) | set(prefill["engine_counts"])
    }
    out["weighted_ratios"] = {}
    return out


def top(mapping, n=8):
    return {
        key: round(value, 3)
        for key, value in sorted(mapping.items(), key=lambda item: -item[1])[:n]
    }


def print_block(name, run):
    stage = run["stage_ms"]
    print(f"\n[{name}] stage={stage:.2f} ms")
    print(
        "  computing={:.2f} ({:.1f}%) communication={:.2f} ({:.1f}%) "
        "free={:.2f} ({:.1f}%)".format(
            run["computing_ms"], 100 * run["computing_ms"] / stage,
            run["communication_ms"], 100 * run["communication_ms"] / stage,
            run["free_ms"], 100 * run["free_ms"] / stage,
        )
    )
    for core, ms in sorted(run["engine_ms"].items(), key=lambda item: -item[1]):
        print(f"  engine {core:16s} {ms:8.2f} ms ({100 * ms / stage:5.1f}%)")
    print("  top ops:", top(run["op_ms"]))
    ratios = {
        key: round(value, 4)
        for key, value in run["weighted_ratios"].items()
        if value
    }
    print("  weighted ratios:", ratios)


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "profile")
    report = json.loads((root / "profile.json").read_text())
    steps = report["decode_steps"]
    modes = report["modes"]
    cases = {
        case["mode"]: case
        for case in report["cases"]
        if case["phase"] == "prefill"
    }
    fulls = {
        case["mode"]: case
        for case in report["cases"]
        if case["phase"] == "full"
    }
    runs = {}
    for mode in modes:
        pre_step, pre_ops, pre_kernels = load_trace(root, mode, "prefill")
        full_step, full_ops, full_kernels = load_trace(root, mode, "full")
        prefill = summarize(pre_step, pre_ops, pre_kernels)
        full = summarize(full_step, full_ops, full_kernels)
        decode = decode_of(full, prefill, steps)
        # Decode ratios are weighted from full/prefill kernel duration sums.
        runs[mode] = {
            "trace_timing": {
                "prefill": cases[mode]["prefill_seconds"],
                "full": fulls[mode]["total_seconds"],
                "decode_reference": fulls[mode]["decode_seconds"],
            },
            "prefill": prefill,
            "full": full,
            "decode_per_step": decode,
        }
        print_block(f"{mode} prefill", prefill)
        print_block(f"{mode} decode/step({steps})", decode)
        if mode in ("baseline", "int8_fused") and "baseline" in runs:
            base = runs["baseline"]
            print(f"\n[{mode} - baseline] prefill op deltas (ms):",
                  top({
                      key: prefill["op_ms"].get(key, 0.0)
                      - base["prefill"]["op_ms"].get(key, 0.0)
                      for key in set(prefill["op_ms"]) | set(base["prefill"]["op_ms"])
                  }, 10))
            print(f"[{mode} - baseline] decode/step op deltas (ms):",
                  top({
                      key: decode["op_ms"].get(key, 0.0)
                      - base["decode_per_step"]["op_ms"].get(key, 0.0)
                      for key in set(decode["op_ms"])
                      | set(base["decode_per_step"]["op_ms"])
                  }, 10))

    out = {
        "model": report["model"],
        "input": report["input"],
        "decode_steps": steps,
        "runs": runs,
        "notes": {
            "prefill_from": "outputs=1 trace",
            "decode_from": (
                "(outputs=1+decode_steps trace - outputs=1 trace)"
                "/decode_steps"
            ),
            "profiler_overhead": (
                "trace timings include Level1 profiling; use engine/op "
                "deltas, not wall clock"
            ),
        },
    }
    (root / "int8-profile-metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {root / 'int8-profile-metrics.json'}")


if __name__ == "__main__":
    main()

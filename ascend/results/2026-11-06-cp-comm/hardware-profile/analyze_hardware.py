# SPDX-License-Identifier: Apache-2.0
"""Summarize NPU device-engine time shares from Ascend profiler CSVs (CP=2 run)."""

import csv
import json
import pathlib
import sys
from collections import Counter, defaultdict

RUNS = {"prefill": "npuprof-out1", "prefill_plus_16": "npuprof-out17"}
# Same-session unprofiled decode step (06b-fp16-base in overlap/raw): 1794.15 ms / 31.
UNPROFILED_DECODE_STEP_MS = 1794.15 / 31


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load_run(root, name):
    base = root / name / "ascend-profile" / "rank0" / "ASCEND_PROFILER_OUTPUT"
    step = read_csv(base / "step_trace_time.csv")[0]
    op_rows = read_csv(base / "op_statistic.csv")
    kernel_rows = read_csv(base / "kernel_details.csv")
    timing = json.loads((root / name / "rank-0.json").read_text())["cases"][0]
    return base, step, op_rows, kernel_rows, timing


def core_totals(op_rows):
    totals = defaultdict(float)
    counts = Counter()
    by_op = defaultdict(float)
    for row in op_rows:
        us = float(row["Total Time(us)"])
        totals[row["Core Type"]] += us
        counts[row["Core Type"]] += int(row["Count"])
        by_op[row["OP Type"]] += us
    return totals, counts, by_op


def engine_totals(kernel_rows):
    totals = defaultdict(float)
    counts = Counter()
    for row in kernel_rows:
        totals[row["Accelerator Core"]] += float(row["Duration(us)"])
        counts[row["Accelerator Core"]] += 1
    return totals, counts


def intersect(values):
    return {k: values[k] for k in ("prefill", "prefill_plus_16")}


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
    runs = {}
    for label, name in RUNS.items():
        base, step, op_rows, kernel_rows, timing = load_run(root, name)
        cores, core_counts, by_op = core_totals(op_rows)
        engines, engine_counts = engine_totals(kernel_rows)
        runs[label] = dict(
            name=name,
            stage_ms=float(step["Stage"]) / 1e3,
            computing_ms=float(step["Computing"]) / 1e3,
            communication_ms=float(step["Communication(Not Overlapped)"]) / 1e3,
            free_ms=float(step["Free"]) / 1e3,
            bubble_ms=float(step["Bubble"]) / 1e3,
            timing=timing,
            core_ms={k: v / 1e3 for k, v in cores.items()},
            core_counts=dict(core_counts),
            engine_ms={k: v / 1e3 for k, v in engines.items()},
            engine_counts=dict(engine_counts),
            op_ms={k: v / 1e3 for k, v in by_op.items()},
        )
    pre = runs["prefill"]
    both = runs["prefill_plus_16"]
    steps = 16
    dec = {}
    for key in ("stage_ms", "computing_ms", "communication_ms", "free_ms"):
        dec[key] = (both[key] - pre[key]) / steps
    dec["core_ms"] = {
        k: (both["core_ms"].get(k, 0.0) - pre["core_ms"].get(k, 0.0)) / steps
        for k in set(pre["core_ms"]) | set(both["core_ms"])
    }
    dec["engine_ms"] = {
        k: (both["engine_ms"].get(k, 0.0) - pre["engine_ms"].get(k, 0.0)) / steps
        for k in set(pre["engine_ms"]) | set(both["engine_ms"])
    }
    dec["op_ms"] = {
        k: (both["op_ms"].get(k, 0.0) - pre["op_ms"].get(k, 0.0)) / steps
        for k in set(pre["op_ms"]) | set(both["op_ms"])
    }
    dec["stage_ms_unprofiled_ref"] = UNPROFILED_DECODE_STEP_MS
    dec["profiler_overhead_ms"] = dec["stage_ms"] - UNPROFILED_DECODE_STEP_MS
    dec["free_ms_normalized"] = dec["free_ms"] - dec["profiler_overhead_ms"]

    def shares(run):
        stage = run["stage_ms"]
        return {
            "computing": 100 * run["computing_ms"] / stage,
            "communication": 100 * run["communication_ms"] / stage,
            "free": 100 * run["free_ms"] / stage,
            "cores": {
                k: 100 * v / stage for k, v in sorted(run["core_ms"].items(), key=lambda kv: -kv[1])
            },
            "engines": {
                k: 100 * v / stage
                for k, v in sorted(run["engine_ms"].items(), key=lambda kv: -kv[1])
            },
        }

    out = {
        "runs": runs,
        "decode_per_step": dec,
        "shares": {
            "prefill": shares(pre),
            "prefill_plus_16": shares(both),
            "decode_per_step": {
                "computing": 100 * dec["computing_ms"] / dec["stage_ms_unprofiled_ref"],
                "communication": 100 * dec["communication_ms"] / dec["stage_ms_unprofiled_ref"],
                "free": 100 * dec["free_ms_normalized"] / dec["stage_ms_unprofiled_ref"],
                "cores": {
                    k: 100 * v / dec["stage_ms_unprofiled_ref"]
                    for k, v in sorted(dec["core_ms"].items(), key=lambda kv: -kv[1])
                },
            },
        },
        "notes": {
            "unprofiled_decode_step_ms": UNPROFILED_DECODE_STEP_MS,
            "profiler_overhead_ms": dec["profiler_overhead_ms"],
            "engine_shares_can_exceed_100": "AI CPU / mixed kernels overlap other engines",
        },
    }
    (pathlib.Path("hardware-metrics.json")).write_text(json.dumps(out, indent=2))

    def table(run, label):
        print(f"\n[{label}] stage={run['stage_ms']:.1f} ms")
        print(f"  computing={run['computing_ms']:.1f} ({100*run['computing_ms']/run['stage_ms']:.1f}%) "
              f"comm={run['communication_ms']:.1f} ({100*run['communication_ms']/run['stage_ms']:.1f}%) "
              f"free={run['free_ms']:.1f} ({100*run['free_ms']/run['stage_ms']:.1f}%)")
        for k, v in sorted(run["engine_ms"].items(), key=lambda kv: -kv[1]):
            print(f"  engine {k:16s} {v:8.1f} ms ({100*v/run['stage_ms']:5.1f}%)")
        print("  top ops:")
        for k, v in sorted(run["op_ms"].items(), key=lambda kv: -kv[1])[:8]:
            print(f"    {k[:56]:58s} {v:8.1f} ms")

    table(pre, "prefill (out=1)")
    table(both, "prefill + 16 decode steps")
    print(f"\n[decode per step] wall_profiled={dec['stage_ms']:.1f} ms, unprofiled_ref={dec['stage_ms_unprofiled_ref']:.1f} ms")
    print(f"  computing={dec['computing_ms']:.2f} comm={dec['communication_ms']:.2f} "
          f"free_profiled={dec['free_ms']:.2f} free_normalized={dec['free_ms_normalized']:.2f}")
    print("  cores:", {k: round(v, 2) for k, v in sorted(dec['core_ms'].items(), key=lambda kv: -kv[1])})
    print("  top ops:", {k: round(v, 2) for k, v in sorted(dec['op_ms'].items(), key=lambda kv: -kv[1])[:8]})


if __name__ == "__main__":
    main()

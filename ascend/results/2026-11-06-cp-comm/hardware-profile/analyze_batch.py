# SPDX-License-Identifier: Apache-2.0
"""Device-engine time shares vs decode batch size (CP=2, 0.6B, 2048 prefill)."""

import csv
import json
import pathlib
import statistics
from collections import Counter

# (prefill-run, decode-run, unprofiled-control, batch)
RUNS = {
    "batch1": ("batch1-prof1", "batch1-prof17", "batch1-control", 1),
    "batch8": ("npuprof-out1", "npuprof-out17", "../../overlap/raw/06b-fp16-base", 8),
    "batch32": ("batch32-prof1", "batch32-prof17", "batch32-control", 32),
}
DECODE_STEPS = 16


BASE = pathlib.Path("raw")


def prof_dir(run):
    return BASE / run / "ascend-profile" / "rank0" / "ASCEND_PROFILER_OUTPUT"


def step_trace(run):
    row = list(csv.DictReader(open(prof_dir(run) / "step_trace_time.csv")))[0]
    return {
        "stage_ms": float(row["Stage"]) / 1e3,
        "computing_ms": float(row["Computing"]) / 1e3,
        "communication_ms": float(row["Communication(Not Overlapped)"]) / 1e3,
        "free_ms": float(row["Free"]) / 1e3,
        "overlapped_ms": float(row["Overlapped"]) / 1e3,
    }


def core_totals(run):
    totals = Counter()
    for row in csv.DictReader(open(prof_dir(run) / "op_statistic.csv")):
        totals[row["Core Type"]] += float(row["Total Time(us)"]) / 1e3
    return dict(totals)


def control_decode_step(control):
    path = BASE / control / "rank-0.json"
    report = json.loads(path.read_text())
    case = report["cases"][0]
    return case["decode_seconds"] / 31 * 1e3, case["ttft_seconds"] * 1e3


def main():
    out = {"runs": {}, "decode_per_step": {}}
    print(f"{'batch':6s} {'prefill stage':>14s} {'pf comp%':>9s} {'pf comm%':>9s} {'pf free%':>9s}")
    for name, (pre, dec, control, batch) in RUNS.items():
        sp, sd = step_trace(pre), step_trace(dec)
        cfp, cfd = core_totals(pre), core_totals(dec)
        per = {k: (sd[k] - sp[k]) / DECODE_STEPS for k in sp}
        per_core = {
            k: (cfd.get(k, 0) - cfp.get(k, 0)) / DECODE_STEPS
            for k in set(cfp) | set(cfd)
        }
        unprof_step, control_ttft = control_decode_step(control)
        overhead = per["stage_ms"] - unprof_step
        out["runs"][name] = dict(
            batch=batch,
            prefill=sp,
            prefill_cores=cfp,
            decode_profiled_step=per,
            decode_cores=per_core,
            unprofiled_decode_step_ms=unprof_step,
            unprofiled_prefill_ms=control_ttft,
            profiler_overhead_ms=overhead,
        )
        # The profiler overhead lands either in Free (host-bound step) or inside
        # the HCCL task when the peer arrives late (batch=1). Normalize total wall
        # by subtracting it from Free first, then from Communication.
        free_norm = per["free_ms"] - overhead
        comm_norm = per["communication_ms"]
        if free_norm < 0:
            comm_norm += free_norm
            free_norm = 0.0
        d = out["decode_per_step"][name] = dict(
            batch=batch,
            wall_ms=unprof_step,
            computing_ms=per["computing_ms"],
            communication_ms=comm_norm,
            free_ms=free_norm,
            profiler_overhead_ms=overhead,
            cores=per_core,
        )
        d["compute_pct"] = 100 * d["computing_ms"] / d["wall_ms"]
        d["non_compute_pct"] = 100 - d["compute_pct"]
        d["per_request_step_ms"] = d["wall_ms"] / batch
        d["requests_per_s"] = batch / (d["wall_ms"] / 1e3)
        d["prefill_per_request_ms"] = control_ttft / batch
        print(
            f"{batch:<6d} {sp['stage_ms']:14.1f} {100*sp['computing_ms']/sp['stage_ms']:9.1f} "
            f"{100*sp['communication_ms']/sp['stage_ms']:9.1f} {100*sp['free_ms']/sp['stage_ms']:9.1f}"
        )
    print(f"\n{'batch':6s} {'decode/step':>11s} {'compute':>8s} {'comm':>7s} {'idle':>7s} {'compute%':>9s} {'req/step ms':>11s} {'req/s':>8s}")
    for name, d in out["decode_per_step"].items():
        print(
            f"{d['batch']:<6d} {d['wall_ms']:11.1f} {d['computing_ms']:8.1f} {d['communication_ms']:7.1f} "
            f"{d['free_ms']:7.1f} {d['compute_pct']:9.1f} {d['per_request_step_ms']:11.2f} {d['requests_per_s']:8.1f}"
        )
    print("\ndecode core per step (ms):")
    for name, d in out["decode_per_step"].items():
        print(" ", name, {k: round(v, 2) for k, v in sorted(d["cores"].items(), key=lambda kv: -kv[1])})
    pathlib.Path("batch-metrics.json").write_text(json.dumps(out, indent=2))
    print("\nwrote batch-metrics.json")


if __name__ == "__main__":
    main()

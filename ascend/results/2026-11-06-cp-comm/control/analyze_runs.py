#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Derive the CP=1 vs CP=2 control table for 2026-11-06.

Inputs are the four run directories downloaded from worker03, each produced by
/root/zhang/pspkv-cp-profile-20261105/source/run.sh with a fresh
PSPKV_CP_RESULTS directory.  Aggregation rule is the same one summarize.py uses:
per round pick the rank with the largest total_seconds, then average the rounds.
Request timings exclude model loading (startup is reported separately in
rank-*.json), so every number below is request time only.

Outputs metrics.json (machine readable) and the tables printed to stdout.
"""

import hashlib
import json
import pathlib
import statistics

HERE = pathlib.Path(__file__).resolve().parent
RUNS = {
    ("0.6B", 1): HERE / "06b-b8-2k-32-cp1",
    ("0.6B", 2): HERE / "06b-b8-2k-32-cp2",
    ("4B", 1): HERE / "4b-b8-1k-16-cp1",
    ("4B", 2): HERE / "4b-b8-1k-16-cp2",
}
MODELS = ("0.6B", "4B")
MODES = ("fp32", "fp16")
METRICS = ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
# 2026-11-05 CP=2 control (REPORT.zh-CN.md, raw/*-control/summary.json)
HISTORICAL_CP2 = {
    ("0.6B", "fp32"): {"ttft_seconds": 0.511107, "prefill_seconds": 0.509561,
                       "decode_seconds": 1.804173, "total_seconds": 2.315279},
    ("0.6B", "fp16"): {"ttft_seconds": 0.456084, "prefill_seconds": 0.454460,
                       "decode_seconds": 1.823973, "total_seconds": 2.280057},
    ("4B", "fp32"): {"ttft_seconds": 0.735309, "prefill_seconds": 0.733291,
                     "decode_seconds": 1.138338, "total_seconds": 1.873647},
    ("4B", "fp16"): {"ttft_seconds": 0.700425, "prefill_seconds": 0.698705,
                     "decode_seconds": 1.100161, "total_seconds": 1.800586},
}


def load_run(directory):
    reports = [json.loads(p.read_text()) for p in sorted(directory.glob("rank-*.json"))]
    summary = json.loads((directory / "summary.json").read_text())
    launch = json.loads((directory / "launch.json").read_text())
    return reports, summary, launch


def slowest_per_round(reports, mode):
    """Replicate summarize.py: one row per round = rank with largest total."""
    world = len(reports)
    rows = []
    for repeat in range(len(reports[0]["cases"]) // len({r["mode"] for r in reports[0]["cases"]})):
        peers = [
            next(c for c in r["cases"] if c["mode"] == mode and c["round"] == repeat)
            for r in reports
        ]
        assert len(peers) == world
        rows.append(max(peers, key=lambda r: r["total_seconds"]))
    return rows


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16]


def main():
    measured = {}
    derived = {}
    for model in MODELS:
        derived[model] = {}
        for mode in MODES:
            per_cp = {}
            for cp in (1, 2):
                directory = RUNS[model, cp]
                reports, summary, launch = load_run(directory)
                rows = slowest_per_round(reports, mode)
                ranks = [c for r in reports for c in r["cases"]
                         if c["mode"] == mode]
                entry = {
                    "run_dir": directory.name,
                    "physical_cards": launch["physical_cards"],
                    "world_size": reports[0]["world_size"],
                    "rounds": [
                        {
                            "round": row["round"],
                            "slowest_rank": row["rank"],
                            **{m: row[m] for m in METRICS},
                            "kv_sent_bytes": row["kv_sent_bytes"],
                            "collective_tensor_bytes": row["collective_tensor_bytes"],
                            "token_digest_rank0": token_digest(
                                next(c["token_ids"] for c in reports[0]["cases"]
                                     if c["mode"] == mode and c["round"] == row["round"])
                            ),
                        }
                        for row in rows
                    ],
                    "output_tokens": rows[0]["output_tokens"],
                    "mean": {m: statistics.mean(row[m] for row in rows) for m in METRICS},
                    "summary_matches": all(
                        abs(statistics.mean(row[m] for row in rows)
                            - summary["modes"][mode][m]) < 1e-12
                        for m in METRICS
                    ),
                    "per_rank_rounds": [
                        {"rank": r["rank"], "round": c["round"],
                         **{m: c[m] for m in METRICS}}
                        for r in reports for c in r["cases"] if c["mode"] == mode
                    ],
                    "per_rank_token_digests": sorted(
                        {c["round"]: token_digest(c["token_ids"])
                         for c in reports[0]["cases"] if c["mode"] == mode}.items()
                    ),
                    "ranks_token_equal": all(
                        c1["token_ids"] == c2["token_ids"]
                        for c1 in reports[0]["cases"] if c1["mode"] == mode
                        for c2 in reports[1]["cases"] if c2["mode"] == mode
                        and c1["round"] == c2["round"]
                    ) if len(reports) > 1 else None,
                    "local_kv_bytes_rank0": next(
                        c["local_kv_bytes"] for c in reports[0]["cases"]
                        if c["mode"] == mode
                    ),
                }
                per_cp[cp] = entry
            # Derived: CP=2 vs CP=1, plus profile-free prefill exposure estimate.
            d = {"per_cp": per_cp, "ratio_cp2_over_cp1": {},
                 "delta_seconds_cp2_minus_cp1": {},
                 "prefill_exposure_seconds": None,
                 "prefill_exposure_pct_of_cp1": None,
                 "decode_per_step_seconds": {}, "decode_delta_per_step_seconds": None,
                 "decode_delta_per_step_percent": None,
                 "tokens_equal_cp1_cp2": None}
            for m in METRICS:
                a = per_cp[1]["mean"][m]
                b = per_cp[2]["mean"][m]
                d["ratio_cp2_over_cp1"][m] = b / a
                d["delta_seconds_cp2_minus_cp1"][m] = b - a
            ideal_half = per_cp[1]["mean"]["prefill_seconds"] / 2.0
            d["prefill_exposure_seconds"] = per_cp[2]["mean"]["prefill_seconds"] - ideal_half
            d["prefill_exposure_pct_of_cp1"] = 100.0 * d["prefill_exposure_seconds"] / per_cp[1]["mean"]["prefill_seconds"]
            steps = per_cp[1]["output_tokens"] - 1
            for cp in (1, 2):
                d["decode_per_step_seconds"][cp] = per_cp[cp]["mean"]["decode_seconds"] / steps
            d["decode_steps"] = steps
            d["decode_delta_per_step_seconds"] = (
                d["decode_per_step_seconds"][2] - d["decode_per_step_seconds"][1])
            d["decode_delta_per_step_percent"] = 100.0 * d["decode_delta_per_step_seconds"] / d["decode_per_step_seconds"][1]
            d["tokens_equal_cp1_cp2"] = all(
                r1["token_digest_rank0"] == r2["token_digest_rank0"]
                for r1, r2 in zip(per_cp[1]["rounds"], per_cp[2]["rounds"])
            )
            derived[model][mode] = d
    # Historical CP=2 delta for the same shapes.
    historical = {}
    for model in MODELS:
        for mode in MODES:
            cp2 = derived[model][mode]["per_cp"][2]["mean"]
            historical[model, mode] = {
                m: 100.0 * (cp2[m] - HISTORICAL_CP2[model, mode][m]) / HISTORICAL_CP2[model, mode][m]
                for m in METRICS
            }
    out = {"runs": RUNS and {f"{k[0]}-cp{k[1]}": str(v.name) for k, v in RUNS.items()},
           "aggregation": "per round: rank with max total_seconds; then mean over 2 rounds; "
                          "request times exclude model loading",
           "measured": {f"{m}-cp{cp}": {mode: derived[m][mode]["per_cp"][cp] for mode in MODES}
                        for m in MODELS for cp in (1, 2)},
           "derived": derived,
           "historical_cp2": {f"{m}-{mode}": HISTORICAL_CP2[m, mode]
                              for m in MODELS for mode in MODES},
           "delta_vs_historical_cp2_percent": {f"{m}-{mode}": historical[m, mode]
                                               for m in MODELS for mode in MODES}}
    (HERE / "metrics.json").write_text(json.dumps(out, indent=2))

    # Print the tables used in RESULTS.zh-CN.md.
    for mode in MODES:
        print(f"\n### mode {mode}")
        print("model metric CP1 CP2 ratio delta_s exposure_s (prefill) hist_cp2_delta%")
        for model in MODELS:
            d = derived[model][mode]
            for m in METRICS:
                extra = ""
                if m == "prefill_seconds":
                    extra = f"{d['prefill_exposure_seconds']:+.4f}"
                print(f"{model} {m} {d['per_cp'][1]['mean'][m]:.6f} "
                      f"{d['per_cp'][2]['mean'][m]:.6f} {d['ratio_cp2_over_cp1'][m]:.4f} "
                      f"{d['delta_seconds_cp2_minus_cp1'][m]:+.6f} {extra}")
            print(f"{model} decode_per_step_s cp1={d['decode_per_step_seconds'][1]:.6f} "
                  f"cp2={d['decode_per_step_seconds'][2]:.6f} steps={d['decode_steps']} "
                  f"delta={d['decode_delta_per_step_seconds']:+.6f} "
                  f"({d['decode_delta_per_step_percent']:+.2f}%)")
            print(f"{model} tokens_equal_cp1_cp2={d['tokens_equal_cp1_cp2']} "
                  f"cp2_ranks_equal={d['per_cp'][2]['ranks_token_equal']}")
        print()
    for model in MODELS:
        for mode in MODES:
            pct = historical[model, mode]
            print(f"today CP2 vs 2026-11-05 CP2 {model} {mode}: " +
                  " ".join(f"{m}={pct[m]:+.2f}%" for m in METRICS))
    print("\nwrote", HERE / "metrics.json")


if __name__ == "__main__":
    main()

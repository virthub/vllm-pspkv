# SPDX-License-Identifier: Apache-2.0
"""Summarize the FP32/FP16 x no-overlap/overlap 2x2 A/B (CP=2, fp32 compute)."""

import json
import pathlib
import statistics
import sys

RUNS = [
    ("0.6B", "fp32", False, "06b-fp32-base"),
    ("0.6B", "fp32", True, "06b-fp32-ring"),
    ("0.6B", "fp16", False, "06b-fp16-base"),
    ("0.6B", "fp16", True, "06b-fp16-ring"),
    ("4B", "fp32", False, "4b-fp32-base"),
    ("4B", "fp32", True, "4b-fp32-ring"),
    ("4B", "fp16", False, "4b-fp16-base"),
    ("4B", "fp16", True, "4b-fp16-ring"),
]


def load(base, name):
    ranks = [json.loads((base / name / f"rank-{r}.json").read_text()) for r in (0, 1)]
    cases = [c for r in ranks for c in r["cases"]]
    per_round = {}
    for case in cases:
        per_round.setdefault(case["round"], []).append(case)
    keys = ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
    timing = {
        k: statistics.mean(
            max(v, key=lambda c: c["total_seconds"])[k] for v in per_round.values()
        )
        for k in keys
    }
    return dict(
        timing=timing,
        tokens=[[c["token_ids"] for c in v] for v in per_round.values()],
        ring_bytes={r["rank"]: r["cases"][0]["kv_sent_bytes"] for r in ranks},
        collective_bytes={
            r["rank"]: r["cases"][0]["collective_tensor_bytes"] for r in ranks
        },
    )


def main():
    base = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
    data = {}
    print(f"{'run':16s} {'ttft':>8s} {'prefill':>8s} {'decode':>9s} {'total':>9s}")
    for model, precision, overlap, name in RUNS:
        run = load(base, name)
        data[name] = dict(model=model, precision=precision, overlap=overlap, **run)
        t = run["timing"]
        print(
            f"{name:16s} {t['ttft_seconds']*1e3:8.2f} {t['prefill_seconds']*1e3:8.2f} "
            f"{t['decode_seconds']*1e3:9.2f} {t['total_seconds']*1e3:9.2f}"
        )
    summary = {}
    for model in ("0.6B", "4B"):
        b32 = data[f'{model.lower().replace("0.6b", "06b")}-fp32-base'] if model == "0.6B" else data["4b-fp32-base"]
        r32 = data[f'{model.lower().replace("0.6b", "06b")}-fp32-ring'] if model == "0.6B" else data["4b-fp32-ring"]
        b16 = data["06b-fp16-base"] if model == "0.6B" else data["4b-fp16-base"]
        r16 = data["06b-fp16-ring"] if model == "0.6B" else data["4b-fp16-ring"]
        ring_wire_ms = (b32["ring_bytes"][0] / 18.48e9) * 1e3
        d = {
            "fp32_base_ttft_ms": b32["timing"]["ttft_seconds"] * 1e3,
            "fp32_ring_ttft_ms": r32["timing"]["ttft_seconds"] * 1e3,
            "fp16_base_ttft_ms": b16["timing"]["ttft_seconds"] * 1e3,
            "fp16_ring_ttft_ms": r16["timing"]["ttft_seconds"] * 1e3,
            "ring_wire_ms_fp32": ring_wire_ms,
            "ring_wire_ms_fp16": ring_wire_ms / 2,
            "precision_gain_ms": (
                b32["timing"]["ttft_seconds"] - b16["timing"]["ttft_seconds"]
            )
            * 1e3,
            "overlap_gain_ms_fp32": (
                b32["timing"]["ttft_seconds"] - r32["timing"]["ttft_seconds"]
            )
            * 1e3,
            "overlap_gain_ms_fp16": (
                b16["timing"]["ttft_seconds"] - r16["timing"]["ttft_seconds"]
            )
            * 1e3,
            "combined_gain_ms": (
                b32["timing"]["ttft_seconds"] - r16["timing"]["ttft_seconds"]
            )
            * 1e3,
            "combined_gain_pct": 100
            * (b32["timing"]["ttft_seconds"] - r16["timing"]["ttft_seconds"])
            / b32["timing"]["ttft_seconds"],
            "tokens_all_equal": data["06b-fp32-base" if model == "0.6B" else "4b-fp32-base"]["tokens"]
            == data["06b-fp32-ring" if model == "0.6B" else "4b-fp32-ring"]["tokens"]
            == data["06b-fp16-base" if model == "0.6B" else "4b-fp16-base"]["tokens"]
            == data["06b-fp16-ring" if model == "0.6B" else "4b-fp16-ring"]["tokens"],
        }
        summary[model] = d
        print(f"\n[{model}] {json.dumps({k: round(v, 3) for k, v in d.items()})}")
    pathlib.Path("matrix-metrics.json").write_text(
        json.dumps({"runs": data, "summary": summary}, indent=2)
    )
    print("\nwrote matrix-metrics.json")


if __name__ == "__main__":
    main()

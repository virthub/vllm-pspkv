# SPDX-License-Identifier: Apache-2.0
"""Summarize the ring-overlap / stats-fp16 A/B runs (fp16 KV, 2 rounds)."""

import json
import pathlib
import statistics
import sys

NAMES = [
    "06b-control",
    "06b-control-comm",
    "06b-ring",
    "06b-ring-comm",
    "06b-stats16",
    "06b-combo",
    "4b-control",
    "4b-ring",
    "4b8k-control",
    "4b8k-ring",
]


def load(base):
    runs = {}
    for name in NAMES:
        folder = base / name
        ranks = [json.loads((folder / f"rank-{r}.json").read_text()) for r in (0, 1)]
        assert all(x["complete"] for x in ranks), name
        cases = []
        for r in ranks:
            cases.extend(r["cases"])
        keys = ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")
        per_round = {}
        for case in cases:
            per_round.setdefault(case["round"], []).append(case)
        timing = {}
        for k in keys:
            timing[k] = statistics.mean(
                max(v, key=lambda c: c["total_seconds"])[k]
                for v in per_round.values()
            )
        profile = {}
        for case in cases:
            for comp, value in case["profile_ms"].items():
                profile.setdefault(comp, []).append((value, case["profile_counts"].get(comp, 0)))
        runs[name] = dict(
            world=ranks[0]["world_size"],
            model=ranks[0]["model"].split("/")[-1],
            timing=timing,
            rounds={str(k): [v["total_seconds"] for v in vs] for k, vs in per_round.items()},
            tokens=[[c["token_ids"] for c in vs] for vs in per_round.values()],
            logits_diff=[c.get("last_logits_max_abs_diff_vs_single_fp32") for c in cases],
            profile={
                comp: dict(
                    measured_mean=statistics.mean(v for v, _ in vals),
                    counts=[c for _, c in vals],
                )
                for comp, vals in profile.items()
            },
        )
    return runs


def pct(a, b):
    return 100.0 * (b - a) / a


def main():
    base = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
    runs = load(base)
    out = {"runs": runs}
    print(f"{'run':18s} {'ttft':>8s} {'prefill':>8s} {'decode':>8s} {'total':>8s}")
    for name, run in runs.items():
        t = run["timing"]
        print(
            f"{name:18s} {t['ttft_seconds']*1e3:8.1f} {t['prefill_seconds']*1e3:8.1f} "
            f"{t['decode_seconds']*1e3:8.1f} {t['total_seconds']*1e3:8.1f}"
        )
    pairs = [
        ("06b-control", "06b-ring"),
        ("06b-control-comm", "06b-ring-comm"),
        ("4b-control", "4b-ring"),
        ("06b-control-comm", "06b-stats16"),  # NOT a controlled pair; decode only
        ("4b8k-control", "4b8k-ring"),
    ]
    deltas = {}
    for a, b in pairs:
        ta, tb = runs[a]["timing"], runs[b]["timing"]
        d = {k: dict(a_ms=ta[k] * 1e3, b_ms=tb[k] * 1e3, delta_ms=(tb[k] - ta[k]) * 1e3,
                     delta_pct=pct(ta[k], tb[k])) for k in ta}
        deltas[f"{b}_vs_{a}"] = d
        print(f"\n[b]{b} vs [a]{a}")
        for k, v in d.items():
            print(f"  {k:18s} {v['a_ms']:8.1f} -> {v['b_ms']:8.1f}  ({v['delta_pct']:+.2f}%)")
    out["deltas"] = deltas
    prof = {}
    for name in ("06b-control-comm", "06b-ring-comm"):
        p = runs[name]["profile"]
        prof[name] = {
            k: dict(mean_ms=v["measured_mean"], counts=v["counts"]) for k, v in p.items()
        }
    out["profile"] = prof
    for name, p in prof.items():
        print(f"\nprofile {name}:")
        for k, v in p.items():
            if "model_forward" in k:
                continue
            print(f"  {k:45s} mean={v['mean_ms']:9.2f} ms counts={v['counts']}")
    # Token equality across variants (fp16 KV, same prompt).
    token_sets = {}
    for name in ("06b-control", "06b-ring", "06b-stats16", "06b-combo"):
        flat = [tok for rnd in runs[name]["tokens"] for seq in rnd for tok in seq]
        token_sets[name] = flat
    ref = token_sets["06b-control"]
    out["tokens_equal_vs_control"] = {
        name: tokens == ref for name, tokens in token_sets.items()
    }
    print("\ntokens equal vs control:", out["tokens_equal_vs_control"])
    out["tokens_equal_4b8k"] = runs["4b8k-control"]["tokens"] == runs["4b8k-ring"]["tokens"]
    print("4b8k tokens equal:", out["tokens_equal_4b8k"])
    pathlib.Path("metrics.json").write_text(json.dumps(out, indent=2))
    print("\nwrote metrics.json")


if __name__ == "__main__":
    main()

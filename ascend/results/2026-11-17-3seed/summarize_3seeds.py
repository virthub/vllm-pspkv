#!/usr/bin/env python3
"""Summarize three independent sample-seed rounds (seed 0/1/2).

Seed 0 files are the existing r1-* results; seed 1/2 are s1-*/s2-*.
Each round uses a different prompt sample (same size) and both native/mixed.
"""
import argparse, csv, json, math, statistics
from pathlib import Path

MODELS = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen2.5-1.5B", "Qwen3-4B"]
SLUG = {"Qwen3-0.6B": "qwen3-0.6b", "Qwen3-1.7B": "qwen3-1.7b",
        "Qwen2.5-1.5B": "qwen2.5-1.5b", "Qwen3-4B": "qwen3-4b"}
DATASETS = [("mmlupro", "mmlu", 500), ("gsm8k", "gsm8k", 300), ("humaneval", "humaneval", 164)]
MODES = [("native", "native"), ("mixed", "mixed")]

def read_acc(path):
    d = json.loads(path.read_text())
    s = d["samples"]
    bad = [x for x in s if x.get("error")]
    if bad:
        raise RuntimeError(f"{path}: {len(bad)} errors")
    return dict(n=len(s), correct=sum(bool(x.get("correct")) for x in s),
                acc=sum(bool(x.get("correct")) for x in s) / len(s), samples=s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.results)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rows, paired = [], []
    for model in MODELS:
        for ds, ds0, limit in DATASETS:
            by_mode = {}
            for mode, label in MODES:
                accs = []
                for seed, prefix in ((0, "r1"), (1, "s1"), (2, "s2")):
                    tag = f"{prefix}-{label}-{SLUG[model]}-{ds0 if seed == 0 else ds}"
                    a = read_acc(root / f"{tag}.json")
                    accs.append(a)
                by_mode[label] = accs
                vals = [a["acc"] for a in accs]
                rows.append(dict(model=model, dataset=ds, mode=label,
                                 seed0=vals[0], seed1=vals[1], seed2=vals[2],
                                 mean=statistics.mean(vals),
                                 std=statistics.stdev(vals) if len(vals) > 1 else 0.0,
                                 n=limit,
                                 correct0=accs[0]["correct"], correct1=accs[1]["correct"],
                                 correct2=accs[2]["correct"]))
            deltas = [by_mode["mixed"][i]["acc"] - by_mode["native"][i]["acc"] for i in range(3)]
            # pooled discordance across the three disjoint sample sets (descriptive only)
            m_only = n_only = 0
            for i in range(3):
                a = {x["id"]: bool(x.get("correct")) for x in by_mode["native"][i]["samples"]}
                b = {x["id"]: bool(x.get("correct")) for x in by_mode["mixed"][i]["samples"]}
                ids = set(a) & set(b)
                m_only += sum((not a[x]) and b[x] for x in ids)
                n_only += sum(a[x] and (not b[x]) for x in ids)
            paired.append(dict(model=model, dataset=ds,
                               native_mean=statistics.mean([a["acc"] for a in by_mode["native"]]),
                               mixed_mean=statistics.mean([a["acc"] for a in by_mode["mixed"]]),
                               delta_pp=statistics.mean(deltas) * 100,
                               per_seed_deltas_pp=[round(d * 100, 4) for d in deltas],
                               mixed_only=m_only, native_only=n_only))
    (out / "three-seed-summary.json").write_text(json.dumps(dict(rows=rows, paired=paired), indent=1) + "\n")
    with (out / "three-seed-summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = ["# 三个独立样本 seed 的准确率汇总", "",
             "| 模型 | 数据集 | 模式 | seed0 | seed1 | seed2 | 均值 | 标准差 | n |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['dataset']} | {r['mode']} | {r['seed0']*100:.2f}% | {r['seed1']*100:.2f}% | {r['seed2']*100:.2f}% | **{r['mean']*100:.2f}%** | {r['std']*100:.2f}pp | {r['n']} |")
    lines += ["", "## 混合 vs 原生（三个 seed 的平均）", "",
              "| 模型 | 数据集 | native 均值 | mixed 均值 | 平均差(pp) | 各 seed 差(pp) | mixed-only | native-only |",
              "|---|---|---:|---:|---:|---|---:|---:|"]
    for r in paired:
        lines.append(f"| {r['model']} | {r['dataset']} | {r['native_mean']*100:.2f}% | {r['mixed_mean']*100:.2f}% | {r['delta_pp']:+.2f} | {r['per_seed_deltas_pp']} | {r['mixed_only']} | {r['native_only']} |")
    (out / "three-seed-summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()

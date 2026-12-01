# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Recompute this experiment's tables from complete raw server/client results."""

import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = ("short_3", "cross_page_135", "long_8192")
RUNS = (
    ("BF16-before", "final11-fp8", "bf16-before"),
    ("E4M3-centered", "final11-fp8", "e4m3"),
    ("BF16-middle", "final11-fp8", "bf16-after"),
    ("FP4-channel-tail128", "final11-fp4", "fp4"),
    ("BF16-after", "final11-fp4", "bf16-after"),
)


def load(directory, name):
    path = ROOT / "raw/final11" / directory / "results/enhanced" / name
    return json.loads(path.read_text())


def quality(data):
    assert data["complete"] and len(data["cases"]) == 12
    assert len(data["retrieval"]) == 6
    assert data["source_sha256"] == (
        "1d2d3a76e32a64074d29214ea0d9ceae46f67eef552089b1b561a7393aef302d"
    )
    common, extended, per_length = [], [], {}
    for case in data["cases"]:
        scores = case["scores"]
        assert len(scores) == (512 if case["input_tokens"] == 3 else 128)
        assert [s["position"] for s in scores] == list(range(len(scores)))
        nll = [s["nll"] for s in scores[1:128]]
        assert len(nll) == 127 and all(math.isfinite(x) for x in nll)
        common.extend(nll)
        per_length.setdefault(case["input_tokens"], []).extend(nll)
        if case["input_tokens"] == 3:
            extended.extend(s["nll"] for s in scores[1:])
    return {
        "common_decode_tokens": len(common),
        "common_ppl": math.exp(statistics.mean(common)),
        "ppl_by_input_length": {
            k: math.exp(statistics.mean(v)) for k, v in per_length.items()
        },
        "short_extended_decode_tokens": len(extended),
        "short_extended_ppl": math.exp(statistics.mean(extended)),
        "retrieval_passed": sum(
            row["exact_answer_in_prefix"] for row in data["retrieval"]
        ),
        "mean_repeated_4gram_fraction": statistics.mean(
            row["repeated_4gram_fraction"] for row in data["cases"]
        ),
        "free_generation_cases": [
            {
                "input_tokens": row["input_tokens"],
                "window": row["window"],
                "repeated_4gram_fraction": row["repeated_4gram_fraction"],
            }
            for row in data["cases"]
        ],
    }


def timings(data):
    assert data["complete"] and data["output_tokens"] == 32
    result = {}
    for profile in PROFILES:
        rows = [r for r in data["requests"] if r["profile"] == profile]
        assert len(rows) == 6
        assert all(r["usage"]["completion_tokens"] == 32 for r in rows)
        length = dict(zip(PROFILES, (3, 135, 8192)))[profile]
        assert all(r["usage"]["prompt_tokens"] == length for r in rows)
        samples = [r["seconds"] for r in rows]
        mean, sd = statistics.mean(samples), statistics.stdev(samples)
        half = 2.570581835636314 * sd / math.sqrt(len(samples))
        result[profile] = {
            "n": len(samples),
            "mean_seconds": mean,
            "stdev_seconds": sd,
            "mean_ci95_seconds": [mean - half, mean + half],
            "ttft_ms": statistics.mean(r["ttft_ms"] for r in rows),
            "tpot_ms": statistics.mean(r["tpot_ms"] for r in rows),
        }
    return result


def main():
    result = {}
    reference_cases = None
    for label, directory, stem in RUNS:
        quality_data = load(directory, f"{stem}-quality.json")
        cases = {
            (row["input_tokens"], row["window"]): (row["prompt_ids"], row["target_ids"])
            for row in quality_data["cases"]
        }
        if reference_cases is None:
            reference_cases = cases
        assert cases == reference_cases, "Quality windows differ between runs"
        timing_data = load(directory, f"{stem}.json")
        text = (
            ROOT / "raw/final11" / directory / "results/enhanced" / f"{stem}-server.log"
        ).read_text()
        capacities = re.findall(r"GPU KV cache size: ([\d,]+) tokens", text)
        assert len(capacities) == 1
        result[label] = {
            "quality": quality(quality_data),
            "timing": timings(timing_data),
            "allocator_token_capacity": int(capacities[0].replace(",", "")),
        }
    for candidate, baselines in (
        ("E4M3-centered", ("BF16-before", "BF16-middle")),
        ("FP4-channel-tail128", ("BF16-middle", "BF16-after")),
    ):
        row = result[candidate]
        row["latency_change_vs_bracketing_bf16_percent"] = {}
        for profile in PROFILES:
            ref = statistics.mean(
                result[b]["timing"][profile]["mean_seconds"] for b in baselines
            )
            row["latency_change_vs_bracketing_bf16_percent"][profile] = (
                row["timing"][profile]["mean_seconds"] / ref - 1
            ) * 100
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    quality_table = [
        "| 最终配置 | 公共127步 PPL | 相对 BF16 | 3-token输入，511步 PPL | 检索 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    baseline = result["BF16-before"]["quality"]["common_ppl"]
    latency_table = [
        "| 最终独立进程 | 3-token输入 s | 135-token输入 s | "
        "8192-token输入 s | 长输入 TPOT ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    capacity_table = ["| 配置 | 本次分配器 KV token容量 |", "| --- | ---: |"]
    for label, _, _ in RUNS:
        row = result[label]
        q = row["quality"]
        quality_table.append(
            f"| {label} | {q['common_ppl']:.5f} | "
            f"{(q['common_ppl'] / baseline - 1) * 100:+.2f}% | "
            f"{q['short_extended_ppl']:.5f} | {q['retrieval_passed']}/6 |"
        )
        t = row["timing"]
        latency_table.append(
            f"| {label} | "
            + " | ".join(f"{t[p]['mean_seconds']:.6f}" for p in PROFILES)
            + f" | {t['long_8192']['tpot_ms']:.3f} |"
        )
        capacity_table.append(f"| {label} | {row['allocator_token_capacity']:,} |")
    latency_table += ["", "相对前后 BF16 均值，正数表示更慢：", ""]
    for name in ("E4M3-centered", "FP4-channel-tail128"):
        changes = result[name]["latency_change_vs_bracketing_bf16_percent"]
        latency_table.append(
            f"- {name}：3/135/8192 token 分别 "
            + "/".join(f"{changes[p]:+.2f}%" for p in PROFILES)
            + "。"
        )
    (ROOT / "TABLES.md").write_text(
        "# 最终结果复算表\n\n"
        + "\n".join(quality_table + [""] + latency_table + [""] + capacity_table)
        + "\n"
    )
    for line in quality_table + [""] + latency_table:
        print(line)


if __name__ == "__main__":
    main()

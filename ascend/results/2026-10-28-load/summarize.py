# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Aggregate fixed load waves without equating requested concurrency to batch."""

import json
import math
import statistics
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parent
RUNS = {
    "BF16-before": ("serve-v1", "bf16-before"),
    "FP8-mode0": ("serve-v1", "e4m3"),
    "BF16-after": ("serve-v1", "bf16-after"),
    "FP8-AOT3": ("serve-aot-v1", "e4m3"),
}


def metrics(row, default_tokens):
    requests = row["requests"]
    output = row.get("output_tokens", default_tokens)
    assert len(requests) == row["concurrency"]
    assert all(r["usage"]["prompt_tokens"] == row["prompt_tokens"] for r in requests)
    assert all(r["usage"]["completion_tokens"] == output for r in requests)
    assert all(sum(e["tokens"] for e in r["token_events"]) == output for r in requests)
    return {
        "prompt_tokens": row["prompt_tokens"],
        "concurrency": row["concurrency"],
        "output_tokens": output,
        "wave_seconds": row["wave_seconds"],
        "wave_output_tps": row["output_tokens_per_second"],
        "decode_tail_tps": row["decode_tail_tokens_per_second"],
        "tail_active_requests": row["active_requests_at_tail_start"],
        "peak_running_sampled": row["peak_running_sampled"],
        "peak_waiting_sampled": row["peak_waiting_sampled"],
        "median_ttft_ms": statistics.median(r["ttft_ms"] for r in requests),
        "median_tpot_ms": statistics.median(r["tpot_ms"] for r in requests),
        "access_code_passed": sum(r["answer_in_prefix"] for r in requests),
        "preemptions_start": row["metrics"][0]["num_preemptions_total"]
        if row["metrics"]
        else None,
        "preemptions_end": row["metrics"][-1]["num_preemptions_total"]
        if row["metrics"]
        else None,
    }


def utilization(path):
    rows = []
    current = None
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if line.startswith("UTC "):
            current = {"time": float(line.split()[-1])}
            rows.append(current)
        elif current is not None and ":" in line:
            name, value = line.split(":", 1)
            for label, key in (
                ("Aicore Usage Rate", "core"),
                ("Aivector Usage Rate", "vector"),
                ("HBM Bandwidth Usage Rate", "hbm_bandwidth"),
                ("HBM Usage Rate", "hbm_capacity"),
            ):
                if label in name:
                    current[key] = float(value.strip())
    return rows


def main():
    result = {}
    all_rows = {}
    util = utilization(ROOT / "raw/utilization.log")
    aot_util = utilization(ROOT / "raw/utilization-aot.log")
    for label, (directory, stem) in RUNS.items():
        base = ROOT / "raw" / directory / "results/enhanced"
        data = json.loads((base / f"{stem}.json").read_text())
        assert data["complete"]
        assert len(data["cases"]) == (
            7 if label == "FP8-AOT3" else 13 if label == "BF16-after" else 12
        )
        quality = json.loads((base / f"{stem}-quality.json").read_text())
        assert quality["complete"] and len(quality["cases"]) == 2
        nll = [s["nll"] for c in quality["cases"] for s in c["scores"][1:]]
        text = (base / f"{stem}-server.log").read_text()
        capacities = re.findall(r"GPU KV cache size: ([\d,]+) tokens", text)
        available = re.findall(r"Available KV cache memory: ([\d.]+) GiB", text)
        peak = re.findall(r"([\d.]+) GiB for peak activation", text)
        assert len(capacities) == 1
        rows = {}
        for row in data["cases"]:
            entry = metrics(row, data["output_tokens"])
            key = (
                f"{entry['prompt_tokens']}:{entry['concurrency']}:"
                f"{entry['output_tokens']}"
            )
            entries = aot_util if label == "FP8-AOT3" else util
            lo = max(r["first_token_time"] for r in row["requests"]) + 1
            hi = max(r["last_token_time"] for r in row["requests"]) - 1
            samples = [r for r in entries if lo <= r["time"] <= hi]
            entry["decode_util_samples"] = len(samples)
            entry["decode_util_median"] = {
                k: statistics.median(r[k] for r in samples if k in r)
                for k in ("core", "vector", "hbm_bandwidth")
                if any(k in r for r in samples)
            }
            rows[key] = entry
        result[label] = {
            "allocator_token_capacity": int(capacities[0].replace(",", "")),
            "available_kv_gib": float(available[0]) if available else None,
            "peak_activation_gib": float(peak[0]) if peak else None,
            "quality_ppl": math.exp(statistics.mean(nll)),
            "quality_scored_tokens": len(nll),
            "quality_retrieval_passed": sum(
                x["exact_answer_in_prefix"] for x in quality["retrieval"]
            ),
            "cases": rows,
        }
        all_rows[label] = rows
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# 整模型结果",
        "",
        "| 输入 | 提交并发 | 输出 | BF16整波 tok/s | FP8 mode0整波 | "
        "BF16尾段 tok/s | FP8 mode0尾段 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, row in all_rows["FP8-mode0"].items():
        native = [all_rows[b][key] for b in ("BF16-before", "BF16-after")]
        wave = statistics.mean(r["wave_output_tps"] for r in native)
        tail = statistics.mean(r["decode_tail_tps"] for r in native)
        lines.append(
            f"| {row['prompt_tokens']:,} | {row['concurrency']} | "
            f"{row['output_tokens']} | "
            f"{wave:.2f} | {row['wave_output_tps']:.2f} | "
            f"{tail:.2f} | {row['decode_tail_tps']:.2f} |"
        )
    lines += [
        "",
        "## 同为AOT3的代表负载",
        "",
        "| 输入 | 并发 | 输出 | BF16尾段 tok/s | FP8 AOT3尾段 | "
        "FP8/BF16 | 尾段起点活跃 BF16/FP8 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for key, row in all_rows["FP8-AOT3"].items():
        native = all_rows["BF16-after"][key]
        ratio = row["decode_tail_tps"] / native["decode_tail_tps"]
        lines.append(
            f"| {row['prompt_tokens']:,} | {row['concurrency']} | "
            f"{row['output_tokens']} | "
            f"{native['decode_tail_tps']:.2f} | {row['decode_tail_tps']:.2f} | "
            f"{ratio:.3f}× | "
            f"{native['tail_active_requests']}/{row['tail_active_requests']} |"
        )
    (ROOT / "TABLES.md").write_text("\n".join(lines) + "\n")
    for label, run in result.items():
        print(
            label,
            "capacity",
            run["allocator_token_capacity"],
            "PPL",
            run["quality_ppl"],
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()

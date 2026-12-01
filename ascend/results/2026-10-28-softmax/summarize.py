# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Recompute the softmax ablation from frozen operator and serving outputs."""

import json
import math
import statistics
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parent


def main():
    operators = {}
    for name in ("baseline", "vector", "final"):
        data = json.loads((ROOT / "raw/operator" / f"{name}.json").read_text())
        assert data["complete"] and len(data["cases"]) == 5
        operators[name] = data["cases"]
    report = {"operators": operators, "models": {}}
    rows = []
    for before, vector, final in zip(*operators.values()):
        assert (
            (before["context_tokens"], before["batch"])
            == (vector["context_tokens"], vector["batch"])
            == (final["context_tokens"], final["batch"])
        )
        old = before["fp8"][0]["timing"]["event_ms"]
        vec = vector["fp8"][0]["timing"]["event_ms"]
        new = final["fp8"][0]["timing"]["event_ms"]
        rows.append(
            {
                "context_tokens": before["context_tokens"],
                "batch": before["batch"],
                "stock_bf16_ms": before["bf16_graph"]["event_ms"],
                "cube_bf16_before_ms": before["cube_bf16"][0]["timing"]["event_ms"],
                "fp8_before_ms": old,
                "fp8_vector_ms": vec,
                "fp8_final_ms": new,
                "vector_latency_reduction_pct": (1 - vec / old) * 100,
                "final_incremental_reduction_pct": (1 - new / vec) * 100,
                "total_latency_reduction_pct": (1 - new / old) * 100,
            }
        )
    report["operator_comparison"] = rows
    quality_runs = {}
    load_runs = {}
    for label, directory, stem in (
        ("FP8-before", "serve-before", "e4m3"),
        ("FP8-after", "serve-after", "e4m3"),
        ("BF16", "serve-after", "bf16-after"),
    ):
        base = ROOT / "raw" / directory / "results/enhanced"
        load = json.loads((base / f"{stem}.json").read_text())
        quality = json.loads((base / f"{stem}-quality.json").read_text())
        assert load["complete"] and len(load["cases"]) == 5
        assert quality["complete"] and len(quality["cases"]) == 6
        quality_runs[label] = quality
        load_runs[label] = load
        nll = [s["nll"] for c in quality["cases"] for s in c["scores"][1:]]
        server = (base / f"{stem}-server.log").read_text()
        capacity = re.findall(r"GPU KV cache size: ([\d,]+) tokens", server)
        assert len(capacity) == 1
        model = {
            "allocator_token_capacity": int(capacity[0].replace(",", "")),
            "quality_ppl": math.exp(statistics.mean(nll)),
            "quality_scored_tokens": len(nll),
            "quality_retrieval_passed": sum(
                r["exact_answer_in_prefix"] for r in quality["retrieval"]
            ),
            "quality_retrieval_cases": len(quality["retrieval"]),
            "cases": [],
        }
        for case in load["cases"]:
            output = case.get("output_tokens", load["output_tokens"])
            assert len(case["requests"]) == case["concurrency"]
            for request in case["requests"]:
                assert request["usage"]["prompt_tokens"] == case["prompt_tokens"]
                assert request["usage"]["completion_tokens"] == output
                assert sum(e["tokens"] for e in request["token_events"]) == output
            model["cases"].append(
                {
                    "prompt_tokens": case["prompt_tokens"],
                    "concurrency": case["concurrency"],
                    "output_tokens": output,
                    "wave_seconds": case["wave_seconds"],
                    "decode_tail_tps": case["decode_tail_tokens_per_second"],
                    "tail_active_requests": case["active_requests_at_tail_start"],
                    "peak_running_sampled": case["peak_running_sampled"],
                    "retrieval_passed": sum(
                        r["answer_in_prefix"] for r in case["requests"]
                    ),
                }
            )
        report["models"][label] = model
    before, after = quality_runs["FP8-before"], quality_runs["FP8-after"]
    assert (
        before["source_sha256"]
        == after["source_sha256"]
        == quality_runs["BF16"]["source_sha256"]
    )
    deltas = []
    changed_top1 = 0
    for old, new, native in zip(
        before["cases"], after["cases"], quality_runs["BF16"]["cases"]
    ):
        for field in ("input_tokens", "window", "prompt_ids", "target_ids"):
            assert old[field] == new[field] == native[field]
        for a, b in zip(old["scores"][1:], new["scores"][1:]):
            assert a["target"] == b["target"] and a["position"] == b["position"]
            deltas.append(b["nll"] - a["nll"])
            changed_top1 += a["top1"] != b["top1"]
    report["paired_quality"] = {
        "tokens": len(deltas),
        "mean_nll_change": statistics.mean(deltas),
        "max_abs_nll_change": max(map(abs, deltas)),
        "changed_top1": changed_top1,
    }
    for old, new, native in zip(
        load_runs["FP8-before"]["cases"],
        load_runs["FP8-after"]["cases"],
        load_runs["BF16"]["cases"],
    ):
        for requests in zip(old["requests"], new["requests"], native["requests"]):
            # The frozen client reconstructs prompts deterministically from
            # the same corpus/tokenizer and canonical case index.
            for field in ("request", "expected_code"):
                assert requests[0][field] == requests[1][field] == requests[2][field]
    scan = json.loads((ROOT / "raw/trials/split-scan.json").read_text())
    assert scan["complete"] and len(scan["cases"]) == 4
    report["split_scan"] = scan["cases"]
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# 实测汇总",
        "",
        "## 单层 graph 中位数",
        "",
        "| 输入 | batch | 原生 BF16 ms | 自定义 BF16 旧版 | FP8 旧版 | "
        "仅向量 softmax | 最终 FP8 | 总耗时下降 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['context_tokens']:,} | {row['batch']} | "
            f"{row['stock_bf16_ms']:.4f} | "
            f"{row['cube_bf16_before_ms']:.4f} | {row['fp8_before_ms']:.4f} | "
            f"{row['fp8_vector_ms']:.4f} | {row['fp8_final_ms']:.4f} | "
            f"{row['total_latency_reduction_pct']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## 整模型，整波秒数 / decode 尾段 token/s",
            "",
            "| 输入 | 提交并发 | 输出 | BF16 整波 | 旧 FP8 整波 | 新 FP8 整波 | "
            "BF16 尾段 | 旧 FP8 尾段 | 新 FP8 尾段 | 尾段活跃请求 BF/旧/新 | "
            "检索命中 BF/旧/新 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | --- | --- |",
        ]
    )
    models = report["models"]
    for native, old, new in zip(
        models["BF16"]["cases"],
        models["FP8-before"]["cases"],
        models["FP8-after"]["cases"],
    ):
        lines.append(
            f"| {old['prompt_tokens']:,} | {old['concurrency']} | "
            f"{old['output_tokens']} | "
            f"{native['wave_seconds']:.3f} | {old['wave_seconds']:.3f} | "
            f"{new['wave_seconds']:.3f} | {native['decode_tail_tps']:.2f} | "
            f"{old['decode_tail_tps']:.2f} | {new['decode_tail_tps']:.2f} | "
            f"{native['tail_active_requests']}/{old['tail_active_requests']}/"
            f"{new['tail_active_requests']} | "
            f"{native['retrieval_passed']}/{old['retrieval_passed']}/"
            f"{new['retrieval_passed']} |"
        )
    lines.extend(
        [
            "",
            "## 固定诊断窗口的质量与容量",
            "",
            "| 配置 | KV token 容量 | 诊断 PPL | decode 分数 | 135/8192 检索 |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for label in ("BF16", "FP8-before", "FP8-after"):
        model = models[label]
        lines.append(
            f"| {label} | {model['allocator_token_capacity']:,} | "
            f"{model['quality_ppl']:.6f} | {model['quality_scored_tokens']} | "
            f"{model['quality_retrieval_passed']}/{model['quality_retrieval_cases']} |"
        )
    (ROOT / "TABLES.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

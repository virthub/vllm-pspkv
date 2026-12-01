# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Recompute quantization-only experiments from retained JSON outputs."""

import argparse
import gzip
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw/pilots"


def read(path):
    if path.exists():
        return json.loads(path.read_text())
    with gzip.open(path.with_suffix(path.suffix + ".gz"), "rt") as handle:
        return json.load(handle)


def exists(path):
    return path.exists() or path.with_suffix(path.suffix + ".gz").exists()


def repetition(tokens):
    grams = Counter(tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3))
    return sum(v - 1 for v in grams.values()) / max(1, len(tokens) - 3)


def metrics(cases):
    scores = [s for c in cases for s in c["scores"][1:]]
    sampled = [s for s in scores if "kl_bf16_to_candidate" in s]
    return {
        "cases": len(cases),
        "scored_tokens": len(scores),
        "nll": statistics.mean(s["nll"] for s in scores),
        "ppl": math.exp(statistics.mean(s["nll"] for s in scores)),
        "mean_repeated_4gram_fraction": statistics.mean(
            c["repeated_4gram_fraction"] for c in cases
        ),
        "kl_samples": len(sampled),
        "mean_kl": statistics.mean(s["kl_bf16_to_candidate"] for s in sampled)
        if sampled
        else None,
        "top16_overlap": statistics.mean(s["topk_overlap"] for s in sampled)
        if sampled
        else None,
    }


def pair(candidate, reference):
    ref = {(c["input_tokens"], c["window"]): c for c in reference["cases"]}
    changed, count, differences, free_equal = 0, 0, [], 0
    first_differences = []
    for c in candidate["cases"]:
        r = ref[c["input_tokens"], c["window"]]
        for field in ("prompt_ids", "target_ids"):
            assert c[field] == r[field]
        assert len(c["scores"]) == len(r["scores"])
        for a, b in zip(c["scores"][1:], r["scores"][1:]):
            assert a["target"] == b["target"] and a["position"] == b["position"]
            changed += a["top1"] != b["top1"]
            differences.append(a["nll"] - b["nll"])
            count += 1
        free_equal += c["free_token_ids"] == r["free_token_ids"]
        first_differences.append(
            {
                "input_tokens": c["input_tokens"],
                "window": c["window"],
                "first_nll_difference_position": next(
                    (
                        a["position"]
                        for a, b in zip(c["scores"][1:], r["scores"][1:])
                        if a["nll"] != b["nll"]
                    ),
                    None,
                ),
                "first_free_token_difference_index": next(
                    (
                        i
                        for i, (a, b) in enumerate(
                            zip(c["free_token_ids"], r["free_token_ids"])
                        )
                        if a != b
                    ),
                    None,
                ),
            }
        )
    return {
        "tokens": count,
        "changed_top1": changed,
        "mean_nll_delta": statistics.mean(differences),
        "max_abs_nll_delta": max(map(abs, differences)),
        "identical_free_generations": free_equal,
        "first_differences": first_differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    report = {
        "micro": {},
        "quality": {},
        "models": {},
        "audit": {},
        "allocator_token_capacity": {},
    }
    if not args.partial:
        for name in ("quant-scales", "scales-exact-final"):
            d = read(RAW / f"{name}.json")
            assert d["complete"] and len(d["cases"]) == 12
            assert all(c["byte_exact"] and c["decode_steps"] == 259 for c in d["cases"])
        for window in (128, 256, 512):
            d = read(RAW / f"tail-{window}.json")
            assert d["passed"] and len(d["cases"]) == 11
        for name in ("probe-before", "probe-gather16"):
            d = read(RAW / f"{name}.json")
            assert d["complete"] and len(d["cases"]) == 20
            assert all(c["finite_bits_exact"] for c in d["cases"])
        d = read(RAW / "tail-copy.json")
        assert d["complete"] and len(d["cases"]) == 6
        assert all(c["bytes_exact"] for c in d["cases"])
        report["tail_copy"] = d["cases"]
        matrix = read(RAW / "matrix-page16.json")
        assert len(matrix["encoders"]) == 4 and all(
            c["passed"] for c in matrix["encoders"]
        )
        cube_cases = sum(
            len(p["cube"]) for c in matrix["cases"] for p in c["precisions"]
        )
        assert cube_cases == 48 and matrix["rope_cases"] == 32
        assert matrix["adaptive"]["passed"]
        assert len(read(RAW / "mixed-page16.json")["cases"]) == 16
        adapters = [
            RAW / "batch-legacy-page16.json",
            *sorted(RAW.glob("adapter-*.json")),
        ]
        assert len(adapters) == 7
        for path in adapters:
            adapter = read(path)
            assert adapter["passed"] and len(adapter["cases"]) == 4
        assert "263 passed" in (RAW / "regression-tail.log").read_text()
        report["validation"] = {
            "fp8_probe_cases": 40,
            "dynamic_scale_configs": 24,
            "dynamic_steps_per_config": 259,
            "fp4_window_boundary_cases": 33,
            "raw_tail_copy_cases": 6,
            "cube_precision_length_split_cases": cube_cases,
            "mixed_physical_page_cases": 16,
            "batch_adapter_cases": 28,
            "bf16_encoder_inputs_per_precision": 65536,
            "encoder_precisions": 4,
            "rope_cases": 32,
            "legacy_npu_regression_passed": 263,
            "cpu_tests_passed": 74,
        }
    for f in sorted((ROOT / "raw/micro").glob("*.json")):
        data = read(f)
        assert data["complete"]
        report["micro"][f.stem] = data["cases"]
    profiles = {
        "BF16": ("bf16", "bf16-after"),
        "FP8-before": ("before", "e4m3"),
        "FP8-reader16": ("final-reader16", "e4m3"),
        "FP8-page16-exact": ("final-page16", "e4m3"),
        **{
            f"pilot-{m}": (m, "e4m3")
            for m in (
                "shared",
                "page",
                "group64",
                "group32",
                "exact-shared",
                "exact-page",
            )
        },
        "custom-BF16": ("custom-bf16", "lossless"),
        **{f"FP4-tail{w}": (f"fp4-{w}", "fp4") for w in (128, 256, 512)},
    }
    quality = {}
    for label, (directory, stem) in profiles.items():
        base = RAW / f"serve-{directory}/results/enhanced"
        path = base / f"{stem}-quality.json"
        if not exists(path) and args.partial:
            continue
        data = read(path)
        assert data["complete"]
        assert all(
            len(c["free_token_ids"]) == len(c["target_ids"]) for c in data["cases"]
        )
        quality[label] = data
        row = metrics(data["cases"])
        row["by_input"] = {
            str(n): metrics([c for c in data["cases"] if c["input_tokens"] == n])
            for n in sorted({c["input_tokens"] for c in data["cases"]})
        }
        row["retrieval_passed"] = sum(
            r["exact_answer_in_prefix"] for r in data["retrieval"]
        )
        row["retrieval_cases"] = len(data["retrieval"])
        if label.startswith("FP4") or label == "custom-BF16":
            row["segments"] = {}
            for start in (1, 256, 512, 768):
                end = 256 if start == 1 else start + 256
                scores = [
                    s
                    for c in data["cases"]
                    for s in c["scores"]
                    if start <= s["position"] < end
                ]
                row["segments"][f"{start}-{end - 1}"] = {
                    "tokens": len(scores),
                    "ppl": math.exp(statistics.mean(s["nll"] for s in scores)),
                }
            row["free_second_half_repetition"] = statistics.mean(
                repetition(c["free_token_ids"][512:]) for c in data["cases"]
            )
        report["quality"][label] = row
        load_path = base / f"{stem}.json"
        if label == "FP8-before":
            load_path = RAW / "serve-before-perf/results/enhanced/e4m3.json"
        if label.startswith("pilot") or not load_path.exists():
            continue
        load = read(load_path)
        assert load["complete"] and len(load["cases"]) == 3
        server_path = base / f"{stem}-server.log"
        if label == "FP8-before":
            server_path = RAW / "serve-before-perf/results/enhanced/e4m3-server.log"
        capacities = [
            int(
                line.split("GPU KV cache size: ")[1]
                .split(" tokens")[0]
                .replace(",", "")
            )
            for line in server_path.read_text().splitlines()
            if "GPU KV cache size: " in line
        ]
        assert len(capacities) == 1
        report["allocator_token_capacity"][label] = capacities[0]
        cases = []
        for c in load["cases"]:
            out = c.get("output_tokens", load.get("output_tokens"))
            assert len(c["requests"]) == c["concurrency"]
            for r in c["requests"]:
                assert r["usage"]["prompt_tokens"] == c["prompt_tokens"]
                assert r["usage"]["completion_tokens"] == out
                assert sum(e["tokens"] for e in r["token_events"]) == out
            cases.append(
                {
                    k: c[k]
                    for k in (
                        "prompt_tokens",
                        "concurrency",
                        "wave_seconds",
                        "decode_tail_tokens_per_second",
                        "active_requests_at_tail_start",
                        "peak_running_sampled",
                    )
                }
                | {
                    "output_tokens": out,
                    "retrieval_passed": sum(
                        r["answer_in_prefix"] for r in c["requests"]
                    ),
                }
            )
        report["models"][label] = cases
    for label, data in quality.items():
        reference = (
            "custom-BF16"
            if label.startswith("FP4") or label == "custom-BF16"
            else "BF16"
        )
        if label != reference:
            assert data["source_sha256"] == quality[reference]["source_sha256"]
            report["quality"][label]["paired_vs_reference"] = pair(
                data, quality[reference]
            )
        if label in ("FP8-reader16", "FP8-page16-exact"):
            report["quality"][label]["paired_vs_before"] = pair(
                data, quality["FP8-before"]
            )
    for f in RAW.glob("audit-*.jsonl"):
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        summary = {}
        for length in (3, 135, 8192):
            selected = [
                r
                for r in rows
                if int(r["key"].split("-")[0]) == length
                and (r["length"] - 1) // 128 >= (length + 127) // 128
            ]
            observations = [v for r in selected for v in r["records"]]
            summary[str(length)] = {
                "new_page_head_stream_observations": len(observations),
                "scale_eq_one": sum(v["scale"] == 1 for v in observations),
                "clipped_elements": sum(v["clipped"] for v in observations),
                "encoder_byte_mismatches_vs_division": sum(
                    v["encoder_byte_mismatches"] for v in observations
                ),
                "mean_relative_rmse": statistics.mean(
                    v["relative_rmse"] for v in observations
                ),
            }
        report["audit"][f.stem] = summary
    (ROOT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# 实测汇总",
        "",
        "由 summarize.py 从保留的原始 JSON 复算。"
        "速度为单波探索性结果；质量为固定诊断窗口。",
        "",
        "## 整模型",
        "",
        "| 配置 | 输入 / 并发 / 输出 | 整波秒 | 尾段 token/s | "
        "尾段活跃请求 | 检索命中 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for label, cases in report["models"].items():
        for c in cases:
            lines.append(
                f"| {label} | {c['prompt_tokens']} / {c['concurrency']} / "
                f"{c['output_tokens']} | "
                f"{c['wave_seconds']:.3f} | {c['decode_tail_tokens_per_second']:.2f} | "
                f"{c['active_requests_at_tail_start']} | "
                f"{c['retrieval_passed']}/{c['concurrency']} |"
            )
    lines.extend(
        [
            "",
            "## 完整窗口质量",
            "",
            "FP8各4599分数/9窗口，FP4与其自定义BF16各3069分数/3窗口。"
            "两组目标长度和执行模式不同，分开比较。",
            "",
            "| 配置 | 分数 | PPL | 平均重复4-gram | 抽样KL | "
            "KL采样数 | top16交集 | 固定检索 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, m in report["quality"].items():
        if label.startswith("pilot"):
            continue
        kl = f"{m['mean_kl']:.6f}" if m["mean_kl"] is not None else "参考"
        overlap = (
            f"{m['top16_overlap']:.2%}" if m["top16_overlap"] is not None else "参考"
        )
        lines.append(
            f"| {label} | {m['scored_tokens']} | {m['ppl']:.6f} | "
            f"{m['mean_repeated_4gram_fraction']:.2%} | {kl} | {m['kl_samples']} | "
            f"{overlap} | {m['retrieval_passed']}/{m['retrieval_cases']} |"
        )
    lines.extend(
        [
            "",
            "## 标定 pilot，只比较相同 window0",
            "",
            "| 配置 | PPL | 重复4-gram | 抽样KL |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for label in ("BF16", "FP8-before", *[k for k in quality if k.startswith("pilot")]):
        m = metrics([c for c in quality[label]["cases"] if c["window"] == 0])
        kl = f"{m['mean_kl']:.6f}" if m["mean_kl"] is not None else "参考"
        lines.append(
            f"| {label} | {m['ppl']:.6f} | "
            f"{m['mean_repeated_4gram_fraction']:.2%} | {kl} |"
        )
    lines.extend(
        [
            "",
            "## FP4，teacher-forced decode分段PPL",
            "",
            "| 配置 | 1–255 | 256–511 | 512–767 | 768–1023 | 自由生成后512步重复率 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, m in report["quality"].items():
        if "segments" in m:
            values = " | ".join(f"{s['ppl']:.4f}" for s in m["segments"].values())
            lines.append(
                f"| {label} | {values} | {m['free_second_half_repetition']:.2%} |"
            )
    (ROOT / "TABLES.md").write_text("\n".join(lines) + "\n")
    print(
        "quality",
        {
            k: {x: v[x] for x in ("ppl", "mean_repeated_4gram_fraction", "mean_kl")}
            for k, v in report["quality"].items()
        },
    )
    print("models", json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()

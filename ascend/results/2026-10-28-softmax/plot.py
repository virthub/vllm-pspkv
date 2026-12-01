# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Export the per-layer ablation and matched whole-model decode throughput."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "summary.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
rows = data["operator_comparison"]
labels = [f"{r['context_tokens'] // 1024}K / B{r['batch']}" for r in rows]
series = (
    ("Stock BF16", "stock_bf16_ms", "#2463A0"),
    ("FP8 before", "fp8_before_ms", "#AD573A"),
    ("Vector softmax", "fp8_vector_ms", "#C58A36"),
    ("Final retained kernel", "fp8_final_ms", "#278A66"),
)
for index, (label, key, color) in enumerate(series):
    axes[0].bar(
        [x + (index - 1.5) * 0.2 for x in range(len(rows))],
        [r[key] for r in rows],
        width=0.2,
        label=label,
        color=color,
    )
axes[0].set_xticks(range(len(labels)), labels, rotation=15)
axes[0].set(
    yscale="log",
    ylabel="Per-layer graph latency (ms, log scale)",
    title="Synthetic operator ablation, split=4",
)
axes[0].legend(frameon=False, fontsize=8)
keys = ((8192, 32, 512), (130944, 1, 64), (130944, 2, 64))
for index, (label, color) in enumerate(
    (
        ("BF16", "#2463A0"),
        ("FP8-before", "#AD573A"),
        ("FP8-after", "#278A66"),
    )
):
    cases = data["models"][label]["cases"]
    values = [
        next(
            c["decode_tail_tps"]
            for c in cases
            if (c["prompt_tokens"], c["concurrency"], c["output_tokens"]) == key
        )
        for key in keys
    ]
    axes[1].bar(
        [x + (index - 1) * 0.25 for x in range(len(keys))],
        values,
        width=0.25,
        color=color,
        label=label,
    )
axes[1].set_xticks(
    range(3), ["8K / C32 / 512 out", "~128K / C1", "~128K / C2"], rotation=15
)
axes[1].set(ylabel="Decode-tail output tokens/s", title="Qwen2.5-7B, AOT3, same NPU")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "softmax-ablation.png", dpi=180)
fig.savefig(ROOT / "softmax-ablation.pdf")

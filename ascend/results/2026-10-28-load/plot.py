# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Plot measured decode scaling; missing AOT points remain unconnected."""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
summary = json.loads((ROOT / "summary.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
colors = {"BF16": "#2463A0", "FP8-mode0": "#CD6535", "FP8-AOT3": "#278A66"}
batches = [1, 4, 16, 32]
for label in ["BF16", "FP8-mode0", "FP8-AOT3"]:
    x, y = [], []
    for batch in batches:
        key = f"8192:{batch}:64"
        if label == "BF16":
            value = statistics.mean(
                summary[r]["cases"][key]["decode_tail_tps"]
                for r in ["BF16-before", "BF16-after"]
            )
        elif key in summary[label]["cases"]:
            value = summary[label]["cases"][key]["decode_tail_tps"]
        else:
            continue
        x.append(batch)
        y.append(value)
    if label == "FP8-AOT3":
        axes[0].scatter(
            x, y, label=label, color=colors[label], marker="D", s=45, zorder=3
        )
    else:
        axes[0].plot(x, y, "-o", label=label, color=colors[label])
axes[0].set(
    xlabel="Submitted concurrency",
    ylabel="Decode-tail output tokens/s",
    title="8K prompt, 64 generated tokens",
)
axes[0].set_xticks(batches)
axes[0].legend(frameon=False)
lengths = [8192, 32640, 65408, 130944]
for label in ["BF16", "FP8-mode0", "FP8-AOT3"]:
    x, y = [], []
    for length in lengths:
        key = f"{length}:1:64"
        if label == "BF16":
            value = statistics.mean(
                summary[r]["cases"][key]["median_tpot_ms"]
                for r in ["BF16-before", "BF16-after"]
            )
        elif key in summary[label]["cases"]:
            value = summary[label]["cases"][key]["median_tpot_ms"]
        else:
            continue
        x.append(length / 1024)
        y.append(value)
    if label == "FP8-AOT3":
        axes[1].scatter(
            x, y, label=label, color=colors[label], marker="D", s=45, zorder=3
        )
    else:
        axes[1].plot(x, y, "-o", label=label, color=colors[label])
axes[1].set(
    xlabel="Prompt length (Ki tokens)",
    ylabel="Median TPOT (ms/token)",
    title="Single request, 64 generated tokens",
)
axes[1].set_xticks([8, 32, 64, 128])
for ax in axes:
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(ROOT / "decode-scaling.png", dpi=180)
fig.savefig(ROOT / "decode-scaling.pdf")

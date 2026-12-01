# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Export the retained quantization experiments as standalone figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "summary.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    colors = ["#657b93", "#9ea8b5", "#db8433", "#238b6d"]
    old = data["micro"]["micro-32-legacy"]
    new = data["micro"]["micro-16-legacy"]
    x = np.arange(2)
    rows = [
        ("Native BF16", [c["bf16_graph"]["event_ms"] for c in old]),
        ("Same Cube / BF16", [c["cube_bf16"][0]["timing"]["event_ms"] for c in old]),
        ("FP8 before", [c["fp8"][0]["timing"]["event_ms"] for c in old]),
        ("FP8 reader16", [c["fp8"][0]["timing"]["event_ms"] for c in new]),
    ]
    ax = axes[0, 0]
    for i, (label, values) in enumerate(rows):
        bars = ax.bar(x + (i - 1.5) * 0.2, values, 0.19, label=label, color=colors[i])
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, ["8K / batch 32", "128K / batch 1"])
    ax.set_ylabel("Single-layer graph time (ms)")
    ax.set_title("Quantization reader changes; same attention math")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 2.7)
    ax = axes[0, 1]
    labels = ["BF16", "FP8-before", "FP8-reader16", "FP8-page16-exact"]
    values = [data["models"][label][2]["wave_seconds"] for label in labels]
    bars = ax.bar(
        np.arange(4), values, color=[colors[0], colors[2], colors[3], "#8865b0"]
    )
    ax.bar_label(bars, fmt="%.2f s")
    ax.set_xticks(
        np.arange(4),
        ["Native\nBF16", "FP8\nbefore", "FP8\nreader16", "+ live\nK/V scales"],
    )
    ax.set_ylabel("Whole-wave seconds")
    ax.set_title("Qwen2.5-7B: 8K / 32 requests / 512 output")
    ax.set_ylim(0, 75)
    ax.text(
        0.02,
        0.95,
        "Exploratory: one wave per profile",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    ax = axes[1, 0]
    x = np.arange(3)
    for i, (label, caption, color) in enumerate(
        [
            ("BF16", "Native BF16", colors[0]),
            ("FP8-before", "FP8 before / reader16", colors[2]),
            ("FP8-page16-exact", "FP8 live K/V scales", "#8865b0"),
        ]
    ):
        values = [
            data["quality"][label]["by_input"][str(n)]["mean_repeated_4gram_fraction"]
            * 100
            for n in (3, 135, 8192)
        ]
        ax.bar(x + (i - 1) * 0.25, values, 0.24, label=caption, color=color)
    ax.set_xticks(x, ["3 tokens", "135 tokens", "8192 tokens"])
    ax.set_ylabel("Repeated 4-grams (%)")
    ax.set_title("Free continuation: 3 windows, 512 output, ignore EOS")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 100)
    ax = axes[1, 1]
    for label, caption, color in [
        ("custom-BF16", "Same Cube BF16", colors[0]),
        ("FP4-tail128", "FP4 + BF16 tail 128", colors[2]),
        ("FP4-tail256", "FP4 + BF16 tail 256", "#8865b0"),
        ("FP4-tail512", "FP4 + BF16 tail 512", colors[3]),
    ]:
        values = [s["ppl"] for s in data["quality"][label]["segments"].values()]
        ax.plot(np.arange(4), values, marker="o", label=caption, color=color)
    ax.set_xticks(np.arange(4), ["1-255", "256-511", "512-767", "768-1023"])
    ax.set_xlabel("Teacher-forced decode positions")
    ax.set_ylabel("Diagnostic PPL")
    ax.set_title("FP4: measure beyond the BF16 residual window")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle("Ascend 910B3: quantization-added work and quality", fontsize=16)
    fig.savefig(ROOT / "quantization-analysis.png", dpi=180)
    fig.savefig(ROOT / "quantization-analysis.pdf")


if __name__ == "__main__":
    main()

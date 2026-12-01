# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Render measured output-length curves and batch kernel screening."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})


def save(fig, name):
    fig.savefig(ROOT / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(ROOT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_output(filename="output-summary.json", name="output-length"):
    report = json.loads((ROOT / filename).read_text())
    rows = report["results"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    upper = 4.1
    lower = -0.4
    for metric, label, color in (
        ("decode_seconds", "Decode", "#0072B2"),
        ("total_seconds", "Complete request, including cast", "#D55E00"),
    ):
        means = [100 * r[f"{metric}_mean_latency_reduction"] for r in rows]
        pairs = [r[f"{metric}_paired_latency_reductions"] for r in rows]
        errors = [
            [mean - 100 * min(p) for mean, p in zip(means, pairs)],
            [100 * max(p) - mean for mean, p in zip(means, pairs)],
        ]
        upper = max(upper, max(100 * max(p) for p in pairs) + 0.5)
        lower = min(lower, min(100 * min(p) for p in pairs) - 0.2)
        ax.errorbar(
            [r["output_tokens"] for r in rows],
            means,
            yerr=errors,
            marker="o",
            capsize=4,
            label=label,
            color=color,
        )
    ax.axhline(0, color="0.45", linewidth=1)
    ax.set(
        title=f"Fixed {report['input_tokens'] // 1024}K prompt, "
        f"batch {report['batch']}: FP16 KV vs strict FP32 KV",
        xlabel=f"Cumulative generated tokens "
        f"(same {report['max_output_tokens']}-token trajectory)",
        ylabel="Latency reduction (%)",
        xticks=[r["output_tokens"] for r in rows],
        ylim=(lower, upper),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left")
    fig.text(
        0.01,
        0.01,
        f"{report['rounds']} reversed-order rounds; bars show paired range, "
        "not confidence intervals.\n"
        "Prefill is recomputed per dtype and round; fastest measured FP32 "
        "control selected per metric.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, name)


def plot_micro():
    rows = json.loads((ROOT / "raw/micro-batch-sweep.json").read_text())["cases"]
    values = []
    for row in rows:
        timings = {
            dtype: min(
                m["timing"]["median_ms"] for m in row["modes"] if m["dtype"] == dtype
            )
            for dtype in ("torch.float32", "torch.float16")
        }
        reference = min(
            timings["torch.float32"], row["torch_fp32_grouped_bmm"]["median_ms"]
        )
        values.append(100 * (1 - timings["torch.float16"] / reference))
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.bar(
        [f"{r['length'] // 1024}K x {r['batch']}" for r in rows],
        values,
        color=["#0072B2" if v >= 0 else "#D55E00" for v in values],
    )
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.axhline(0, color="0.4", linewidth=1)
    ax.set(
        title="Attention kernel screening: FP16 KV, strict FP32 compute",
        xlabel="Input tokens per sequence x batch",
        ylabel="Latency reduction vs fastest measured FP32 (%)",
        ylim=(-18, 23),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(
        0.01,
        0.01,
        "FP32 reference: faster of grouped BMM and tuned Cube. "
        "Cube split selected from 1/4/16/32; five-round medians.\n"
        "Kernel measurements only; these bars are not full-model speedups.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "batch-kernel-screen")


if __name__ == "__main__":
    plot_output()
    if (ROOT / "batch44-output-summary.json").exists():
        plot_output("batch44-output-summary.json", "batch44-output-length")
    plot_micro()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Export a standalone table from measured, validated summary JSON."""

import argparse
import html
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text())
    rows = []
    modes = list(next(iter(report["models"].values())))
    for model, data in report["models"].items():
        label = Path(model).name.replace("0___6B", "0.6B").replace("2___5", "2.5")
        for metric, phase in [
            ("prefill_seconds", "prefill"),
            ("ttft_seconds", "TTFT"),
            ("decode_seconds", f"decode ({report['shape']['outputs'] - 1} steps)"),
            ("total_seconds", "total"),
        ]:
            cells = [html.escape(label), html.escape(phase)]
            cells += [f"{data[m][metric] * 1000:.1f}" for m in modes]
            cls = ' class="total"' if phase == "total" else ""
            rows.append(
                f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
            )
    shape = report["shape"]
    body = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>Ascend 910B INT8 KV comparison</title>
<style>
body{background:#151515;color:#eee;font:15px system-ui,sans-serif;
margin:32px;max-width:1100px}
h1{font-size:22px}p{color:#bbb;line-height:1.7}
table{border-collapse:collapse;width:100%;margin:24px 0}
th,td{text-align:right;padding:14px 16px;border-bottom:1px solid #393939}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{font-weight:500;color:#ccc}.total{font-weight:700}.note{font-size:13px}
</style></head><body>
<h1>Ascend 910B · FP16 model / INT8 KV · time (ms)</h1>
"""
    body += (
        f"<p>Input={shape['input']}; output={shape['outputs']}; "
        f"batch={shape['batch']}. Mean of measured rounds; loading excluded.</p>"
    )
    body += (
        "<table><thead><tr><th>model</th><th>phase</th>"
        + "".join(f"<th>{html.escape(m)}</th>" for m in modes)
        + "</tr></thead><tbody>"
    )
    body += "".join(rows) + "</tbody></table>"
    body += """<p class="note">INT8 KV fused reader:
vendor attention with FP16 Q and INT8 KV.
INT8 Cube: native integer QK/PV matmuls,
with intermediate buffers. Optimized Cube paths fuse the Vector stages;
the dispatch variant also combines host dispatch, but still uses GM workspaces.
Both use a fused decode writer; KV payload is half of FP16,
excluding scale/center metadata.</p>
<p class="note">Total = TTFT + decode. TTFT includes the first CPU token;
prefill row excludes that small final handoff.
HF eager static-batch experiment, not a vLLM/FA2 serving benchmark.</p>
<p class="note">Speedup applies only to the displayed workload.
Consult summary.json for per-mode latency variance, output token match and NLL.
Short token equality does not certify model quality.</p>
</body></html>"""
    if any(
        d["baseline"].get("cache_policy") == "hf_dynamic"
        for d in report["models"].values()
    ):
        body = body.replace(
            "Both use a fused decode writer; KV payload is half of FP16,",
            "Native baseline: HF SDPA + DynamicCache, no custom graph/writer. "
            "Only INT8 paths are optimized. Graph setup is counted. "
            "Logical KV bytes halve; allocated capacity and padding differ,",
        )
    args.summary.with_name("comparison.html").write_text(body)


if __name__ == "__main__":
    main()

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
    for model, data in report["models"].items():
        label = Path(model).name.replace("0___6B", "0.6B").replace("2___5", "2.5")
        for metric, phase in [
            ("prefill_seconds", "prefill"),
            ("decode_seconds", "decode (63 steps)"),
            ("total_seconds", "total"),
        ]:
            cells = [html.escape(label), html.escape(phase)]
            cells += [
                f"{data[m][metric] * 1000:.1f}"
                for m in ("baseline", "int8_fused", "int8_cube")
            ]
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
        "<table><thead><tr><th>model</th><th>phase</th><th>baseline (FP16 KV)</th>"
        "<th>INT8 KV fused reader</th><th>INT8 Cube QK/PV</th></tr></thead><tbody>"
    )
    body += "".join(rows) + "</tbody></table>"
    body += """<p class="note">INT8 KV fused reader:
vendor attention with FP16 Q and INT8 KV.
INT8 Cube: native integer QK/PV matmuls,
with unfused floating-point softmax and intermediate buffers.
Both use a fused decode writer; KV payload is half of FP16,
excluding scale/center metadata.</p>
<p class="note">Total = TTFT + decode. TTFT includes the first CPU token;
prefill row excludes that small final handoff.
HF eager static-batch experiment, not a vLLM/FA2 serving benchmark.</p>
<p class="note">No stable speedup established:
the Qwen2.5-7B fused INT8 mean gain in this table did not repeat
in a separate six-round run (2.17% slower).
0.6B free generation diverged. Short token equality does not certify model quality.</p>
</body></html>"""
    args.summary.with_name("comparison.html").write_text(body)


if __name__ == "__main__":
    main()

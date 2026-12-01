# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks that reject confounded KV algorithm comparisons."""


def validate_controls(report):
    if not report.get("controlled_comparison"):
        raise ValueError("Controlled-comparison marker is required")
    expected = report["controls"]
    if expected["execution"] not in ("eager", "graph"):
        raise ValueError("Unknown execution mode")
    capacity = (
        (report["arguments"]["input"] + report["arguments"]["outputs"] + 127) // 128
    ) * 128
    for row in report["cases"]:
        if row["controls"] != expected:
            raise ValueError("Common controls differ across candidates")
        if row["capacity"] != capacity:
            raise ValueError("KV capacities differ")
        wanted = "npu_graph" if expected["execution"] == "graph" else "eager"
        if row["decode_execution"] != wanted:
            raise ValueError("Asymmetric graph execution")
        if wanted == "npu_graph" and (
            not row.get("graph_setup_included_in_decode")
            or row["decode_seconds"] < row["graph_setup_seconds"]
        ):
            raise ValueError("Graph setup is excluded from timing")
        bits = 16 if row["mode"] == "baseline" else 8
        if row["kv_precision_bits"] != bits:
            raise ValueError("KV precision does not match candidate")

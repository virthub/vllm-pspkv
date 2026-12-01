# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Print measured comparisons, retaining the same-kernel FP16 control."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    data = json.loads(args.result.read_text())
    summary = data["summary_mean"]
    native = summary["native_fp16"]["total_seconds"]
    same = summary["mixed_fp16"]["total_seconds"]
    print(f"{data['model']}: input={data['input_tokens']}, output={data['output_tokens']}, batch=1")
    print("Mode | Prefill(s) | Decode(s) | Total(s) | vs native | vs mixed FP16 | Tokens equal")
    print("--- | ---: | ---: | ---: | ---: | ---: | ---")
    for mode, metrics in summary.items():
        total = metrics["total_seconds"]
        equal = all(data["equality_to_native"][mode])
        print(
            f"{mode} | {metrics['prefill_seconds']:.6f} | {metrics['decode_seconds']:.6f} | "
            f"{total:.6f} | {(1 - total / native) * 100:+.2f}% | {(1 - total / same) * 100:+.2f}% | {equal}"
        )
    print()
    print("Positive percentages mean latency reduction. Native comparison also changes the attention implementation.")
    print("\nMode | FP16 page-heads | INT8 page-heads | Valid KV bytes | Reserved arena bytes")
    print("--- | ---: | ---: | ---: | ---:")
    for mode in summary:
        row = next(row for row in data["records"] if row["mode"] == mode)
        audits = row.get("cache_audit", [])
        if not audits:
            continue
        totals = {key: sum(audit["totals"][key] for audit in audits) for key in audits[0]["totals"]}
        print(
            f"{mode} | {totals['fp16_page_heads']} | {totals['int8_page_heads']} | "
            f"{totals['valid_kv_payload_bytes']} | {totals['arena_reserved_bytes']}"
        )
    print()
    print("Reserved arena remains FP16-sized; payload reduction is not a scheduler capacity increase.")


if __name__ == "__main__":
    main()

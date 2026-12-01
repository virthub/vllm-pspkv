# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply explicit, limited-sample quality and repeatability gates to PFA."""

import argparse
import json
import math
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.root / name).read_text())

    checks, details = {}, {}
    for group in ("main", "inverse"):
        baseline = read(f"pfa-{group}-writer_native.json")
        candidate = read(f"pfa-{group}-writer_pfa.json")
        old, new = [data["summary_median"]["total_seconds"] for data in (baseline, candidate)]
        reduction = (old - new) / old
        checks[f"{group}_total_reduction_at_least_0.5pct"] = reduction >= 0.005
        checks[f"{group}_int8_and_pfa_active"] = (
            candidate["validation"]["eligible_for_speedup"]
            and candidate["prefill_key_centering"]
            and all(layer["prefill_pfa_calls"] > 0 for worker in candidate["cache_audit"] for layer in worker)
        )
        details[f"{group}_total_reduction_pct"] = reduction * 100
    for kind in ("nll", "retrieval"):
        baseline = read(f"pfa-quality-{kind}-writer_native.json")
        candidate = read(f"pfa-quality-{kind}-writer_pfa.json")
        checks[f"{kind}_tokens_equal_matched_int8_control"] = all(
            row["tokens"] == baseline["records"][0]["tokens"] for row in candidate["records"]
        )
        if kind == "nll":
            native = read("pfa-quality-nll-native.json")
            target = native["records"][0]["prompt_nll"][0]["token_nll"]
            checks["finite_prompt_nll"] = all(math.isfinite(value) for value in target)
            maximum_mean_delta, maximum_mean_absolute_delta, maximum_token_delta = 0.0, 0.0, 0.0
            for row in candidate["records"]:
                actual = row["prompt_nll"][0]["token_nll"]
                assert len(actual) == len(target) == candidate["input_tokens"] - 1
                finite = all(math.isfinite(value) for value in actual)
                checks["finite_prompt_nll"] = checks["finite_prompt_nll"] and finite
                if not finite or not checks["finite_prompt_nll"]:
                    continue
                differences = [value - expected for value, expected in zip(actual, target)]
                maximum_mean_delta = max(maximum_mean_delta, abs(statistics.mean(differences)))
                maximum_mean_absolute_delta = max(
                    maximum_mean_absolute_delta, statistics.mean(abs(value) for value in differences)
                )
                maximum_token_delta = max(maximum_token_delta, max(abs(value) for value in differences))
            checks["absolute_mean_nll_delta_at_most_1e-4"] = maximum_mean_delta <= 1e-4
            checks["mean_absolute_token_nll_delta_at_most_1e-3"] = maximum_mean_absolute_delta <= 1e-3
            details.update(
                maximum_absolute_mean_nll_delta=maximum_mean_delta,
                maximum_mean_absolute_token_nll_delta=maximum_mean_absolute_delta,
                maximum_absolute_token_nll_delta=maximum_token_delta,
            )
    result = dict(
        qualified=all(checks.values()),
        checks=checks,
        details=details,
        scope="One 4096-token Sonnet prompt and one 32768-token retrieval prompt; not corpus PPL",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

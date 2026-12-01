# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Synthetic accounting checks; these timings are never hardware results."""

import copy
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ascend"))

from benchmark_fp32_ttft_npu import summarize_metrics, validate_report  # noqa: E402


class TimingAccountingTest(unittest.TestCase):
    def setUp(self):
        self.case = dict(name="synthetic", phase="smoke", length=3, batch=1, outputs=3)

        def row(mode, prefill, cast, transfer, decode):
            ttft = prefill + cast + transfer
            return dict(
                mode=mode,
                input_tokens=3,
                batch=1,
                output_tokens=3,
                splits=4,
                round=0,
                warmup=False,
                prefill_compute_seconds=prefill,
                prefill_seconds=prefill + cast,
                cache_conversion_seconds=cast,
                first_token_transfer_seconds=transfer,
                ttft_seconds=ttft,
                decode_seconds=decode,
                total_seconds=ttft + decode,
                prompt_token_sha256="same synthetic prompt",
                cache_bytes=1024,
                token_ids=[[1, 2, 3]],
                decode_checkpoints=[
                    dict(
                        output_tokens=2,
                        decode_seconds=decode / 2,
                        total_seconds=ttft + decode / 2,
                    ),
                    dict(
                        output_tokens=3,
                        decode_seconds=decode,
                        total_seconds=ttft + decode,
                    ),
                ],
            )

        self.report: dict[str, Any] = dict(
            complete=True,
            allow_hf32=False,
            linear_low_bits_check_passed=True,
            ttft_policy="first CPU token after cache conversion",
            reference_mode="fp32_cube",
            output_checkpoints=[2, 3],
            fixture_only=True,
            cases=[
                row("fp32_cube", 3.5, 0.1, 0.4, 6),
                row("fp32_torch", 2.5, 0.1, 0.4, 8),
                row("fp16_cube", 3.5, 0.5, 0, 3),
            ],
        )

    def test_control_selection_and_warmup_exclusion(self):
        warm = copy.deepcopy(self.report["cases"][0])
        warm.update(warmup=True, round=-1, ttft_seconds=9999)
        self.report["cases"].append(warm)
        result = summarize_metrics(self.report, self.case)
        point = result["results"][-1]["comparison"]
        self.assertEqual(point["ttft_seconds"]["baseline_mode"], "fp32_torch")
        self.assertEqual(point["decode_seconds"]["baseline_mode"], "fp32_cube")
        self.assertAlmostEqual(point["total_seconds"]["reduction_percent"], 30)
        self.assertAlmostEqual(point["decode_seconds"]["reduction_percent"], 50)
        self.assertLess(point["ttft_seconds"]["reduction_percent"], 0)

    def test_conversion_must_not_be_counted_twice(self):
        row = self.report["cases"][-1]
        row["ttft_seconds"] += row["cache_conversion_seconds"]
        row["total_seconds"] += row["cache_conversion_seconds"]
        with self.assertRaisesRegex(ValueError, "TTFT stage accounting"):
            validate_report(self.report, self.case)

    def test_changed_input_is_rejected(self):
        self.report["cases"][-1]["prompt_token_sha256"] = "different input"
        with self.assertRaisesRegex(ValueError, "Input tokens differ"):
            validate_report(self.report, self.case)

    def test_old_logs_cannot_be_relabelled_as_ttft(self):
        del self.report["cases"][0]["ttft_seconds"]
        with self.assertRaisesRegex(ValueError, "Missing fresh TTFT"):
            validate_report(self.report, self.case)

    def test_checkpoint_must_include_ttft(self):
        self.report["cases"][-1]["decode_checkpoints"][0]["total_seconds"] = 1.5
        with self.assertRaisesRegex(ValueError, "Checkpoint stage accounting"):
            validate_report(self.report, self.case)


if __name__ == "__main__":
    unittest.main()

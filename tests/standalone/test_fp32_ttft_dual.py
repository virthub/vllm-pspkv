# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Validate merging independent worker measurements; no hardware timings here."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ascend"))

import test_fp32_ttft_metrics as fixtures  # noqa: E402
from benchmark_fp32_ttft_npu import summarize_metrics  # noqa: E402
from merge_fp32_ttft_workers import merge_workers  # noqa: E402


class DualWorkerMergeTest(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.TimingAccountingTest()
        fixture.setUp()
        self.report = fixture.report
        self.case = dict(fixture.case, rounds=1)
        self.report.update(
            model="synthetic-model",
            compute_dtype="float32",
            quantize_after_prefill=True,
            fused_writer=True,
            prefill_query_tile=64,
            framework="transformers-controlled-batch",
        )
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = dict(
            plan=[self.case],
            source_sha256={"source": "hash"},
            resource_sha256={"model": "hash"},
            timing_scope="synthetic only",
        )
        for mode in ("fp32", "fp16"):
            directory = self.root / mode
            directory.mkdir()
            report = copy.deepcopy(self.report)
            report["cases"] = [r for r in report["cases"] if r["mode"].startswith(mode)]
            report["reference_mode"] = report["cases"][0]["mode"]
            self.write(mode, "synthetic.json", report)
            self.write(mode, "manifest.json", self.manifest)
            self.write(
                mode,
                "worker-results.json",
                dict(
                    status="complete", worker_mode=mode, results=[dict(case=self.case)]
                ),
            )

    def write(self, mode, name, data):
        (self.root / mode / name).write_text(json.dumps(data))

    def change(self, mode, name, operation):
        path = self.root / mode / name
        data = json.loads(path.read_text())
        operation(data)
        self.write(mode, name, data)

    def test_merge_preserves_original_metrics(self):
        actual = merge_workers(self.root)[0]
        actual.pop("execution")
        self.assertEqual(actual, summarize_metrics(self.report, self.case))

    def test_different_inputs_rejected(self):
        self.change(
            "fp16",
            "synthetic.json",
            lambda r: r["cases"][0].update(prompt_token_sha256="other input"),
        )
        with self.assertRaisesRegex(ValueError, "Input tokens differ"):
            merge_workers(self.root)

    def test_different_model_resources_rejected(self):
        self.change(
            "fp16",
            "manifest.json",
            lambda m: m["resource_sha256"].update(model="another hash"),
        )
        with self.assertRaisesRegex(ValueError, "resource_sha256"):
            merge_workers(self.root)

    def test_incomplete_report_rejected(self):
        self.change("fp16", "synthetic.json", lambda r: r.update(complete=False))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            merge_workers(self.root)

    def test_missing_round_rejected(self):
        self.change("fp16", "synthetic.json", lambda r: r["cases"][0].update(round=1))
        with self.assertRaisesRegex(ValueError, "rounds"):
            merge_workers(self.root)

    def test_mismatched_case_plan_rejected(self):
        self.change("fp16", "worker-results.json", lambda r: r.update(results=[]))
        with self.assertRaisesRegex(ValueError, "plan"):
            merge_workers(self.root)


if __name__ == "__main__":
    unittest.main()

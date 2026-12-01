# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject invalid comparisons instead of publishing misleading speedups."""

import copy
import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


class TestPspkvModelSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[3] / "benchmarks/summarize_pspkv_models.py"
        spec = importlib.util.spec_from_file_location("pspkv_model_summary", path)
        cls.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.api)

    def data(self):
        record = dict(prefill_seconds=1.0, decode_seconds=2.0, total_seconds=3.0, tokens=[[1, 2]])
        base = dict(
            complete=True,
            records=[record],
            output_tokens=2,
            input_tokens=512,
            batch=1,
            controls=dict(eager=True),
            prompt_sha256="prompt-a",
        )
        quant = copy.deepcopy(base)
        quant["custom_decode_calls"] = [dict(round=0, counts=[28])]
        return base, quant

    def test_reject_wrong_generated_length(self):
        base, quant = self.data()
        quant["records"][0]["tokens"] = [[1]]
        with self.assertRaisesRegex(ValueError, "output work"):
            self.api.validate_measurements(base, quant)

    def test_reject_missing_kernel_execution(self):
        base, quant = self.data()
        quant["custom_decode_calls"][0]["counts"] = [0]
        with self.assertRaisesRegex(ValueError, "execution evidence"):
            self.api.validate_measurements(base, quant)

    def test_reject_inconsistent_phase_accounting(self):
        base, quant = self.data()
        quant["records"][0]["total_seconds"] = 0.5
        with self.assertRaisesRegex(ValueError, "sum to total"):
            self.api.validate_measurements(base, quant)

    def test_reject_unmatched_prompts(self):
        base, quant = self.data()
        quant["prompt_sha256"] = "different-prompt"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, data in (("fp16", base), ("int8", quant)):
                path = root / "qwen3-06b" / name / "models.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Unmatched controls"):
                self.api.summarize(root)

    def test_missing_models_are_not_filled(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(StringIO()):
            root = Path(temporary)
            self.assertEqual(self.api.summarize(root), 0)
            self.assertEqual(json.loads((root / "comparison.json").read_text())["rows"], [])

    def test_optimized_report_rejects_original_implementation(self):
        base, quant = self.data()
        quant["custom_implementation"] = "original"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, data in (("fp16", base), ("int8", quant)):
                path = root / "qwen3-06b" / name / "models.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Wrong kernel implementation"):
                self.api.summarize(root, implementation="optimized")

    def test_optimized_report_requires_fused_write_evidence(self):
        base, quant = self.data()
        with self.assertRaisesRegex(ValueError, "fused writer execution evidence"):
            self.api.validate_measurements(base, quant, require_writer=True)
        quant["custom_writer_calls"] = [dict(round=0, counts=[27])]
        with self.assertRaisesRegex(ValueError, "fused writer execution evidence"):
            self.api.validate_measurements(base, quant, require_writer=True)

    def test_matching_writer_and_attention_counts_are_accepted(self):
        base, quant = self.data()
        quant["custom_writer_calls"] = copy.deepcopy(quant["custom_decode_calls"])
        self.api.validate_measurements(base, quant, require_writer=True)


if __name__ == "__main__":
    unittest.main()

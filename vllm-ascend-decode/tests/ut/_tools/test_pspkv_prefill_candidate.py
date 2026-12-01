# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quality evidence must fail closed on nonfinite loss and generation drift."""

import contextlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestPrefillCandidate(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.script = Path(__file__).resolve().parents[3] / "benchmarks/evaluate_pspkv_prefill_candidate.py"
        for group in ("main", "inverse"):
            self.write(f"pfa-{group}-writer_native.json", dict(summary_median=dict(total_seconds=2.0)))
            self.write(
                f"pfa-{group}-writer_pfa.json",
                dict(
                    summary_median=dict(total_seconds=1.9),
                    validation=dict(eligible_for_speedup=True),
                    prefill_key_centering=True,
                    cache_audit=[[dict(prefill_pfa_calls=2)]],
                ),
            )
        for kind in ("nll", "retrieval"):
            for variant in ("native", "writer_native", "writer_pfa"):
                self.write(
                    f"pfa-quality-{kind}-{variant}.json",
                    dict(input_tokens=4, records=[dict(tokens=[[1, 2]], prompt_nll=[dict(token_nll=[1.0, 2.0, 3.0])])]),
                )

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value))

    def evaluate(self):
        output = self.root / "result.json"
        with (
            patch.object(sys, "argv", [str(self.script), "--root", str(self.root), "--output", str(output)]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            runpy.run_path(str(self.script), run_name="__main__")
        return json.loads(output.read_text())

    def test_finite_matching_evidence_qualifies(self):
        self.assertTrue(self.evaluate()["qualified"])

    def test_nonfinite_nll_cannot_qualify(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                self.write(
                    "pfa-quality-nll-writer_pfa.json",
                    dict(
                        input_tokens=4, records=[dict(tokens=[[1, 2]], prompt_nll=[dict(token_nll=[1.0, value, 3.0])])]
                    ),
                )
                result = self.evaluate()
                self.assertFalse(result["qualified"])
                self.assertFalse(result["checks"]["finite_prompt_nll"])

    def test_generation_drift_cannot_qualify(self):
        self.write("pfa-quality-retrieval-writer_pfa.json", dict(records=[dict(tokens=[[1, 9]])]))
        self.assertFalse(self.evaluate()["qualified"])

    def test_one_slow_order_cannot_qualify(self):
        path = self.root / "pfa-inverse-writer_pfa.json"
        data = json.loads(path.read_text())
        data["summary_median"]["total_seconds"] = 2.01
        path.write_text(json.dumps(data))
        self.assertFalse(self.evaluate()["qualified"])


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reject incomplete or noncomparable INT8 benchmark tables."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

_spec = importlib.util.spec_from_file_location(
    "int8_summary", Path(__file__).resolve().parents[2] / "ascend/int8_kv/summarize.py"
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class Int8ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "benchmark.json"
        self.report: dict[str, Any] = dict(
            complete=True,
            models=[dict(path="synthetic")],
            arguments=dict(
                modes=["baseline", "int8_cube"], rounds=1, input=512, outputs=2, batch=1
            ),
            cases=[
                dict(
                    model="synthetic",
                    mode=mode,
                    round=0,
                    input_tokens=512,
                    output_tokens=2,
                    batch=1,
                    prefill_seconds=0.9,
                    ttft_seconds=1.0,
                    decode_seconds=1.0,
                    total_seconds=2.0,
                    token_ids=[[1, 2]],
                    kv_payload_bytes=payload,
                    metadata_bytes=16,
                )
                for mode, payload in [("baseline", 1024), ("int8_cube", 512)]
            ],
        )

    def check(self):
        self.path.write_text(json.dumps(self.report))
        return _module.summarize(self.path)

    def test_complete_table_preserves_latency_and_payload(self):
        result = self.check()["models"]["synthetic"]
        self.assertEqual(result["int8_cube"]["token_match_fraction"], 1.0)
        self.assertEqual(
            result["int8_cube"]["latency_reduction_percent"]["total_seconds"], 0.0
        )

    def test_missing_candidate_is_rejected(self):
        self.report["cases"].pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.check()

    def test_changed_prompt_shape_is_rejected(self):
        self.report["cases"][1]["input_tokens"] = 256
        with self.assertRaisesRegex(ValueError, "shapes"):
            self.check()

    def test_conversion_time_cannot_be_hidden(self):
        self.report["cases"][1]["ttft_seconds"] = 0.8
        with self.assertRaises(ValueError):
            self.check()


if __name__ == "__main__":
    unittest.main()

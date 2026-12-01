# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Validate native dynamic-cache comparisons without hiding static padding."""

import importlib.util
import json
from pathlib import Path

import test_int8_kv_summary as reference_tests

_spec = importlib.util.spec_from_file_location(
    "int8_opt_summary",
    Path(__file__).resolve().parents[2] / "ascend/int8_kv_opt/summarize.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class NativeSummaryTest(reference_tests.Int8ReportTest):
    def check(self):
        self.path.write_text(json.dumps(self.report))
        return _module.summarize(self.path)

    def native_fixture(self):
        self.report["cases"][0].update(cache_policy="hf_dynamic", logical_kv_bytes=1024)
        self.report["cases"][1].update(
            cache_policy="pspkv_static", logical_kv_bytes=512, kv_payload_bytes=640
        )

    def test_padding_is_reported_as_allocated_memory(self):
        self.native_fixture()
        candidate = self.check()["models"]["synthetic"]["int8_cube"]
        self.assertEqual(candidate["kv_payload_bytes"], 640)
        self.assertEqual(candidate["logical_kv_bytes"], 512)

    def test_incorrect_logical_compression_is_rejected(self):
        self.native_fixture()
        self.report["cases"][1]["logical_kv_bytes"] = 513
        with self.assertRaisesRegex(ValueError, "Logical"):
            self.check()

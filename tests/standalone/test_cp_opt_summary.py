# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reject distributed comparisons with different optimization contracts."""

import importlib.util
import unittest
from pathlib import Path

import test_cp_summary

_spec = importlib.util.spec_from_file_location(
    "cp_opt_summary",
    Path(__file__).resolve().parents[2] / "ascend/context_parallel_opt/summarize.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class OptimizationContractTest(unittest.TestCase):
    def setUp(self):
        self.fixture = test_cp_summary.CPSummaryTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_matching_old_reports_remain_readable(self):
        result = _module.summarize(self.fixture.root)
        self.assertEqual(result["reduction_percent"]["total_seconds"], 25.0)

    def test_different_native_assets_rejected(self):
        for field in ("cast_library_sha256", "writer_library_sha256"):
            with self.subTest(field=field):
                self.fixture.change(
                    lambda r, field=field: r.update({field: "different asset"})
                )
                with self.assertRaisesRegex(ValueError, field):
                    _module.summarize(self.fixture.root)
                self.fixture.change(lambda r, field=field: r.pop(field))

    def test_different_optimizations_rejected(self):
        for flag in ("fused_cast", "fused_writer", "cache_lengths"):
            with self.subTest(flag=flag):
                self.fixture.change(
                    lambda r, flag=flag: r["arguments"].update({flag: True})
                )
                with self.assertRaisesRegex(ValueError, flag):
                    _module.summarize(self.fixture.root)
                self.fixture.change(lambda r, flag=flag: r["arguments"].pop(flag))


if __name__ == "__main__":
    unittest.main()

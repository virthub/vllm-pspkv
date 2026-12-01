# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reject comparisons whose speed differences cannot be assigned to KV format."""

import copy
import importlib.util
import unittest
from pathlib import Path
from typing import Any

_spec = importlib.util.spec_from_file_location(
    "controlled_protocol",
    Path(__file__).resolve().parents[2] / "ascend/int8_kv_opt/controlled_protocol.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class ControlledProtocolTest(unittest.TestCase):
    def setUp(self):
        self.report: dict[str, Any] = dict(
            controlled_comparison=True,
            controls=dict(execution="eager", cpu_threads=4),
            arguments=dict(input=512, outputs=64),
            cases=[
                dict(
                    mode=mode,
                    controls=dict(execution="eager", cpu_threads=4),
                    capacity=640,
                    decode_execution="eager",
                    kv_precision_bits=bits,
                )
                for mode, bits in [("baseline", 16), ("int8_fused", 8)]
            ],
        )

    def test_shared_eager_controls_pass(self):
        _module.validate_controls(self.report)

    def test_one_sided_graph_is_rejected(self):
        self.report["cases"][1]["decode_execution"] = "npu_graph"
        with self.assertRaisesRegex(ValueError, "Asymmetric"):
            _module.validate_controls(self.report)

    def test_changed_cpu_threads_are_rejected(self):
        self.report["cases"][1]["controls"]["cpu_threads"] = 8
        with self.assertRaisesRegex(ValueError, "controls"):
            _module.validate_controls(self.report)

    def test_changed_capacity_is_rejected(self):
        self.report["cases"][1]["capacity"] = 768
        with self.assertRaisesRegex(ValueError, "capacities"):
            _module.validate_controls(self.report)

    def test_shared_graph_and_counted_setup_pass(self):
        self.report["controls"]["execution"] = "graph"
        for row in self.report["cases"]:
            row.update(
                controls=copy.deepcopy(self.report["controls"]),
                decode_execution="npu_graph",
                graph_setup_seconds=0.2,
                decode_seconds=1.0,
                graph_setup_included_in_decode=True,
            )
        _module.validate_controls(self.report)
        self.report["cases"][1]["graph_setup_included_in_decode"] = False
        with self.assertRaisesRegex(ValueError, "setup"):
            _module.validate_controls(self.report)

    def test_mislabeled_precision_is_rejected(self):
        self.report["cases"][1]["kv_precision_bits"] = 16
        with self.assertRaisesRegex(ValueError, "precision"):
            _module.validate_controls(self.report)

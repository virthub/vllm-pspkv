# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check that profiling does not add parent model ranges to component totals."""

import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "profile_components",
    Path(__file__).resolve().parents[2]
    / "ascend/context_parallel_profile/component_profile.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class ComponentRangeTest(unittest.TestCase):
    def test_parent_modules_are_excluded(self):
        for name in (
            "",
            "model",
            "model.layers.0",
            "model.layers.0.self_attn",
            "model.layers.0.mlp.gate_proj",
        ):
            self.assertIsNone(_module.component_name(name))

    def test_disjoint_qwen_modules_are_classified(self):
        expected = {
            "q_proj": "qkv_projection",
            "o_proj": "output_projection",
            "mlp": "mlp",
            "input_layernorm": "normalization",
        }
        for leaf, category in expected.items():
            self.assertEqual(_module.component_name("model.layers.0." + leaf), category)
        self.assertEqual(_module.component_name("model.norm"), "normalization")


if __name__ == "__main__":
    unittest.main()

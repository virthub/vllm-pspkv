# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check shared cache length against a simulation of cyclic KV ownership."""

import importlib.util
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cp_opt_math",
    Path(__file__).resolve().parents[2]
    / "ascend/context_parallel_opt/attention_math.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class SharedDecodeLengthTest(unittest.TestCase):
    def test_matches_cyclic_owner_simulation(self):
        for world in (1, 2, 4, 8):
            sizes = [128 // world] * world
            for count in range(65):
                for rank in range(world):
                    self.assertEqual(
                        _module.local_decode_length(128, world, rank, count),
                        sizes[rank],
                    )
                sizes[count % world] += 1

    def test_invalid_partition_is_rejected(self):
        for args in ((128, 0, 0, 1), (128, 2, 2, 1), (128, 2, 0, -1), (127, 2, 0, 1)):
            with self.assertRaises(ValueError):
                _module.local_decode_length(*args)


if __name__ == "__main__":
    unittest.main()

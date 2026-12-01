# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU checks for causal online softmax and zigzag context ownership."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ascend/context_parallel"))
from attention_math import (  # noqa: E402
    attend_shard,
    causal_key_count,
    zigzag_positions,
)


class ContextParallelMathTest(unittest.TestCase):
    def test_zigzag_is_partition_and_balances_positions(self):
        for world in (1, 2, 4):
            parts = [zigzag_positions(64, world, r) for r in range(world)]
            self.assertEqual(sorted(x for part in parts for x in part), list(range(64)))
            self.assertEqual(len({sum(part) for part in parts}), 1)

    def test_causal_key_count_matches_global_positions(self):
        for world in (1, 2, 4, 8):
            for owner in range(world):
                positions = zigzag_positions(128, world, owner)
                for maximum in (-1, 0, 31, 64, 100, 127, 130):
                    self.assertEqual(
                        causal_key_count(128, world, owner, maximum),
                        sum(p <= maximum for p in positions),
                    )

    def test_fully_masked_future_shard_then_past_is_finite(self):
        torch.manual_seed(5)
        q = torch.randn(2, 8, 3, 16)
        k, v = torch.randn(2, 2, 12, 16), torch.randn(2, 2, 12, 16)
        qpos = torch.tensor([0, 4, 11])
        shape = (4, 12, 1)
        for dtype in (torch.float32, torch.float16):
            rounded_k, rounded_v = k.to(dtype).float(), v.to(dtype).float()
            state = (
                torch.full(shape, -torch.inf),
                torch.zeros(shape),
                torch.zeros(4, 12, 16),
            )
            for lo, hi in ((6, 12), (0, 6)):
                payload = torch.stack(
                    (rounded_k[:, :, lo:hi], rounded_v[:, :, lo:hi])
                ).to(dtype)
                state = attend_shard(
                    q, payload, qpos, torch.arange(lo, hi), state, 0.25, 2
                )
            actual = (state[2] / state[1]).reshape(2, 8, 3, 16)
            scores = (
                torch.bmm(
                    q.reshape(4, 12, 16), rounded_k.reshape(4, 12, 16).transpose(1, 2)
                )
                * 0.25
            )
            scores.masked_fill_(
                torch.arange(12)[None, :] > qpos.repeat(4)[:, None], -torch.inf
            )
            expected = torch.bmm(
                scores.softmax(-1), rounded_v.reshape(4, 12, 16)
            ).reshape(2, 8, 3, 16)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            self.assertTrue(torch.isfinite(actual).all())


if __name__ == "__main__":
    unittest.main()

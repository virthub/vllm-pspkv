# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Check sampled communication scaling and nested-range accounting."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cp_profile_analysis",
    Path(__file__).resolve().parents[2] / "ascend/context_parallel_profile/analyze.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class ProfileAnalysisTest(unittest.TestCase):
    def test_sampling_expands_only_measured_communication(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for rank in range(2):
                cases = []
                for mode in ("fp32", "fp16"):
                    cases.append(
                        dict(
                            mode=mode,
                            round=0,
                            rank=rank,
                            token_ids=[[1]],
                            ttft_seconds=0.5,
                            prefill_seconds=0.49,
                            decode_seconds=0.5,
                            total_seconds=1.0,
                            profile_ms={"decode.decode_fp32_stats_allgather": 25.0},
                            profile_counts={"decode.decode_fp32_stats_allgather": 5},
                            profile_opportunities={
                                "decode.decode_fp32_stats_allgather": 20
                            },
                        )
                    )
                report = dict(
                    complete=True,
                    world_size=2,
                    rank=rank,
                    model="synthetic",
                    arguments=dict(
                        input=8,
                        outputs=1,
                        batch=1,
                        profile=True,
                        profile_level="communication",
                    ),
                    cases=cases,
                )
                (folder / f"rank-{rank}.json").write_text(json.dumps(report))
            result = _module.analyze(folder)
            phase = result["modes"]["fp32"]["phases"]["decode"]
            self.assertEqual(phase["communication_ms"], 100.0)
            self.assertEqual(phase["communication_percent"], 20.0)
            self.assertEqual(
                result["modes"]["fp32"]["communication_percent_of_request"], 10.0
            )
            peer = json.loads((folder / "rank-1.json").read_text())
            for row in peer["cases"]:
                row["profile_ms"]["decode.decode_fp32_stats_allgather"] = 75.0
            (folder / "rank-1.json").write_text(json.dumps(peer))
            averaged = _module.analyze(folder)
            self.assertEqual(
                averaged["modes"]["fp32"]["phases"]["decode"]["communication_ms"],
                200.0,
            )


if __name__ == "__main__":
    unittest.main()

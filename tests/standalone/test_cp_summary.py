# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Synthetic-only checks of complete, coherent distributed measurement reports."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cp_summary",
    Path(__file__).resolve().parents[2] / "ascend/context_parallel/summarize.py",
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
summarize = _module.summarize


class CPSummaryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for rank in (0, 1):
            cases = []
            for mode, ttft, decode in (("fp32", 2.0, 4.0), ("fp16", 1.5, 3.0)):
                cases.append(
                    dict(
                        mode=mode,
                        round=0,
                        rank=rank,
                        input_tokens=8,
                        output_tokens=3,
                        batch=1,
                        ttft_seconds=ttft,
                        prefill_seconds=ttft - 0.01,
                        decode_seconds=decode,
                        total_seconds=ttft + decode,
                        token_ids=[[1, 2, 3]],
                        kv_sent_bytes=1024 if mode == "fp32" else 512,
                        local_kv_bytes=2048 if mode == "fp32" else 1024,
                    )
                )
            report = dict(
                complete=True,
                rank=rank,
                world_size=2,
                compute_dtype="float32",
                allow_hf32=False,
                prompt_sha256="synthetic prompt",
                library_sha256="synthetic kernel",
                model="synthetic only",
                arguments=dict(
                    input=8,
                    outputs=3,
                    batch=1,
                    rounds=1,
                    query_tile=4,
                    kv_tile=4,
                    splits=1,
                    profile=False,
                    modes="fp32,fp16",
                ),
                cases=cases,
            )
            (self.root / f"rank-{rank}.json").write_text(json.dumps(report))

    def change(self, operation):
        p = self.root / "rank-1.json"
        data = json.loads(p.read_text())
        operation(data)
        p.write_text(json.dumps(data))

    def test_matches_real_stage_arithmetic(self):
        result = summarize(self.root)
        self.assertEqual(result["modes"]["fp32"]["total_seconds"], 6.0)
        self.assertEqual(result["reduction_percent"]["total_seconds"], 25.0)

    def test_missing_rank_rejected(self):
        (self.root / "rank-1.json").unlink()
        with self.assertRaisesRegex(ValueError, "ranks"):
            summarize(self.root)

    def test_missing_round_rejected(self):
        self.change(lambda r: r["cases"].pop())
        with self.assertRaisesRegex(ValueError, "planned"):
            summarize(self.root)

    def test_nonfinite_timing_rejected(self):
        self.change(lambda r: r["cases"][0].update(total_seconds=float("nan")))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            summarize(self.root)

    def test_different_prompt_rejected(self):
        self.change(lambda r: r.update(prompt_sha256="other"))
        with self.assertRaisesRegex(ValueError, "prompt_sha256"):
            summarize(self.root)

    def test_rank_token_disagreement_rejected(self):
        self.change(lambda r: r["cases"][0].update(token_ids=[[3, 2, 1]]))
        with self.assertRaisesRegex(ValueError, "different tokens"):
            summarize(self.root)

    def test_separate_groups_merge_without_duplicate_ranks(self):
        for name in ("fp32", "fp16"):
            group = self.root / name
            group.mkdir()
            for rank in (0, 1):
                report = json.loads((self.root / f"rank-{rank}.json").read_text())
                report["cases"] = [r for r in report["cases"] if r["mode"] == name]
                report["arguments"]["modes"] = name
                (group / f"rank-{rank}.json").write_text(json.dumps(report))
        self.assertEqual(
            summarize(self.root, ("fp32", "fp16"))["reduction_percent"][
                "total_seconds"
            ],
            25.0,
        )


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reject incomparable or failed runs before presenting speedup tables."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


class TestMixedOptimizationSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3] / "benchmarks"
        for name in ("pspkv_benchmark_validity", "summarize_pspkv_mixed_cube", "summarize_pspkv_mixed_opt"):
            spec = importlib.util.spec_from_file_location(name, root / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        cls.summarize = staticmethod(module.summarize)

    def fixture(self, directory, **changes):
        base = dict(
            schema_version=2,
            engine="native",
            kv_policy="fp16",
            kv_nmse=5e-5,
            q_nmse=1e-4,
            p_nmse=1e-4,
            source_sha256={"fixture": "same"},
            cube_optimization="none",
            library_sha256="library",
            model="fixture",
            batch=1,
            input_tokens=512,
            output_tokens=2,
            prompt_kind="test",
            prompt_sha256="same",
            graph=True,
            kv_bytes=1024,
            max_num_batched_tokens=4096,
            splits=8,
            summary_median=dict(ttft_seconds=1, prefill_seconds=1, decode_seconds=1, total_seconds=2),
            cache_capacity=dict(available_blocks=16),
            records=[
                dict(
                    tokens=[[1, 2]],
                    first_token_counts=[1],
                    tokens_after_prefill=1,
                    scheduler_steps=[dict(requests=1, decode=True, preemptions=0)],
                )
            ],
            host_decode_counts_before={},
            host_decode_counts_after={},
        )
        Path(directory, "model-native.json").write_text(json.dumps(dict(base, variant="native")))
        candidate = dict(
            base,
            variant="optimized_int8",
            engine="cube_int8_pair_pv",
            kv_policy="adaptive",
            cache_audit=[[dict(int8_page_heads=4, fp16_page_heads=1, int8_qk_tiles=4, int8_pv_tiles=4)]],
        )
        candidate.update(changes)
        Path(directory, "model-candidate.json").write_text(json.dumps(candidate))

    def test_same_prompt_and_graph_is_compared(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(directory)
            result = self.summarize(Path(directory))
            self.assertIn("optimized_int8", result)
            self.assertIn("1/1", result)

    def test_changed_conditions_are_rejected(self):
        for changes in (
            dict(prompt_sha256="different"),
            dict(graph=False),
            dict(kv_bytes=2048),
            dict(splits=4),
            dict(q_nmse=1.0),
            dict(kv_nmse=1e-5),
            dict(source_sha256={"fixture": "changed"}),
        ):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                self.fixture(directory, **changes)
                with self.assertRaisesRegex(ValueError, "Inconsistent"):
                    self.summarize(Path(directory))

    def test_eager_fallback_and_device_failure_are_rejected(self):
        for changes in (dict(host_decode_counts_after={"layer": 1}), dict(cache_audit=[[dict(budget_violation=True)]])):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                self.fixture(directory, **changes)
                with self.assertRaises(ValueError):
                    self.summarize(Path(directory))

    def test_all_fp16_fallback_keeps_timings_without_claiming_quantization_speedup(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(directory, cache_audit=[[dict(int8_page_heads=0, fp16_page_heads=5)]])
            result = self.summarize(Path(directory))
            candidate = next(line for line in result.splitlines() if line.startswith("| optimized_int8"))
            self.assertIn("all_fp16_fallback", candidate)
            self.assertIn("n/a", candidate)

    def test_queued_or_unverified_records_are_marked_ineligible(self):
        for changes in (
            dict(cache_capacity=dict(available_blocks=1)),
            dict(records=[dict(tokens=[[1, 2]], first_token_counts=[2], tokens_after_prefill=0, scheduler_steps=[])]),
        ):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                self.fixture(directory, **changes)
                result = self.summarize(Path(directory))
                candidate = next(line for line in result.splitlines() if line.startswith("| optimized_int8"))
                self.assertIn("n/a", candidate)
                self.assertNotEqual(candidate.split("|")[-2].strip(), "verified")

    def test_legacy_result_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(directory, schema_version=1)
            with self.assertRaisesRegex(ValueError, "schema"):
                self.summarize(Path(directory))

    def test_int8_label_cannot_hide_an_fp16_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            self.fixture(directory, engine="cube_fp16", kv_policy="fp16")
            with self.assertRaisesRegex(ValueError, "Variant/engine"):
                self.summarize(Path(directory))

    def test_matched_fp16_must_use_the_same_library_and_optimization(self):
        for changes in (dict(cube_optimization="pipeline"), dict(library_sha256="other")):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                self.fixture(directory)
                data = json.loads(Path(directory, "model-candidate.json").read_text())
                data.update(variant="optimized_fp16", engine="cube_fp16", kv_policy="fp16", **changes)
                Path(directory, "model-fp16.json").write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "matched FP16"):
                    self.summarize(Path(directory))


if __name__ == "__main__":
    unittest.main()

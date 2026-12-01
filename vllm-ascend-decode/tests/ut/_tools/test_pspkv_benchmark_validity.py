# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prevent empty INT8 paths and queued batches from becoming speedup claims."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace


class TestBenchmarkValidity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[3] / "benchmarks/pspkv_benchmark_validity.py"
        spec = importlib.util.spec_from_file_location("validity", path)
        cls.api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.api)

    def test_capacity_uses_reserved_fp16_pages_and_rounds_each_request(self):
        result = self.api.cache_capacity(292, 8, 32768, 32)
        self.assertEqual(result["required_blocks"], 2056)
        self.assertFalse(result["sufficient"])
        self.assertTrue(self.api.cache_capacity(2056, 8, 32768, 32)["sufficient"])
        self.assertFalse(self.api.cache_capacity(None, 8, 32768, 32)["sufficient"])

    def test_default_pools_preserve_reference_conditions(self):
        for batch, length, gib in ((1, 512, 4), (8, 512, 4), (1, 32768, 8), (8, 32768, 32)):
            self.assertEqual(self.api.default_kv_bytes(batch, length), gib * 1024**3)

    def test_serial_generation_is_not_a_batch_eight_decode(self):
        evidence = self.api.concurrency_evidence(
            8, 32, [32] * 7 + [1], 31, [dict(requests=1, decode=True, preemptions=0)] * 31
        )
        self.assertFalse(evidence["verified"])
        self.assertEqual(evidence["expected_suffix_tokens"], 248)

    def test_output_barrier_alone_does_not_prove_scheduler_concurrency(self):
        evidence = self.api.concurrency_evidence(
            8, 32, [1] * 8, 248, [dict(requests=1, decode=True, preemptions=0)] * 248
        )
        self.assertFalse(evidence["verified"])

    def test_full_batch_decode_and_preemption_are_distinguished(self):
        steps = [dict(requests=8, decode=True, preemptions=0)] * 31
        self.assertTrue(self.api.concurrency_evidence(8, 32, [1] * 8, 248, steps)["verified"])
        steps = steps + [dict(requests=0, decode=False, preemptions=1)]
        self.assertFalse(self.api.concurrency_evidence(8, 32, [1] * 8, 248, steps)["verified"])

    def test_actual_storage_and_compute_paths_are_reported_separately(self):
        layer = dict(fp16_page_heads=8, int8_page_heads=0, int8_qk_tiles=0, int8_pv_tiles=0)
        evidence = self.api.quantization_evidence("cube_int8", [[layer]])
        self.assertEqual(evidence["status"], "all_fp16_fallback")
        layer["int8_page_heads"] = 8
        self.assertEqual(self.api.quantization_evidence("cube_int8", [[layer]])["status"], "int8_storage_fp16_compute")
        layer["int8_qk_tiles"] = 4
        self.assertEqual(
            self.api.quantization_evidence("cube_int8_pair_pv", [[layer]])["status"], "int8_qk_only_pv_fallback"
        )
        layer["int8_pv_tiles"] = 4
        self.assertEqual(
            self.api.quantization_evidence("cube_int8_pair_pv", [[layer]])["status"], "int8_compute_active"
        )

    def test_scheduler_observer_preserves_output_and_resets_round_state(self):
        output = SimpleNamespace(num_scheduled_tokens={"a": 1, "b": 1}, preempted_req_ids={"c"})
        scheduler = SimpleNamespace(schedule=lambda: output)
        trace = self.api.ScheduleTrace(scheduler)
        self.assertIs(scheduler.schedule(), output)
        self.assertEqual(trace.steps, [dict(requests=2, decode=True, preemptions=1)])
        trace.reset()
        self.assertEqual(trace.steps, [])

    def test_instrumented_attention_cannot_be_an_optimization_speedup(self):
        record = dict(
            schema_version=self.api.SCHEMA_VERSION,
            engine="cube_int8_pair_pv",
            batch=1,
            input_tokens=32768,
            output_tokens=32,
            kv_nmse=5e-5,
            q_nmse=1e-4,
            p_nmse=1e-4,
            cube_optimization="group4_fixed2_vscale_batch_unity",
            cache_capacity=dict(available_blocks=1024),
            records=[
                dict(
                    first_token_counts=[1],
                    tokens_after_prefill=31,
                    scheduler_steps=[dict(requests=1, decode=True, preemptions=0)] * 31,
                )
            ],
            cache_audit=[[dict(fp16_page_heads=1, int8_page_heads=255, int8_qk_tiles=255, int8_pv_tiles=255)]],
        )
        self.assertTrue(self.api.comparison_validity(record)["eligible_for_speedup"])
        for name in self.api.INSTRUMENTED_CUBE_OPTIMIZATIONS:
            with self.subTest(name=name):
                record["cube_optimization"] = name
                result = self.api.comparison_validity(record)
                self.assertFalse(result["eligible_for_speedup"])
                self.assertEqual(result["issues"], ["instrumented_pipeline"])


if __name__ == "__main__":
    unittest.main()

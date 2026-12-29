# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Protocol tests that need no accelerator or installed Ascend plugin."""

import ast
import importlib.util
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class TestMixedProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3]
        for name, path in (
            ("vllm_ascend.ops.pspkv_decode", root / "vllm_ascend/ops/pspkv_decode.py"),
            ("vllm_ascend.ops.pspkv_mixed", root / "vllm_ascend/ops/pspkv_mixed.py"),
        ):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        cls.api = module

    def test_model_cli_covers_compute_policies(self):
        root = Path(__file__).resolve().parents[3]
        tree = ast.parse((root / "benchmarks/bench_pspkv_mixed_cube_vllm.py").read_text())
        option = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--cube-optimization"
        )
        choices = ast.literal_eval(next(kw.value for kw in option.keywords if kw.arg == "choices"))
        self.assertEqual(set(choices), set(self.api.CUBE_OPTIMIZATIONS))

    def test_kernel_and_shell_cover_compute_policies(self):
        root = Path(__file__).resolve().parents[3]
        kernel = (root / "csrc/attention/pspkv_decode/mixed_cube.asc").read_text()
        cases = {int(value) for value in re.findall(r"case (\d+): launch\(", kernel)}
        whitelist = {int(value) for value in re.findall(r"optimizations == (\d+)", kernel)}
        self.assertEqual(cases, set(self.api.CUBE_OPTIMIZATIONS.values()))
        self.assertEqual(whitelist, cases)
        shell = (root / "benchmarks/run_pspkv_mixed_opt.sh").read_text()
        for variable in ("OPT", "PREVIOUS_OPT"):
            pattern = re.search(r'case "\$' + variable + r'" in ([^)]*)\)', shell).group(1)
            expected = set(self.api.CUBE_OPTIMIZATIONS) - {"none"}
            if variable == "PREVIOUS_OPT":
                expected.add("none")
            self.assertEqual(set(pattern.split("|")), expected)

    def test_reject_unsupported_precision(self):
        for mode in (-1, 3, "fp8", True, 1.0):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.api.MixedPolicy(mode)

    def test_packed_value_requires_matching_reader(self):
        baseline = "group4_q_publish_row_bounds"
        packed = f"{baseline}_packed_v"
        api = self.api
        policy = api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, packed)
        self.assertEqual(policy.optimization_flags ^ api.CUBE_OPTIMIZATIONS[baseline], api.MIXED_QUAD_PACKED_VALUE_FLAG)
        with self.assertRaisesRegex(ValueError, "inferred INT8 PV"):
            api.MixedComputePolicy(True, 1e-4, True, 0, 2, packed)
        with self.assertRaisesRegex(ValueError, "inferred INT8 PV"):
            api.MixedComputePolicy(True, 1e-4, False, 1e-4, 2, packed)
        q = torch.empty(1, 4, 128, dtype=torch.float16)
        plain = api.make_mixed_cache(1, 2, q.device)
        cache = api.make_mixed_cache(1, 2, q.device, packed_value=True)
        with self.assertRaisesRegex(ValueError, "same layout"):
            api.mixed_cube_decode(q, None, None, plain, None, policy)
        with self.assertRaisesRegex(ValueError, "same layout"):
            api.mixed_cube_decode(q, None, None, cache, None)
        with self.assertRaisesRegex(ValueError, "matching Cube reader"):
            api.mixed_decode(q, None, None, cache, None)
        with self.assertRaisesRegex(ValueError, "GQA"):
            api.mixed_cube_decode(torch.empty(1, 6, 128), None, None, cache, None, policy)

    def test_packed_value_writer_flag_and_snapshot(self):
        api = self.api
        namespace = torch.ops.pspkv_ascend_mixed
        for packed in (False, True):
            cache = api.make_mixed_cache(2, 1, "cpu", packed_value=packed)
            policy = api.MixedPolicy()
            with patch.object(namespace, "write", create=True) as writer:
                api.mixed_write(None, None, None, None, cache, None, policy)
            with patch.object(namespace, "write_prefill", create=True) as prefill:
                api.mixed_write_prefill(None, None, None, None, cache, None, policy)
            expected = {"packed_value": True} if packed else {}
            self.assertEqual(writer.call_args.kwargs, expected)
            self.assertEqual(prefill.call_args.kwargs, expected)
            size = api.HALF_PAGE_BYTES // 2
            cache.formats[1, 0, 0] = 1
            cache.value[api.HALF_PAGE_BYTES : api.HALF_PAGE_BYTES + size].copy_(
                torch.arange(size, dtype=torch.int32).to(torch.uint8)
            )
            snapshot = api.compact_snapshot(cache, [1])
            self.assertEqual(snapshot.packed_value, packed)
            self.assertFalse(snapshot.writable)
            self.assertEqual(snapshot.value.numel(), size)
            self.assertTrue(torch.equal(snapshot.value, cache.value[api.HALF_PAGE_BYTES : api.HALF_PAGE_BYTES + size]))

    def test_reject_unbounded_error_threshold(self):
        for threshold in (-1, 2, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                self.api.MixedPolicy(max_nmse=threshold)

    def test_multi_request_prefill_closing_events(self):
        self.assertEqual(self.api.closing_indices([135, 512], [135, 647], False), [127, 262, 390, 518, 646])
        self.assertEqual(self.api.closing_indices([127], [127], False), [])

    def test_decode_closes_only_full_pages(self):
        self.assertEqual(self.api.closing_indices([127, 128, 256, 257], [], True), [1, 2])

    def test_fresh_descriptors_partition_ragged_prompts(self):
        self.assertEqual(
            self.api.fresh_page_ranges([135, 0, 256], [135, 135, 391]),
            [(0, 128), (128, 7), (135, 128), (263, 128)],
        )
        for lengths in ([1], [127, 128, 129], [0, 257, 0, 1], [32768] * 8):
            ends = torch.tensor(lengths).cumsum(0).tolist()
            ranges = self.api.fresh_page_ranges(lengths, ends)
            covered = [token for start, count in ranges for token in range(start, start + count)]
            self.assertEqual(covered, list(range(sum(lengths))))
            self.assertTrue(all(0 < count <= 128 for _, count in ranges))
        with self.assertRaises(NotImplementedError):
            self.api.fresh_page_ranges([256], [128])

    def test_cached_prefix_is_rejected(self):
        with self.assertRaises(NotImplementedError):
            self.api.closing_indices([256], [128], False)

    def test_query_precision_guard_has_separate_validated_budget(self):
        kv = self.api.MixedPolicy(max_nmse=1e-6)
        compute = self.api.MixedComputePolicy(max_query_nmse=1e-4)
        self.assertEqual(kv.max_nmse, 1e-6)
        self.assertEqual(compute.max_query_nmse, 1e-4)
        for threshold in (-1, 2, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                self.api.MixedComputePolicy(max_query_nmse=threshold)
        with self.assertRaises(ValueError):
            self.api.MixedComputePolicy(int8_qk="true")
        for threshold in (-1, 2, float("nan"), float("inf")):
            with self.subTest(probability_threshold=threshold), self.assertRaises(ValueError):
                self.api.MixedComputePolicy(max_probability_nmse=threshold)
        with self.assertRaises(ValueError):
            self.api.MixedComputePolicy(int8_pv="true")
        for components in (0, 3, True, 1.0):
            with self.subTest(components=components), self.assertRaises(ValueError):
                self.api.MixedComputePolicy(int8_components=components)
        self.assertEqual(self.api.MixedComputePolicy(int8_components=2).max_query_nmse, 1e-5)

    def test_cube_buffers_have_static_geometry(self):
        q = torch.empty(3, 14, 128, dtype=torch.float16)
        ws = self.api.make_mixed_cube_workspace(q, 2, 4)
        self.assertEqual(ws.diagnostics.shape, (3, 4, 2, 8))
        self.assertEqual(ws.scratch.numel(), self.api.MIXED_CUBE_SCRATCH_BYTES)
        with self.assertRaises(ValueError):
            self.api.make_mixed_cube_workspace(q, 2, 8, decode=ws.decode)

    def test_optimized_workspace_preallocates_separate_page_controls(self):
        q = torch.empty(3, 14, 128, dtype=torch.float16)
        policy = self.api.MixedComputePolicy(int8_components=2, optimization="all")
        ws = self.api.make_mixed_cube_workspace(q, 2, 4, policy=policy, max_pages=17)
        self.assertEqual(ws.routes.numel(), 3 * 2 * 17 * 64)
        self.assertEqual(ws.diagnostics.shape, (3, 4, 2, 16))
        self.assertEqual(policy.optimization_flags, 15)
        for pages in (None, 0, -1, 2.5, True):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                self.api.make_mixed_cube_workspace(q, 2, 4, policy=policy, max_pages=pages)
        self.assertEqual(self.api.MixedComputePolicy(optimization="all").int8_components, 1)
        with self.assertRaises(ValueError):
            self.api.MixedComputePolicy(int8_pv=True, optimization="all")
        for name in (None, [], True, "unknown"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.api.MixedComputePolicy(int8_components=2, optimization=name)

    def test_certificate_is_reported_separately_from_measured_nmse(self):
        q = torch.empty(1, 2, 128, dtype=torch.float16)
        policy = self.api.MixedComputePolicy(int8_components=2, optimization="certificate")
        ws = self.api.make_mixed_cube_workspace(q, 1, 4, policy=policy)
        ws.diagnostics.zero_()
        ws.diagnostics[0, 0, 0, 8:12] = torch.tensor([2e-6, 3e-6, 1, 1])
        audit = self.api.cube_diagnostics(ws)
        self.assertEqual(audit["max_observed_query_nmse"], 0)
        self.assertAlmostEqual(audit["max_query_nmse_upper_bound"], 2e-6)
        self.assertEqual(audit["query_certificate_tiles"], 1)
        self.assertEqual(audit["probability_certificate_tiles"], 1)

    def test_row_and_adaptive_presets_preserve_component_audits(self):
        q = torch.empty(1, 2, 128, dtype=torch.float16)
        for name, flags in (
            ("rows", 31),
            ("adaptive", 47),
            ("rows_adaptive", 63),
            ("query", 79),
            ("rows_query", 95),
            ("pmax", 143),
            ("rows_pmax", 159),
            ("codec", 223),
            ("stream", 415),
            ("resident", 671),
            ("stream_resident", 927),
            ("dual", 1439),
            ("dual_resident", 1951),
            ("deep", 3999),
            ("dual_trace", 6047),
            ("deep_trace", 8095),
            ("vscale", 12191),
            ("vscale_trace", 16287),
            ("vscale_warm", 28575),
            ("vscale_warm_trace", 32671),
            ("group2", 61343),
            ("group2_serial", 126879),
            ("group2_events", 192415),
            ("group2_pack", 323487),
            ("group2_pipe", 454559),
            ("group2_batch", 585631),
            ("group2_batch_events", 716703),
            ("group2_direct", 1109919),
            ("group2_direct_batch", 1634207),
            ("group2_direct_pipe", 1765279),
            ("group2_compact", 4255647),
            ("group2_direct_compact", 5828511),
            ("group2_exchange", 12644255),
            ("group2_direct_exchange", 14217119),
            ("group4", 22605727),
            ("group4_prefetch", 56160159),
            ("group4_rect", 64548767),
            ("group4_events", 64679839),
            ("group4_pbridge", 123269023),
            ("group4_restore", 190377887),
            ("group4_bridge_restore", 257486751),
            ("group4_resident", 525922207),
            ("group4_softmax", 727248799),
            ("group4_softmax_bridge", 794357663),
            ("group4_softmax_resident", 1062793119),
            ("group4_guard", 729345951),
            ("group4_command", 1800990623),
            ("group4_fused", 1803087775),
            ("group4_banks", 3948474271),
            ("group4_banks_events", 3948605343),
            ("group4_ring", 8243441567),
            ("group4_ring_events", 8243572639),
            ("group4_value", 10390925215),
            ("group4_banks_value", 12538408863),
            ("group4_banks_events_value", 12538539935),
            ("group4_ring_value", 16833376159),
            ("group4_ring_events_value", 16833507231),
            ("group4_banks_pipe", 21128474527),
            ("group4_banks_pipe_value", 29718409119),
            ("group4_ring_pipe_value", 34013376415),
            ("group4_exchange", 36160728991),
            ("group4_exchange_value", 44750663583),
            ("group4_exchange_banks_value", 46898147231),
            ("group4_exchange_banks_events_value", 46898278303),
            ("group4_exchange_ring_value", 51193114527),
            ("group4_exchange_banks_pipe_value", 64078147487),
            ("group4_exchange_ring_pipe_value", 68373114783),
            ("group4_cert_q", 115617755039),
            ("group4_cert_p", 184337231775),
            ("group4_cert_qp", 253056708511),
            ("group4_binary_q", 321776185247),
            ("group4_binary_p", 596654092191),
            ("group4_binary_qp", 871531999135),
            ("group4_binary_qp_plain", 826434711455),
            ("group4_chunk_softmax", 1146409906079),
            ("group4_chunk", 3345433161631),
            ("group4_chunk_cert", 3551591591839),
            ("group4_chunk_binary", 4170066882463),
            ("group4_chunk_plain", 3300335873951),
            ("group4_fixed2", 8842991300511),
            ("group4_vscale_batch", 17639084322719),
            ("group4_fixed2_vscale_batch", 26435177344927),
            ("group4_fixed2_chunk", 12141526183839),
            ("group4_unity", 35231270367135),
            ("group4_fixed2_unity", 44027363389343),
            ("group4_vscale_batch_unity", 52823456411551),
            ("group4_fixed2_vscale_batch_unity", 61619549433759),
            ("group4_wait_trace", 61619549437855),
            ("group4_wait_fenced", 131988293615519),
            ("group4_p_proven", 202357037789087),
            ("group4_p_proven_trace", 202357037793183),
            ("group4_score2", 343094526144415),
            ("group4_score2_trace", 343094526148511),
            ("group4_score2_p_proven", 483832014499743),
            ("group4_score2_p_proven_trace", 483832014503839),
            ("group4_p_pipeline", 624569502855071),
            ("group4_p_pipeline_proven", 765306991210399),
            ("group4_p_pipeline_trace", 624569502859167),
            ("group4_p_pipeline_proven_trace", 765306991214495),
            ("group4_p_pipeline_bridge", 765307058319263),
            ("group4_p_pipeline_l1", 1891206965161887),
            ("group4_p_pipeline_batch", 3017106872004511),
            ("group4_p_pipeline_l1_batch", 4143006778847135),
            ("group4_p_pipeline_l1_batch_trace", 4143006778851231),
            ("group4_p_pipeline_l1_static", 5268906685689759),
            ("group4_p_pipeline_l1_static_batch", 7520706499375007),
            ("group4_q_publish", 9772506245951391),
            ("group4_q_publish_row_bounds", 27786904755433375),
        ):
            with self.subTest(name=name):
                policy = self.api.MixedComputePolicy(int8_components=2, optimization=name)
                self.assertEqual(policy.optimization_flags, flags)
                ws = self.api.make_mixed_cube_workspace(q, 1, 4, policy=policy, max_pages=2)
                ws.diagnostics.zero_()
                ws.diagnostics[0, 0, 0, 12:16] = torch.tensor([1, 2, 3, 4])
                audit = self.api.cube_diagnostics(ws)
                self.assertEqual(audit["query_single_tiles"], 1)
                self.assertEqual(audit["probability_single_tiles"], 2)
                self.assertEqual(audit["query_pair_tiles"], 3)
                self.assertEqual(audit["probability_pair_tiles"], 4)
        for name in ("adaptive", "rows_adaptive", "query", "rows_query", "codec"):
            with self.assertRaisesRegex(ValueError, "paired INT8"):
                self.api.MixedComputePolicy(optimization=name)
            # Matched FP16 controls use the same row/transfer preset.
            self.api.MixedComputePolicy(int8_qk=False, optimization=name)

    def test_stage_profile_is_explicit_and_rejects_stale_data(self):
        q = torch.empty(1, 2, 128, dtype=torch.float16)
        policy = self.api.MixedComputePolicy(int8_components=2, optimization="deep_trace")
        ws = self.api.make_mixed_cube_workspace(q, 1, 4, policy=policy, max_pages=4)
        with self.assertRaisesRegex(ValueError, "explicit trace"):
            self.api.cube_stage_statistics(ws, self.api.MixedComputePolicy())
        with self.assertRaisesRegex(RuntimeError, "absent, stale"):
            self.api.cube_stage_statistics(ws, policy)
        start = self.api.MIXED_CUBE_STAGE_OFFSET
        size = 4 * 3 * self.api.MIXED_CUBE_STAGE_WORDS * 8
        records = ws.scratch[start : start + size].view(torch.int64).reshape(4, 3, -1)
        records[..., 0] = self.api.MIXED_CUBE_STAGE_MAGIC
        records[..., 1] = policy.optimization_flags
        records[..., 2] = torch.arange(3)[None, :]
        records[..., 3] = torch.arange(4)[:, None]
        records[..., 4] = 100
        records[..., 5] = 200
        records[..., 8 + 10 * 3 : 11 + 10 * 3] = torch.tensor([2, 20, 15])
        report = self.api.cube_stage_statistics(ws, policy)
        self.assertEqual(len(report["records"]), 12)
        self.assertEqual(report["records"][0]["stages"]["q_prepare"], dict(count=2, total_us=0.4, max_us=0.3))
        self.assertEqual(report["records"][0]["span_us"], 2)
        records[0, 0, 1] = 6047
        with self.assertRaisesRegex(RuntimeError, "another specialization"):
            self.api.cube_stage_statistics(ws, policy)

    def test_quad_trace_rejects_dispatch_to_untraced_fallback(self):
        q = torch.empty(1, 4, 128, dtype=torch.float16)
        for name in ("group4_wait_trace", "group4_wait_fenced"):
            for int8_qk, int8_pv, kv_heads in ((False, False, 2), (True, False, 1), (False, True, 1)):
                policy = self.api.MixedComputePolicy(
                    int8_qk=int8_qk, int8_pv=int8_pv, int8_components=2, optimization=name
                )
                with (
                    self.subTest(name=name, qk=int8_qk, pv=int8_pv, kv_heads=kv_heads),
                    self.assertRaisesRegex(ValueError, "Quad trace requires"),
                ):
                    self.api.make_mixed_cube_workspace(q, kv_heads, policy=policy, max_pages=4)
            for kv_heads in (2, 4):
                policy = self.api.MixedComputePolicy(int8_components=2, optimization=name)
                self.api.make_mixed_cube_workspace(q, kv_heads, policy=policy, max_pages=4)

    def test_quad_trace_labels_and_invalid_records(self):
        q = torch.empty(1, 2, 128, dtype=torch.float16)
        baseline = self.api.CUBE_OPTIMIZATIONS["group4_fixed2_vscale_batch_unity"]
        for name, fenced in (("group4_wait_trace", False), ("group4_wait_fenced", True)):
            with self.subTest(name=name):
                policy = self.api.MixedComputePolicy(int8_components=2, optimization=name)
                masks = self.api.MIXED_CUBE_STAGE_FLAG | self.api.MIXED_QUAD_TRACE_FENCE_FLAG
                self.assertEqual(policy.optimization_flags & ~masks, baseline)
                self.assertEqual(bool(policy.optimization_flags & self.api.MIXED_QUAD_TRACE_FENCE_FLAG), fenced)
                ws = self.api.make_mixed_cube_workspace(q, 1, 4, policy=policy, max_pages=4)
                start = self.api.MIXED_CUBE_STAGE_OFFSET
                size = 4 * 3 * self.api.MIXED_CUBE_STAGE_WORDS * 8
                records = ws.scratch[start : start + size].view(torch.int64).reshape(4, 3, -1)
                records[..., 0] = self.api.MIXED_QUAD_TRACE_MAGIC
                records[..., 1] = policy.optimization_flags
                records[..., 2] = torch.arange(3)[None, :]
                records[..., 3] = torch.arange(4)[:, None]
                records[..., 4] = 100
                records[..., 5] = 300
                records[0, 2, 8 + 3 : 11 + 3] = torch.tensor([2, 100, 75])
                records[0, 2, 64:68] = torch.tensor([120, 150, 180, 230])
                report = self.api.cube_stage_statistics(ws, policy)
                self.assertIn("control" if fenced else "passive", report["kind"])
                aic = report["records"][2]
                self.assertEqual(aic["role"], "aic")
                self.assertEqual(aic["events"][0], [120, 150, 180, 230])
                self.assertEqual(
                    aic["event_names"], ("q_wait_begin", "q_wait_returned", "p_wait_begin", "p_wait_returned")
                )
                self.assertEqual(aic["stages"]["wait_q_and_score_buffer"], dict(count=2, total_us=2, max_us=1.5))
                for word, invalid in (
                    (0, self.api.MIXED_CUBE_STAGE_MAGIC),
                    (1, baseline),
                    (5, 99),
                    (11, -1),
                    (13, 101),
                ):
                    saved = records[0, 2, word].clone()
                    records[0, 2, word] = invalid
                    with self.assertRaises(RuntimeError):
                        self.api.cube_stage_statistics(ws, policy)
                    records[0, 2, word] = saved

    def test_group_workspace_and_counter_scope(self):
        q = torch.empty(1, 2, 128, dtype=torch.float16)
        for name in (
            "group2",
            "group2_serial",
            "group2_events",
            "group2_pack",
            "group2_pipe",
            "group2_batch",
            "group2_batch_events",
            "group2_direct",
            "group2_direct_batch",
            "group2_direct_pipe",
            "group2_compact",
            "group2_direct_compact",
            "group2_exchange",
            "group2_direct_exchange",
            "group4",
            "group4_prefetch",
            "group4_rect",
            "group4_events",
            "group4_pbridge",
            "group4_restore",
            "group4_bridge_restore",
            "group4_resident",
            "group4_softmax",
            "group4_softmax_bridge",
            "group4_softmax_resident",
            "group4_guard",
            "group4_command",
            "group4_fused",
            "group4_banks",
            "group4_banks_events",
            "group4_ring",
            "group4_ring_events",
            "group4_value",
            "group4_banks_value",
            "group4_banks_events_value",
            "group4_ring_value",
            "group4_ring_events_value",
            "group4_banks_pipe",
            "group4_banks_pipe_value",
            "group4_ring_pipe_value",
            "group4_exchange",
            "group4_exchange_value",
            "group4_exchange_banks_value",
            "group4_exchange_banks_events_value",
            "group4_exchange_ring_value",
            "group4_exchange_banks_pipe_value",
            "group4_exchange_ring_pipe_value",
            "group4_cert_q",
            "group4_cert_p",
            "group4_cert_qp",
            "group4_binary_q",
            "group4_binary_p",
            "group4_binary_qp",
            "group4_binary_qp_plain",
            "group4_chunk_softmax",
            "group4_chunk",
            "group4_chunk_cert",
            "group4_chunk_binary",
            "group4_chunk_plain",
            "group4_fixed2",
            "group4_vscale_batch",
            "group4_fixed2_vscale_batch",
            "group4_fixed2_chunk",
            "group4_unity",
            "group4_fixed2_unity",
            "group4_vscale_batch_unity",
            "group4_fixed2_vscale_batch_unity",
            "group4_wait_trace",
            "group4_wait_fenced",
            "group4_p_proven",
            "group4_p_proven_trace",
            "group4_score2",
            "group4_score2_trace",
            "group4_score2_p_proven",
            "group4_score2_p_proven_trace",
            "group4_p_pipeline",
            "group4_p_pipeline_proven",
            "group4_p_pipeline_trace",
            "group4_p_pipeline_proven_trace",
            "group4_p_pipeline_bridge",
            "group4_p_pipeline_l1",
            "group4_p_pipeline_batch",
            "group4_p_pipeline_l1_batch",
            "group4_p_pipeline_l1_batch_trace",
            "group4_p_pipeline_l1_static",
            "group4_p_pipeline_l1_static_batch",
            "group4_q_publish",
            "group4_q_publish_row_bounds",
        ):
            with self.assertRaisesRegex(ValueError, "paired INT8"):
                self.api.MixedComputePolicy(optimization=name)
            compute = self.api.MixedComputePolicy(True, 1e-4, True, 1e-4, 2, name)
            ws = self.api.make_mixed_cube_workspace(q, 1, 4, policy=compute, max_pages=8)
            self.assertEqual(ws.scratch.numel(), (10 if name.startswith("group4") else 6) * 1024**2)
            ws.diagnostics.zero_()
            begin = self.api.MIXED_GROUP_COUNTER_OFFSET
            counters = ws.scratch[begin : begin + 4 * 64].view(torch.int32).reshape(4, 16)
            counters[:, :6] = torch.tensor([1, 2, 3, 4, 4, 8])
            diagnostics = self.api.cube_diagnostics(ws)
            self.assertEqual(diagnostics["grouped_qk_joined"], 4)
            self.assertEqual(diagnostics["grouped_pv_joined"], 8)
            self.assertEqual(diagnostics["grouped_groups"], 16)
            self.assertEqual(diagnostics["grouped_pages"], 32)
            self.assertFalse(diagnostics["budget_violation"])

    def test_reconstruction_l1_certificate_bounds_nmse(self):
        # Independent FP64 norms validate the certificate across dense/sparse
        # distributions, cancellation, zeros, tails and a wide dynamic range.
        generator = torch.Generator().manual_seed(1126)
        sources = torch.randn(768, 128, generator=generator)
        sources *= torch.logspace(-18, 18, 768)[:, None]
        sources[::3, :96] = 0
        sources[0].zero_()
        scale = (sources.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-30)
        normalized = sources / scale
        hi = normalized.round().clamp(-127, 127)
        lo = ((normalized - hi) * 128).round()
        reconstructed = (hi + lo / 128) * scale
        error = (reconstructed - sources).double()
        actual = error.square().sum(-1) / (sources.double().square().sum(-1) + 1e-20)
        bound = 1.01 * error.abs().sum(-1).square() / (sources.double().abs().amax(-1).square() + 1e-20)
        self.assertTrue((actual <= bound).all())
        self.assertGreater(int((bound <= 1e-5).sum()), 700)

    def test_payload_is_distinct_from_reserved_memory(self):
        cache = self.api.make_mixed_cache(2, 1, torch.device("cpu"))
        cache.formats[0, 0, 0] = 1
        stats = self.api.snapshot_statistics(cache, {0: 128, 1: 10})
        self.assertEqual(stats["valid_kv_payload_bytes"], 37888)
        self.assertEqual(stats["active_page_span_bytes"], 98304)
        self.assertEqual(stats["arena_reserved_bytes"], 131072)

    def test_budget_violation_survives_step_diagnostics_reset(self):
        q = torch.empty(1, 2, 128, dtype=torch.float16)
        ws = self.api.make_mixed_cube_workspace(q, 1, 4)
        ws.diagnostics.zero_()
        self.assertFalse(self.api.cube_diagnostics(ws)["budget_violation"])
        ws.scratch[self.api.MIXED_CUBE_STICKY_OFFSET] = 16
        ws.diagnostics.zero_()
        self.assertTrue(self.api.cube_diagnostics(ws)["budget_violation"])

    def test_quantized_tail_is_rejected(self):
        cache = self.api.make_mixed_cache(1, 1, torch.device("cpu"))
        cache.formats[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "incomplete tail"):
            self.api.snapshot_statistics(cache, {0: 127})

    def test_compacted_snapshot_cannot_be_appended(self):
        cache = self.api.make_mixed_cache(1, 1, torch.device("cpu"))
        cache.key.zero_()
        cache.value.zero_()
        packed = self.api.compact_snapshot(cache, [0])
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.api.mixed_write(None, None, None, None, packed, None, self.api.MixedPolicy())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.api.compact_snapshot(cache, [0, 0])


if __name__ == "__main__":
    unittest.main()

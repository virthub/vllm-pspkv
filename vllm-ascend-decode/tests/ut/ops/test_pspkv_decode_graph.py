# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests; device graph replay is covered by the NPU benchmark."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class TestDecodeGraph(unittest.TestCase):
    def setUp(self):
        self.modules = patch.dict(sys.modules)
        self.modules.start()
        self.addCleanup(self.modules.stop)
        extra = types.ModuleType("vllm_ascend.ascend_forward_context")
        extra._EXTRA_CTX = types.SimpleNamespace(capturing=True)
        base = types.ModuleType("vllm_ascend.attention.pspkv_decode")
        base.PspkvC8AttentionBackendImpl = type("Base", (), {})
        base.configure_pspkv_decode = lambda *a, **kw: None
        base.disable_pspkv_decode = lambda *a, **kw: None
        base.decode_lengths = lambda *a: self.fail("Graph must not stage CPU lengths")
        av = types.ModuleType("vllm_ascend.attention.attention_v1")
        av.AscendAttentionState = types.SimpleNamespace(DecodeOnly="decode")
        self.context = types.SimpleNamespace()
        forward = types.ModuleType("vllm.forward_context")
        forward.get_forward_context = lambda: self.context
        for module in (extra, base, av, forward):
            sys.modules[module.__name__] = module
        path = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/pspkv_decode_opt.py"
        spec = importlib.util.spec_from_file_location("decode_graph_under_test", path)
        self.api = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.api
        spec.loader.exec_module(self.api)

    def fixture(self):
        ns = types.SimpleNamespace
        query = torch.ones(2, 2, 128, dtype=torch.float16)
        scales = (torch.ones(1, 128),) * 4
        workspace = ns(
            partials=torch.empty(2, 2, 8, 144),
            logsumexp=torch.empty(2, 2, 8),
            status=torch.empty(2, 2, 8, dtype=torch.int32),
            splits=8,
        )
        impl = self.api.PspkvC8OptimizedImpl()
        impl._pspkv_decode_state = ns(workspace=workspace, scales=scales, max_batch=2)
        impl._pspkv_write_state = self.api.QuantWriteState(
            scales,
            torch.empty(2, 8, dtype=torch.int32),
            True,
            graph_enabled=True,
            live_lengths=torch.empty(2, dtype=torch.int32),
        )
        impl._pspkv_decode_calls = impl._pspkv_write_calls = 0
        impl.vllm_config = ns(kv_transfer_config=None)
        impl.key_cache = impl.value_cache = torch.empty(2, 128, 1, 128, dtype=torch.int8)
        impl.scale = 128**-0.5
        meta = ns(
            attn_state="decode",
            max_query_len=1,
            num_prefills=0,
            num_actual_tokens=1,
            seq_lens_list=[1],
            seq_lens=torch.tensor([999], dtype=torch.int32),
            seq_lens_gpu=torch.tensor([1, 999], dtype=torch.int32),
            block_tables=torch.zeros(2, 1, dtype=torch.int32),
            slot_mapping=torch.tensor([0, -1], dtype=torch.int64),
        )
        return impl, meta, query, torch.empty_like(query), ns(layer_name="layer.0")

    def test_graph_captures_custom_op_and_padded_rows(self):
        impl, meta, query, output, layer = self.fixture()
        calls = []
        ops = types.SimpleNamespace(
            pspkv_ascend_write=types.SimpleNamespace(scatter=lambda *args: calls.append(("write", args))),
            pspkv_ascend_decode=types.SimpleNamespace(paged=lambda *args: calls.append(("decode", args))),
        )
        with patch.object(self.api.torch, "ops", ops):
            impl.forward(layer, query, query[:, :1], query[:, :1], None, meta, output)
        self.assertEqual([name for name, _ in calls], ["write", "decode"])
        self.assertEqual(calls[1][1][7].numel(), 2)
        self.assertEqual(calls[1][1][7].tolist(), [1, 0])
        self.assertEqual(calls[1][1][7].data_ptr(), impl._pspkv_write_state.live_lengths.data_ptr())
        self.assertEqual(meta.seq_lens_gpu[1], 999)
        self.assertEqual(len(impl._pspkv_write_state.capture_inputs), 1)

    def test_live_lengths_are_shared_and_refresh_in_next_forward(self):
        impl, meta, _, _, _ = self.fixture()
        state = impl._pspkv_write_state
        first = self.api.graph_live_lengths(meta, torch.device("cpu"), 2, state)
        second = self.api.graph_live_lengths(meta, torch.device("cpu"), 2, state)
        self.assertIs(first, second)
        another_layer = self.api.QuantWriteState(
            state.coefficients, state.status, True, graph_enabled=True, live_lengths=torch.empty(2, dtype=torch.int32)
        )
        shared = self.api.graph_live_lengths(meta, torch.device("cpu"), 2, another_layer)
        self.assertIs(first, shared)
        meta.slot_mapping[1] = 128
        meta.seq_lens_gpu[1] = 7
        self.context = types.SimpleNamespace()
        refreshed = self.api.graph_live_lengths(meta, torch.device("cpu"), 2, state)
        self.assertEqual(first.data_ptr(), refreshed.data_ptr())
        self.assertEqual(refreshed.tolist(), [1, 7])

    def test_rejects_cpu_only_metadata_for_npu_capture(self):
        meta = types.SimpleNamespace(seq_lens=torch.tensor([1], dtype=torch.int32))
        with self.assertRaisesRegex(RuntimeError, "CPU lengths are unsafe"):
            self.api.graph_decode_lengths(meta, torch.device("npu") if hasattr(torch, "npu") else torch.device("meta"))

    def test_rejects_prefill_graph_and_releasing_captured_workspace(self):
        impl, meta, query, output, layer = self.fixture()
        meta.max_query_len = 128
        with self.assertRaises(NotImplementedError):
            impl.forward(layer, query, query[:, :1], query[:, :1], None, meta, output)
        impl._pspkv_write_state.capture_inputs["bucket"] = (query,)
        with self.assertRaisesRegex(RuntimeError, "destroy the engine"):
            self.api.disable_optimized_decode(types.SimpleNamespace(impl=impl))


if __name__ == "__main__":
    unittest.main()

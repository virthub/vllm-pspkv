# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed graph lifetime and fixed-shape writer contracts, without an NPU."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


class TestMixedCubeGraph(unittest.TestCase):
    def setUp(self):
        saved = patch.dict(sys.modules)
        saved.start()
        self.addCleanup(saved.stop)
        ns = types.SimpleNamespace
        modules = {
            "vllm_ascend.ascend_forward_context": ns(_EXTRA_CTX=ns(capturing=True)),
            "vllm.forward_context": ns(get_forward_context=lambda: ns()),
            "vllm_ascend.attention.attention_v1": ns(
                AscendAttentionBackendImpl=type("Native", (), {}),
                AscendAttentionState=ns(DecodeOnly="decode", PrefillNoCache="prefill"),
                AttentionType=ns(DECODER="decoder"),
            ),
            "vllm_ascend.attention.pspkv_decode": ns(decode_lengths=lambda *args: self.fail("CPU lengths in capture")),
            "vllm_ascend.attention.pspkv_decode_opt": ns(graph_live_lengths=self.live_lengths),
        }
        for name, values in modules.items():
            module = types.ModuleType(name)
            module.__dict__.update(vars(values))
            sys.modules[name] = module
        root = Path(__file__).resolve().parents[3]
        for name in ("ops.pspkv_decode", "ops.pspkv_mixed", "attention.pspkv_mixed"):
            spec = importlib.util.spec_from_file_location(
                "vllm_ascend." + name, root / "vllm_ascend" / (name.replace(".", "/") + ".py")
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        self.api = module
        self.ops = sys.modules["vllm_ascend.ops.pspkv_mixed"]

    @staticmethod
    def live_lengths(metadata, device, batch, state):
        torch.mul(metadata.seq_lens_gpu[:batch], metadata.slot_mapping[:batch] >= 0, out=state.live_lengths[:batch])
        return state.live_lengths[:batch]

    def fixture(self):
        ns = types.SimpleNamespace
        q = torch.ones(2, 2, 128, dtype=torch.float16)
        cube = self.ops.make_mixed_cube_workspace(q, 1, 4)
        state = self.api.MixedState(
            self.ops.make_mixed_cache(2, 1, torch.device("cpu")),
            self.ops.MixedPolicy(max_nmse=5e-5),
            cube.decode,
            torch.empty(2, 1, 8, dtype=torch.int32),
            2,
            2,
            cube,
            self.ops.MixedComputePolicy(True, 1e-4),
            graph_enabled=True,
            live_lengths=torch.empty(2, dtype=torch.int32),
        )
        impl = self.api.PspkvMixedAttentionImpl()
        impl._pspkv_mixed = state
        impl._pspkv_mixed_writes = impl._pspkv_mixed_decodes = impl._pspkv_mixed_prefills = 0
        impl.scale = 128**-0.5
        metadata = ns(
            num_actual_tokens=1,
            seq_lens_list=[1],
            max_query_len=1,
            num_prefills=0,
            attn_state=None,
            seq_lens_gpu=torch.tensor([1, 999], dtype=torch.int32),
            slot_mapping=torch.tensor([0, -1], dtype=torch.int32),
            block_tables=torch.zeros(2, 1, dtype=torch.int32),
        )
        return impl, metadata, q, q[:, :1].clone(), torch.empty_like(q), ns(layer_name="layer.0")

    def test_capture_uses_fixed_slot_candidates_and_preserves_both_budgets(self):
        impl, meta, q, kv, out, layer = self.fixture()
        calls = []
        with (
            patch.object(self.api, "mixed_write", lambda *a: calls.append(("write", a))),
            patch.object(self.api, "mixed_cube_decode", lambda *a: calls.append(("decode", a))),
        ):
            impl.forward(layer, q, kv, kv, None, meta, out)
        self.assertEqual([name for name, _ in calls], ["write", "decode"])
        self.assertEqual(calls[0][1][3].data_ptr(), meta.slot_mapping.data_ptr())
        self.assertEqual(calls[1][1][1].tolist(), [1, 0])
        self.assertEqual(calls[0][1][-1].max_nmse, 5e-5)
        self.assertEqual(calls[1][1][5].max_query_nmse, 1e-4)
        self.assertTrue(calls[1][1][5].int8_qk)
        self.assertEqual(len(impl._pspkv_mixed.capture_inputs), 1)

    def test_changed_bucket_addresses_and_early_release_are_rejected(self):
        impl, meta, q, kv, out, layer = self.fixture()
        with patch.object(self.api, "mixed_write"), patch.object(self.api, "mixed_cube_decode"):
            impl.forward(layer, q, kv, kv, None, meta, out)
            meta.block_tables = torch.ones_like(meta.block_tables)
            with self.assertRaisesRegex(RuntimeError, "addresses changed"):
                impl.forward(layer, q, kv, kv, None, meta, out)
        with self.assertRaisesRegex(RuntimeError, "Destroy the engine"):
            self.api.disable_mixed_attention(types.SimpleNamespace(impl=impl))

    def test_prefill_cannot_be_misclassified_as_a_decode_graph(self):
        impl, meta, q, kv, out, layer = self.fixture()
        meta.max_query_len = 128
        with self.assertRaisesRegex(NotImplementedError, "decode-only"):
            impl.forward(layer, q, kv, kv, None, meta, out)

    def test_unsupported_optimization_engines_are_rejected(self):
        for engine in ("vector", "cube_int8_pv"):
            with self.subTest(engine=engine), self.assertRaises(ValueError):
                self.api.configure_mixed_attention(
                    types.SimpleNamespace(impl=object()),
                    policy=self.ops.MixedPolicy(),
                    engine=engine,
                    cube_optimization="all",
                )

    def test_pfa_rejects_nonuniform_prompts_before_reading_inputs(self):
        impl, _, q, kv, out, _ = self.fixture()
        impl._pspkv_mixed = self.api.replace(impl._pspkv_mixed, prefill_engine="prompt_bnsd")
        for ends in ([], [1, 3], [0]):
            with self.subTest(ends=ends), self.assertRaisesRegex(NotImplementedError, "uniform"):
                impl.forward_fresh_prefill(q, kv, kv, types.SimpleNamespace(actual_seq_lengths_q=ends), out, None)

    def test_pfa_preserves_sequence_and_head_layout(self):
        impl, _, _, _, _, _ = self.fixture()
        impl._pspkv_mixed = self.api.replace(impl._pspkv_mixed, prefill_engine="prompt_bnsd")
        impl.num_heads, impl.num_kv_heads, impl.head_size = 2, 1, 128
        impl._pspkv_prefill_pfa_calls = 0
        q = torch.arange(4 * 2 * 128, dtype=torch.float16).reshape(4, 2, 128)
        kv, out = q[:, :1], torch.empty_like(q)
        seen = []

        def attention(query, key, value, **kwargs):
            seen.append((query, key, value, kwargs))
            return query.clone()

        with patch.object(torch.ops, "npu", types.SimpleNamespace(npu_prompt_flash_attention=attention)):
            impl.forward_fresh_prefill(
                q, kv, kv, types.SimpleNamespace(actual_seq_lengths_q=[2, 4], attn_mask=None), out, None
            )
        self.assertTrue(torch.equal(out, q))
        self.assertTrue(torch.equal(seen[0][0][1, 1], q[2:, 1]))
        centered = kv[:2, 0] - kv[:2, 0].float().mean(dim=0).half()
        self.assertTrue(torch.equal(seen[0][1][0, 0], centered))
        self.assertEqual(seen[0][3]["actual_seq_lengths"], [2, 2])
        self.assertEqual(impl._pspkv_prefill_pfa_calls, 1)

    def test_single_and_pair_engines_keep_their_explicit_components(self):
        ops = types.SimpleNamespace(cube=object(), cube_opt=object(), cube_pair=object(), cube_pair_opt=object())
        for engine, components in (("cube_fp16", 1), ("cube_int8", 1), ("cube_int8_pair", 2)):
            with (
                self.subTest(engine=engine),
                patch.object(torch.ops, "pspkv_ascend_mixed", ops),
                patch.object(self.api, "MixedComputePolicy", wraps=self.ops.MixedComputePolicy) as policy,
                self.assertRaisesRegex(TypeError, "unmodified native"),
            ):
                self.api.configure_mixed_attention(
                    types.SimpleNamespace(impl=object()),
                    policy=self.ops.MixedPolicy(),
                    engine=engine,
                    cube_optimization="all",
                )
            self.assertEqual(policy.call_args.args[4], components)


if __name__ == "__main__":
    unittest.main()

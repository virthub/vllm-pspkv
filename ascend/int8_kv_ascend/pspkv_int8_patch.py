"""Runtime activation of the vllm-ascend C8 INT8 KV cache path.

This is a *research* patch used to evaluate the existing C8 FIA-antiquant
backend on an unquantized FP16 checkpoint.  It is intentionally a pure
Python monkeypatch so we can iterate without rebuilding the C++ extension.

It does three things:
  1. route the ASCEND attention backend to AscendC8AttentionBackendImpl;
  2. make the base impl accept int8 KV even without a ModelSlim quant config;
  3. give layers default per-tensor C8 scales when the checkpoint has none.
"""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn


class _FakeQuantConfig:
    """Minimal quant-config stand-in used only during impl construction."""

    enable_c8_quant = True


def _real_get_current_vllm_config(av):
    return av.get_current_vllm_config


def install() -> None:
    if os.environ.get("PSPKV_INT8_KV", "0") != "1":
        return

    import vllm_ascend.attention.attention_v1 as av

    if getattr(av, "_pspkv_int8_installed", False):
        return

    # CacheConfig's pydantic Literal does not include plain "int8".  Build the
    # engine config normally (with --kv-cache-dtype auto) and then force the
    # internal cache dtype to int8 before the engine/core process is spawned.
    import vllm.engine.arg_utils as ea
    import vllm.v1.attention.selector as sel

    # The selector asserts that kv_cache_dtype is a member of the static
    # CacheDType Literal.  Extend the accepted set with plain int8 for our
    # research path (the config itself has already been forced above).
    real_get_args = sel.get_args
    sel.get_args = lambda tp: tuple(list(real_get_args(tp)) + (["int8"] if tp is sel.CacheDType else []))

    orig_create_cfg = ea.EngineArgs.create_engine_config

    def create_engine_config(self, *args, **kwargs):
        cfg = orig_create_cfg(self, *args, **kwargs)
        if os.environ.get("PSPKV_INT8_KV", "0") == "1":
            object.__setattr__(cfg.cache_config, "cache_dtype", "int8")
        return cfg

    ea.EngineArgs.create_engine_config = create_engine_config

    real_get = _real_get_current_vllm_config(av)

    def fake_get():
        cfg = real_get()
        if os.environ.get("PSPKV_INT8_KV", "0") != "1":
            return cfg
        try:
            cfg = copy.copy(cfg)
            cfg.quant_config = _FakeQuantConfig()
        except Exception:
            pass
        return cfg

    orig_get_impl = av.AscendAttentionBackend.get_impl_cls
    orig_init = av.AscendAttentionBackendImpl.__init__
    orig_prepare = av.AscendC8AttentionBackendImpl._prepare_c8_scales
    orig_c8_decode = av.AscendC8AttentionBackendImpl._forward_c8_decode

    def c8_decode_torch(self, query, attn_metadata, output, layer):
        if os.environ.get("PSPKV_INT8_TRITON", "0") == "1":
            import sys as _sys
            _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from triton_int8_decode import triton_decode_int8
            seq_lens = list(attn_metadata.seq_lens_list)
            if len(seq_lens) != 1:
                return orig_c8_decode(self, query, attn_metadata, output, layer)
            self._prepare_c8_scales(layer, query.device)
            num_block, block_size, _, _ = self.key_cache.shape
            if os.environ.get("PSPKV_INT8_DEBUG", "0") == "1":
                print("CACHE", self.key_cache.shape, self.key_cache.stride(), self.key_cache.is_contiguous(), block_size, self.num_kv_heads, self.head_size, flush=True)
            Hq, Hkv, D = self.num_heads, self.num_kv_heads, self.head_size
            ks = layer._c8_k_scale.reshape(Hkv, D).to(torch.float16).contiguous()
            ko = layer._c8_k_offset.reshape(Hkv, D).to(torch.float16).contiguous()
            vs = layer._c8_v_scale.reshape(Hkv, D).to(torch.float16).contiguous()
            vo = layer._c8_v_offset.reshape(Hkv, D).to(torch.float16).contiguous()
            q = query[:1].reshape(1, Hq, D).contiguous()
            sl = torch.tensor(seq_lens, dtype=torch.int32, device=query.device)
            out = triton_decode_int8(q, self.key_cache, self.value_cache, ks, ko, vs, vo,
                                     attn_metadata.block_tables, sl, self.scale, block_size)
            if os.environ.get("PSPKV_INT8_COMPARE", "0") == "1":
                ref = torch.empty_like(output)
                orig_c8_decode(self, query, attn_metadata, ref, layer)
                a = out.reshape(-1).float(); b = ref[:1].reshape(-1).float()
                cos = torch.nn.functional.cosine_similarity(a[None], b[None]).item()
                print("COMPARE max_abs", (a-b).abs().max().item(), "cos", cos, flush=True)
            output[:1] = out.reshape(1, Hq, D)
            return output
        if os.environ.get("PSPKV_INT8_TORCH", "0") != "1":
            return orig_c8_decode(self, query, attn_metadata, output, layer)
        seq_lens = list(attn_metadata.seq_lens_list)
        if len(seq_lens) != 1:
            return orig_c8_decode(self, query, attn_metadata, output, layer)
        num_block, block_size, _, _ = self.key_cache.shape
        k3 = self.key_cache.reshape(num_block, block_size, -1)
        v3 = self.value_cache.reshape(num_block, block_size, -1)
        dense_k, dense_v = self._dequant_paged_kv_to_dense(
            k3, v3, attn_metadata.block_tables, seq_lens, query.dtype, layer
        )
        q = query[0]
        k = dense_k
        v = dense_v
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # scores: [H, 1, S]; probs: [H, 1, S]; out: [H, D]
        scores = torch.einsum("hd,skd->hsk", q, k) * self.scale
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hsk,skd->hd", probs, v)
        output[:1] = out.unsqueeze(0)
        return output

    def get_impl_cls(*args):
        if os.environ.get("PSPKV_INT8_KV", "0") == "1":
            return av.AscendC8AttentionBackendImpl
        return orig_get_impl(*args)

    def init(self, *args, **kwargs):
        if os.environ.get("PSPKV_INT8_KV", "0") == "1":
            av.get_current_vllm_config = fake_get
            try:
                orig_init(self, *args, **kwargs)
            finally:
                av.get_current_vllm_config = real_get
        else:
            orig_init(self, *args, **kwargs)

    def prepare_c8_scales(self, layer, device):
        if not hasattr(layer, "k_cache_scale"):
            dtype = torch.float16
            scale = float(os.environ.get("PSPKV_INT8_SCALE", "0.0625"))
            n = self.num_kv_heads * self.head_size
            layer.k_cache_scale = nn.Parameter(torch.full((n,), scale, dtype=dtype), requires_grad=False)
            layer.k_cache_offset = nn.Parameter(torch.zeros(n, dtype=dtype), requires_grad=False)
            layer.v_cache_scale = nn.Parameter(torch.full((n,), scale, dtype=dtype), requires_grad=False)
            layer.v_cache_offset = nn.Parameter(torch.zeros(n, dtype=dtype), requires_grad=False)
        return orig_prepare(self, layer, device)

    av.AscendAttentionBackend.get_impl_cls = staticmethod(get_impl_cls)
    av.AscendAttentionBackendImpl.__init__ = init
    av.AscendC8AttentionBackendImpl._prepare_c8_scales = prepare_c8_scales
    av.AscendC8AttentionBackendImpl._forward_c8_decode = c8_decode_torch
    av._pspkv_int8_installed = True

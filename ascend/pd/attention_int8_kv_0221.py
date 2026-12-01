"""INT8 KV-cache attention for vLLM-Ascend (PSP-KV research path).

This module activates the existing C8 per-channel INT8 KV implementation on an
unquantized FP16/BF16 checkpoint.  It is intentionally opt-in via
``VLLM_ASCEND_INT8_KV=1`` so the stock Ascend path is untouched.

The current prototype reuses the vendor FIA antiquant decode path; the
``csrc/attention/int8_kv`` directory contains the place where the fused
Ascend C kernels (quantize-on-write / dequantize-in-attention) will live.
"""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn


class _FakeQuantConfig:
    enable_c8_quant = True


def _enabled() -> bool:
    return os.environ.get("VLLM_ASCEND_INT8_KV", "0") == "1"


def install() -> None:
    if not _enabled():
        return

    import vllm_ascend.attention.attention_v1 as av

    if getattr(av, "_vllm_ascend_int8_kv_installed", False):
        return

    # CacheConfig's pydantic Literal has no plain "int8".  Build the config
    # with --kv-cache-dtype auto, then force the internal dtype before the
    # engine core is spawned.
    import vllm.engine.arg_utils as ea
    import vllm.v1.attention.selector as sel

    real_get_args = sel.get_args
    sel.get_args = lambda tp: tuple(
        list(real_get_args(tp)) + (["int8"] if tp is sel.CacheDType else [])
    )

    real_get_attn_backend = sel.get_attn_backend

    def get_attn_backend(*args, **kwargs):
        args = list(args)
        if len(args) >= 3 and args[2] == "int8":
            args[2] = "auto"
        if kwargs.get("kv_cache_dtype") == "int8":
            kwargs["kv_cache_dtype"] = "auto"
        return real_get_attn_backend(*args, **kwargs)

    sel.get_attn_backend = get_attn_backend

    orig_create_cfg = ea.EngineArgs.create_engine_config

    def create_engine_config(self, *args, **kwargs):
        cfg = orig_create_cfg(self, *args, **kwargs)
        if _enabled():
            object.__setattr__(cfg.cache_config, "cache_dtype", "int8")
        return cfg

    ea.EngineArgs.create_engine_config = create_engine_config

    real_get = av.get_current_vllm_config

    def fake_get():
        cfg = real_get()
        if not _enabled():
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

    def get_impl_cls(*args):
        if _enabled():
            return av.AscendC8AttentionBackendImpl
        return orig_get_impl(*args)

    def init(self, *args, **kwargs):
        if _enabled():
            av.get_current_vllm_config = fake_get
            try:
                orig_init(self, *args, **kwargs)
            finally:
                av.get_current_vllm_config = real_get
        else:
            orig_init(self, *args, **kwargs)

    def prepare_c8_scales(self, layer, device):
        if not hasattr(layer, "k_cache_scale") or layer.k_cache_scale.numel() == 1:
            dtype = torch.bfloat16
            scale = float(os.environ.get("VLLM_ASCEND_INT8_KV_SCALE", "0.0625"))
            n = self.num_kv_heads * self.head_size
            layer.k_cache_scale = nn.Parameter(torch.full((n,), scale, dtype=dtype), requires_grad=False)
            layer.k_cache_offset = nn.Parameter(torch.zeros(n, dtype=dtype), requires_grad=False)
            layer.v_cache_scale = nn.Parameter(torch.full((n,), scale, dtype=dtype), requires_grad=False)
            layer.v_cache_offset = nn.Parameter(torch.zeros(n, dtype=dtype), requires_grad=False)
        return orig_prepare(self, layer, device)

    av.AscendAttentionBackend.get_impl_cls = staticmethod(get_impl_cls)
    av.AscendAttentionBackendImpl.__init__ = init
    av.AscendC8AttentionBackendImpl._prepare_c8_scales = prepare_c8_scales
    av._vllm_ascend_int8_kv_installed = True


AscendInt8KVAttentionBackendImpl = None


def quantize_kv_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    k_scale: torch.Tensor,
    k_offset: torch.Tensor,
    v_scale: torch.Tensor,
    v_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel INT8 quantize (prototype reference)."""
    k = torch.clamp(torch.round(key * (1.0 / k_scale) + k_offset), -128, 127).to(torch.int8)
    v = torch.clamp(torch.round(value * (1.0 / v_scale) + v_offset), -128, 127).to(torch.int8)
    return k, v


def dequantize_kv_int8(
    key: torch.Tensor,
    value: torch.Tensor,
    k_scale: torch.Tensor,
    k_offset: torch.Tensor,
    v_scale: torch.Tensor,
    v_offset: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    k = (key.to(dtype) - k_offset) * k_scale
    v = (value.to(dtype) - v_offset) * v_scale
    return k, v

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the PSP-KV attention backend.

Covers the pure helpers (fp8/fp4 dequant, int decode-scale write-back, byte
cache views), the byte-buffer cache specs and the budget function, the backend
classmethods, the attention impl constructor, and the metadata builder's
fail-closed rejection of speculative decoding. No CUDA device is required.
"""

import os

import pytest
import torch

from vllm.config import ModelConfig, SpeculativeConfig, VllmConfig
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends import psp_kv_attn as backend_module
from vllm.v1.attention.backends.psp_kv_attn import (
    PSP_KV_BLOCK_SIZE,
    PSPKVAttentionBackend,
    PSPKVAttentionImpl,
    PSPKVAttentionMetadataBuilder,
    _dequant_fp8,
    _dequant_one_block,
    _fp4_byte_table,
    _psp_fmt_k,
    _psp_fmt_v,
    _pspkv_int_fmt,
    _write_int_decode_scales,
    psp_kv_flat_byte_caches,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    PSPKVAttentionSpec,
    PSPKVSlidingWindowSpec,
    SlidingWindowSpec,
    _psp_kv_avg_bytes,
    psp_kv_spec_from_attention_spec,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _full_spec(**kwargs) -> FullAttentionSpec:
    defaults = dict(
        block_size=128, num_kv_heads=8, head_size=64, dtype=torch.float16
    )
    defaults.update(kwargs)
    return FullAttentionSpec(**defaults)


# ---------------------------------------------------------------------------
# Format helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("int8", 4),
        ("w8a8", 4),
        ("4", 4),
        ("int4", 3),
        ("fp4", 3),
        ("e2m1", 3),
        ("nvfp4", 3),
        ("3", 3),
        ("e4m3", 0),
        ("lossless", 0),
        ("", 0),
    ],
)
def test_pspkv_int_fmt(name, expected, monkeypatch):
    monkeypatch.setenv("PSPKV_PRECISION", name)
    assert _pspkv_int_fmt() == expected


@pytest.mark.parametrize(
    ("packed", "k_fmt", "v_fmt"),
    [
        (4, 4, 4),  # int8 sentinel: uniform K=V=int8, never unpacked
        (13, 1, 3),  # fp8 K + fp4 V: 1 | (3 << 2)
        (15, 3, 3),  # fp4 K + fp4 V
        (3, 3, 3),  # legacy uniform codes below 4 mean K=V=<code>
        (1, 1, 1),
        (0, 0, 0),
    ],
)
def test_psp_fmt_unpacking(packed, k_fmt, v_fmt):
    assert _psp_fmt_k(packed) == k_fmt
    assert _psp_fmt_v(packed) == v_fmt


@pytest.mark.parametrize(
    ("fmt", "byte", "expected"),
    [
        (1, 0x00, 0.0),  # e4m3 zero
        (1, 0x38, 1.0),  # e4m3 1.0
        (1, 0x30, 0.5),  # e4m3 0.5
        (1, 0xB8, -1.0),  # e4m3 -1.0
        (2, 0x00, 0.0),  # e5m2 zero
        (2, 0x3C, 1.0),  # e5m2 1.0
        (2, 0x38, 0.5),  # e5m2 0.5
        (2, 0xBC, -1.0),  # e5m2 -1.0
    ],
)
def test_dequant_fp8_known_values(fmt, byte, expected):
    q = torch.tensor([byte], dtype=torch.uint8)
    out = _dequant_fp8(q, fmt)
    assert out[0].item() == pytest.approx(expected, abs=1e-6)


def test_dequant_fp8_special_values():
    q = torch.tensor([0x7C, 0x7F], dtype=torch.uint8)  # e5m2 inf, e4m3 nan
    e5m2 = _dequant_fp8(q[:1], 2)
    e4m3 = _dequant_fp8(q[1:], 1)
    assert torch.isinf(e5m2[0])
    assert torch.isnan(e4m3[0])


def test_fp4_byte_table():
    table = _fp4_byte_table(torch.device("cpu"))
    assert table.shape == (256, 2)
    assert torch.equal(table[0x00], torch.tensor([0.0, 0.0]))
    assert torch.equal(table[0x01], torch.tensor([0.5, 0.0]))
    assert torch.equal(table[0x10], torch.tensor([0.0, 0.5]))
    assert torch.equal(table[0x31], torch.tensor([0.5, 1.5]))
    # 0x0F is the -inf code in the e2m1 ladder.
    assert torch.isinf(table[0x0F, 0]) and torch.isinf(table[0xF0, 1])


@pytest.mark.parametrize(
    ("fmt", "nbytes"),
    [(0, 16), (1, 8), (2, 8), (3, 4), (4, 8)],
)
def test_dequant_one_block_layout(fmt, nbytes):
    """Each format reads exactly its byte footprint and applies its scale."""
    block_size, kv_heads, head_size, scalar = 2, 2, 4, 2
    cache = torch.zeros(64, dtype=torch.uint8)
    if fmt == 0:  # lossless fp16
        vals = torch.arange(kv_heads * block_size * head_size, dtype=torch.float16)
        cache[: vals.numel() * 2] = vals.view(torch.uint8).flatten()
    elif fmt == 4:  # int8: 127 decodes to 127
        cache[:nbytes] = 127
    elif fmt == 3:  # fp4: nibble 0x2 == 1.0
        cache[:nbytes] = 0x22
    else:  # fp8: 1.0 is 0x38 in e4m3, 0x3C in e5m2
        cache[:nbytes] = 0x38 if fmt == 1 else 0x3C
    # [rows, kv_heads] per-head scales (the helper expects rows without the
    # group axis).
    scale_table = torch.full((2, kv_heads), 2.0)
    out = _dequant_one_block(
        cache,
        0,
        fmt,
        kv_heads,
        block_size,
        head_size,
        scalar,
        torch.float16,
        scale_table,
        0,
    )
    assert out.shape == (kv_heads, block_size, head_size)
    if fmt == 0:
        # lossless returns early: values are read raw, no scale applied.
        assert out[0, 0, 0].item() == 0.0 and out[0, 0, 3].item() == 3.0
    elif fmt == 4:
        assert out[0, 0, 0].item() == pytest.approx(254.0)  # 127 * 2.0
    else:
        assert out[0, 0, 0].item() == pytest.approx(2.0)  # 1.0 * 2.0


def test_dequant_one_block_fp4():
    block_size, kv_heads, head_size = 2, 1, 4
    cache = torch.zeros(16, dtype=torch.uint8)
    # byte 0x31 -> [0.5 (low nibble), 1.5 (high nibble)]
    cache[0] = 0x31
    out = _dequant_one_block(
        cache, 0, 3, kv_heads, block_size, head_size, 2, torch.float16, None, 0
    )
    assert out[0, 0, 0].item() == pytest.approx(0.5)
    assert out[0, 0, 1].item() == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Decode-scale write-back sentinel semantics
# ---------------------------------------------------------------------------


def _make_int_scales(key_values, block_size=2, fmt=4, prefill=None,
                     scale_table=None):
    """Build scale_table and run _write_int_decode_scales over [T, H, D].

    Pass ``scale_table`` to write on top of an existing table (established
    scales must survive), otherwise a zeroed table is created.
    """
    t = len(key_values)
    num_kv_heads = 1
    head_size = 32  # 2 groups of 16
    key = torch.zeros(t, num_kv_heads, head_size)
    for i, magnitude in enumerate(key_values):
        key[i] = magnitude
    value = torch.full((t, num_kv_heads, head_size), 3.5)
    slot_mapping = torch.tensor([i * block_size for i in range(t)], dtype=torch.long)
    num_blocks = t
    if scale_table is None:
        scale_table = torch.zeros(2 * num_blocks, num_kv_heads, 2)
    if prefill is not None:
        scale_table[0] = prefill
    _write_int_decode_scales(
        key, value, slot_mapping, scale_table, num_kv_heads, head_size, block_size, fmt
    )
    return scale_table


def test_write_int_decode_scales_first_write_sets_scale():
    scale_table = _make_int_scales([127.0, 254.0])
    # K rows: block 0 scale 127/127, block 1 scale 254/127.
    assert scale_table[0].unique().item() == pytest.approx(1.0)
    assert scale_table[1].unique().item() == pytest.approx(2.0)
    # V rows live after the K rows (offset = num_blocks).
    assert scale_table[2].unique().item() == pytest.approx(3.5 / 127.0)
    assert scale_table[3].unique().item() == pytest.approx(3.5 / 127.0)


def test_write_int_decode_scales_later_writes_keep_scale():
    # Established scales (not 0.0/1.0 sentinels) must not move on later writes.
    first = _make_int_scales([254.0, 254.0]).clone()
    second = _make_int_scales([1.0, 2.0], scale_table=first)
    assert torch.equal(second, first)


def test_write_int_decode_scales_respects_existing_scale():
    prefill = torch.tensor([[0.5, 0.5]])
    scale_table = _make_int_scales([127.0], prefill=prefill)
    assert scale_table[0].unique().item() == pytest.approx(0.5)


def test_write_int_decode_scales_int4_uses_fp_max_7():
    scale_table = _make_int_scales([7.0], fmt=3)
    assert scale_table[0].unique().item() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Byte-cache views
# ---------------------------------------------------------------------------


def test_flat_byte_caches_1d_is_identity():
    t = torch.arange(16, dtype=torch.uint8)
    k, v = psp_kv_flat_byte_caches(t)
    assert k is t and v is t


def test_flat_byte_caches_2d_splits_stacked_k_v():
    t = torch.zeros(2, 16, dtype=torch.uint8)
    t[0] = 1
    t[1] = 2
    k, v = psp_kv_flat_byte_caches(t)
    assert torch.equal(k, t[0]) and torch.equal(v, t[1])


def test_flat_byte_caches_4d_page_view_flattens():
    t = torch.zeros(4, 1, 128, 32, dtype=torch.uint8)
    k, v = psp_kv_flat_byte_caches(t)
    assert k is v
    assert k.numel() == 4 * t.stride(0)
    assert k.storage_offset() == t.storage_offset()
    # The flat view aliases the storage: writes are visible through the page.
    k[0] = 7
    assert t.flatten()[0].item() == 7


# ---------------------------------------------------------------------------
# Cache budget and spec conversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("precision", "expected"),
    [
        ("lossless", 2.0),
        ("e4m3", 1.0),
        ("e5m2", 1.0),
        ("fp4", 0.5),
        ("int4", 0.5),
        ("int8", 1.0),
        ("", 1.0),  # unset -> e4m3 default
    ],
)
def test_psp_kv_avg_bytes(precision, expected, monkeypatch):
    monkeypatch.delenv("PSPKV_AVG_BYTES", raising=False)
    if precision:
        monkeypatch.setenv("PSPKV_PRECISION", precision)
    else:
        monkeypatch.delenv("PSPKV_PRECISION", raising=False)
    assert _psp_kv_avg_bytes(torch.float16) == expected


def test_psp_kv_avg_bytes_explicit_override_wins(monkeypatch):
    monkeypatch.setenv("PSPKV_AVG_BYTES", "0.25")
    monkeypatch.setenv("PSPKV_PRECISION", "int8")
    assert _psp_kv_avg_bytes(torch.float16) == 0.25


def test_spec_from_full_attention_spec(monkeypatch):
    monkeypatch.delenv("PSPKV_AVG_BYTES", raising=False)
    monkeypatch.delenv("PSPKV_PRECISION", raising=False)
    spec = _full_spec()
    converted = psp_kv_spec_from_attention_spec(spec)
    assert isinstance(converted, PSPKVAttentionSpec)
    assert converted.dtype == torch.uint8
    assert converted.num_head_slots == 1
    assert converted.block_size == 128
    # page = block_size * kv_heads * (head_size + head_size_v) * avg_bytes
    assert converted.page_size_bytes == 128 * 8 * 128 * 1.0
    assert converted.page_size_bytes % converted.block_size == 0


def test_spec_from_sliding_window_spec(monkeypatch):
    monkeypatch.delenv("PSPKV_AVG_BYTES", raising=False)
    monkeypatch.delenv("PSPKV_PRECISION", raising=False)
    spec = SlidingWindowSpec(
        block_size=128,
        num_kv_heads=8,
        head_size=64,
        dtype=torch.float16,
        sliding_window=512,
    )
    converted = psp_kv_spec_from_attention_spec(spec)
    assert isinstance(converted, PSPKVSlidingWindowSpec)
    assert converted.sliding_window == 512
    assert converted.dtype == torch.uint8


def test_spec_conversion_is_idempotent(monkeypatch):
    monkeypatch.delenv("PSPKV_AVG_BYTES", raising=False)
    monkeypatch.delenv("PSPKV_PRECISION", raising=False)
    converted = psp_kv_spec_from_attention_spec(_full_spec())
    assert psp_kv_spec_from_attention_spec(converted) is converted


def test_spec_from_unrelated_spec_is_none():
    mamba = MambaSpec(
        block_size=128, shapes=((128, 2),), dtypes=(torch.float32,), num_heads=8
    )
    assert psp_kv_spec_from_attention_spec(mamba) is None


# ---------------------------------------------------------------------------
# Backend classmethods
# ---------------------------------------------------------------------------


def test_backend_identity_and_support_matrix():
    assert PSPKVAttentionBackend.get_name() == "PSP_KV"
    assert PSPKVAttentionBackend.get_supported_head_sizes() == [
        32, 64, 80, 96, 128, 160, 192, 256
    ]
    assert PSPKVAttentionBackend.get_supported_kernel_block_sizes() == [
        PSP_KV_BLOCK_SIZE
    ]
    assert PSPKVAttentionBackend.supported_dtypes == [torch.float16, torch.bfloat16]
    assert PSPKVAttentionBackend.supported_kv_cache_dtypes == ["auto", "fp8"]
    # The PSP-KV cache is a flat byte buffer: no block dim to re-layout.
    assert (
        PSPKVAttentionBackend.get_kv_cache_block_dim(128, 8, 64, "auto") == 0
    )


def test_backend_kv_cache_shape(monkeypatch):
    monkeypatch.delenv("PSPKV_AVG_BYTES", raising=False)
    monkeypatch.delenv("PSPKV_PRECISION", raising=False)
    shape = PSPKVAttentionBackend.get_kv_cache_shape(
        num_blocks=10, block_size=128, num_kv_heads=8, head_size=64
    )
    per_kv = 10 * 128 * 8 * 64 * 1.0
    assert shape == (2 * per_kv,)


def test_backend_kv_cache_shape_honors_fp4_budget(monkeypatch):
    monkeypatch.setenv("PSPKV_PRECISION", "fp4")
    monkeypatch.delenv("PSPKV_AVG_BYTES", raising=False)
    shape = PSPKVAttentionBackend.get_kv_cache_shape(
        num_blocks=10, block_size=128, num_kv_heads=8, head_size=64
    )
    per_kv = 10 * 128 * 8 * 64 * 0.5
    assert shape == (2 * per_kv,)


# ---------------------------------------------------------------------------
# Attention impl constructor
# ---------------------------------------------------------------------------


def test_impl_constructor_defaults():
    impl = PSPKVAttentionImpl(
        num_heads=16,
        head_size=64,
        scale=0.125,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    assert impl.scale == 0.125
    assert impl.num_queries_per_kv == 2
    assert impl.sliding_window == (-1, -1)
    assert impl.logits_soft_cap == 0
    assert impl.alibi_slopes is None


def test_impl_constructor_sliding_window():
    impl = PSPKVAttentionImpl(
        num_heads=16,
        head_size=64,
        scale=0.125,
        num_kv_heads=8,
        alibi_slopes=None,
        sliding_window=4096,
        kv_cache_dtype="auto",
    )
    assert impl.sliding_window == (4095, 0)


def test_impl_rejects_alibi():
    with pytest.raises(NotImplementedError, match="ALiBi"):
        PSPKVAttentionImpl(
            num_heads=16,
            head_size=64,
            scale=0.125,
            num_kv_heads=8,
            alibi_slopes=[0.5] * 16,
            sliding_window=None,
            kv_cache_dtype="auto",
        )


def test_impl_rejects_logits_soft_cap():
    with pytest.raises(NotImplementedError, match="soft"):
        PSPKVAttentionImpl(
            num_heads=16,
            head_size=64,
            scale=0.125,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            logits_soft_cap=30.0,
        )


def test_impl_rejects_encoder_attention():
    with pytest.raises(NotImplementedError):
        PSPKVAttentionImpl(
            num_heads=16,
            head_size=64,
            scale=0.125,
            num_kv_heads=8,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            attn_type=AttentionType.ENCODER,
        )


# ---------------------------------------------------------------------------
# Metadata builder: fail-closed speculative rejection
# ---------------------------------------------------------------------------


def _speculative_vllm_config(tmp_path) -> VllmConfig:
    import json

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 1024,
                "intermediate_size": 2816,
                "num_attention_heads": 16,
                "num_hidden_layers": 24,
                "num_key_value_heads": 8,
                "vocab_size": 128000,
                "max_position_embeddings": 4096,
                "rope_theta": 10000.0,
                "rms_norm_eps": 1e-5,
                "head_dim": 64,
                "torch_dtype": "float16",
            }
        )
    )
    model_config = ModelConfig(
        model=str(tmp_path),
        tokenizer=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float16",
        max_model_len=512,
        seed=0,
    )
    return VllmConfig(
        model_config=model_config,
        speculative_config=SpeculativeConfig(
            model="ngram", num_speculative_tokens=5
        ),
    )


def test_metadata_builder_rejects_speculation(tmp_path):
    vllm_config = _speculative_vllm_config(tmp_path)
    with pytest.raises(ValueError, match="speculative"):
        PSPKVAttentionMetadataBuilder(
            _full_spec(),
            ["model.layers.0.self_attn.attn"],
            vllm_config,
            torch.device("cpu"),
        )


def test_metadata_builder_accepts_plain_config(tmp_path):
    vllm_config = VllmConfig(
        model_config=_speculative_vllm_config(tmp_path).model_config
    )
    builder = PSPKVAttentionMetadataBuilder(
        _full_spec(),
        ["model.layers.0.self_attn.attn"],
        vllm_config,
        torch.device("cpu"),
    )
    assert builder is not None


# ---------------------------------------------------------------------------
# Decode path: packed-fp4 per-layer byte offsets
# ---------------------------------------------------------------------------


def _decode_path_args_and_metadata(num_layers=3, num_blocks=4, num_kv_heads=2,
                                   head_size=128, num_groups=8):
    """Build the (layer, tensors, metadata) a packed-fp4 decode step uses.

    The packed layout sizes each block's K section per LAYER (its own
    k_fmt_table), so the runner's ``block_offsets`` table is
    ``[layers, 2, blocks]``: row 0 holds K offsets and row 1 the V offsets that
    follow each layer's K section.
    """
    from types import SimpleNamespace

    block_offsets = torch.zeros((num_layers, 2, num_blocks), dtype=torch.int32)
    k_off = torch.arange(num_blocks, dtype=torch.int32) * 4096
    for li in range(num_layers):
        block_offsets[li, 0] = k_off
        # Distinct per-layer V bases: K_size(layer, block) shrinks with the
        # layer's fp4 group count, so no two layers share a V offset.
        block_offsets[li, 1] = k_off + 512 * (li + 1)

    meta = SimpleNamespace(
        format_generation=1,
        block_tables=torch.zeros((1, 2), dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        slot_mapping=torch.tensor([1], dtype=torch.int64),
        precision_table=torch.ones((num_layers, num_blocks), dtype=torch.uint8),
        scale_table=torch.ones(
            (num_layers, 2 * num_blocks, num_kv_heads, num_groups),
            dtype=torch.float32,
        ),
        k_fmt_table=torch.zeros(
            (num_layers, num_blocks, num_kv_heads, num_groups), dtype=torch.uint8
        ),
        k_row_offsets=torch.zeros(
            (num_layers, num_blocks, num_kv_heads + 1), dtype=torch.int32
        ),
        block_offsets=block_offsets,
        precision_k_mixed=True,
    )
    layer = SimpleNamespace(
        num_kv_heads_per_partition=num_kv_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        layer_name="model.layers.2.self_attn.attn",
    )
    query = torch.zeros((1, 2 * num_kv_heads, head_size), dtype=torch.float16)
    key = torch.zeros((1, num_kv_heads, head_size), dtype=torch.float16)
    value = torch.zeros_like(key)
    output = torch.empty_like(query)
    kv_cache = torch.zeros((1,), dtype=torch.uint8)
    return block_offsets, meta, layer, query, key, value, output, kv_cache


def test_decode_passes_per_layer_block_offsets(monkeypatch):
    """The decode ops must receive THIS layer's ``[2, blocks]`` offset row.

    Regression: with the packed-fp4 layout the runner hands the backend a
    ``[layers, 2, blocks]`` table. The decode write-back and the mixed decode
    kernel both address V as ``block * page + K_size(layer, block)``, so passing
    the un-sliced table made every layer resolve V at layer 0's offsets (only
    layer 0 was correct), corrupting layers 1..N-1 and flipping the engine's
    greedy tokens away from the unpacked engine's.
    """
    from types import SimpleNamespace

    seen = {}

    def _record(name):
        def _op(*args, **kwargs):
            seen[name] = args
            return args[-1]

        return _op

    fake_ops = SimpleNamespace(
        quantize_single_token_groups=_record("write"),
        psp_attention_enhanced_mixed=_record("attn"),
    )
    monkeypatch.setattr(backend_module, "_get_psp_kv_ops", lambda: fake_ops)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for var in ("PSPKV_ATTN_DUMP", "PSPKV_MIXED_CROSSCHECK",
                "PSPKV_FORCE_EMPTY_RO", "PSPKV_MIXED_SCALAR"):
        monkeypatch.delenv(var, raising=False)

    (block_offsets, meta, layer, query, key, value, output,
     kv_cache) = _decode_path_args_and_metadata()
    attn_metadata = SimpleNamespace(common_metadata=meta)
    impl = PSPKVAttentionImpl(
        num_heads=4,
        head_size=128,
        scale=0.088388,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="fp8",
    )

    impl.forward(layer, query, key, value, kv_cache, attn_metadata, output)

    assert set(seen) == {"write", "attn"}
    # quantize_single_token_groups(..., block_offsets, ...) and
    # psp_attention_enhanced_mixed(..., block_offsets, ...) both take the
    # offsets as their 9th positional argument.
    for name in ("write", "attn"):
        offsets = seen[name][8]
        assert offsets.dim() == 2, (
            f"{name} got the un-sliced [layers, 2, blocks] table"
        )
        assert torch.equal(offsets, block_offsets[2])

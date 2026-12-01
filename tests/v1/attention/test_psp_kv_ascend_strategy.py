# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The develop matrix must allocate real cache bytes for its four precisions."""

import pytest
import torch

from vllm.v1.attention.backends.psp_kv_ascend_strategy import (
    derive_develop_codes,
    read_strategy,
)
from vllm.v1.kv_cache_interface import PSPKVAscendAttentionSpec as PSPKVAttentionSpec
from vllm.v1.kv_cache_interface import PSPKVUniformFP4AttentionSpec


@pytest.fixture(autouse=True)
def clean_strategy(monkeypatch):
    for name in (
        "PSPKV_AVG_BYTES",
        "PSPKV_AVG_K_BYTES",
        "PSPKV_AVG_V_BYTES",
        "PSPKV_ADAPTIVE_PRECISION",
        "PSPKV_FP4_CODEC",
        "PSPKV_KEY_CENTER",
        "PSPKV_SCALE_MODE",
        "PSPKV_FP4_RESIDUAL_TOKENS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PSPKV_NVIDIA_STRATEGIES", "1")
    read_strategy.cache_clear()
    yield
    read_strategy.cache_clear()


@pytest.mark.parametrize("window", (128, 256, 512))
def test_residual_window_requires_explicit_compatible_profile(monkeypatch, window):
    monkeypatch.setenv("PSPKV_FORMAT", "enhanced")
    monkeypatch.setenv("PSPKV_PRECISION", "fp4")
    monkeypatch.setenv("PSPKV_FP4_RESIDUAL_TOKENS", str(window))
    with pytest.raises(ValueError, match="residual window requires"):
        read_strategy()
    monkeypatch.setenv("PSPKV_FP4_CODEC", "finite")
    monkeypatch.setenv("PSPKV_SCALE_MODE", "channel")
    monkeypatch.setenv("PSPKV_STRATEGY_DECODE_PATH", "cube")
    monkeypatch.setenv("PSPKV_KEY_CENTER", "1")
    read_strategy.cache_clear()
    assert read_strategy().residual_tokens == window


@pytest.mark.parametrize("generation", ("basic", "enhanced", "btkv"))
@pytest.mark.parametrize(
    "precision,element_bytes",
    (
        ("lossless", 2),
        ("e4m3", 1),
        ("e5m2", 1),
        ("fp4", 0.5),
    ),
)
def test_real_cache_budget(monkeypatch, generation, precision, element_bytes):
    monkeypatch.setenv("PSPKV_FORMAT", generation)
    monkeypatch.setenv("PSPKV_PRECISION", precision)
    strategy = read_strategy()
    assert strategy.element_bytes == element_bytes
    spec = PSPKVAttentionSpec(
        block_size=128, num_kv_heads=4, head_size=128, dtype=torch.uint8
    )
    assert spec.k_page_size_bytes == 128 * 4 * 128 * element_bytes
    assert spec.v_page_size_bytes == spec.k_page_size_bytes
    assert spec.page_size_bytes == 2 * spec.k_page_size_bytes


@pytest.mark.parametrize(
    "spec_type", (PSPKVAttentionSpec, PSPKVUniformFP4AttentionSpec)
)
def test_packed_page_budget_respects_new_allocator_padding(monkeypatch, spec_type):
    monkeypatch.setenv("PSPKV_FORMAT", "enhanced")
    monkeypatch.setenv("PSPKV_PRECISION", "fp4")
    size = 128 * 4 * 128
    spec = spec_type(
        block_size=128,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.uint8,
        page_size_padded=size + 128,
    )
    assert spec.real_page_size_bytes == size
    assert spec.unpadded_page_size_bytes == size
    assert spec.page_size_bytes == size + 128
    merged = spec_type.merge([spec, spec])
    assert type(merged) is spec_type
    assert merged.page_size_bytes == size + 128
    invalid = spec_type(
        block_size=128,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.uint8,
        page_size_padded=size - 1,
    )
    with pytest.raises(AssertionError):
        _ = invalid.page_size_bytes


def test_rejects_underallocated_lossless(monkeypatch):
    monkeypatch.setenv("PSPKV_FORMAT", "enhanced")
    monkeypatch.setenv("PSPKV_PRECISION", "lossless")
    monkeypatch.setenv("PSPKV_AVG_BYTES", "1")
    with pytest.raises(ValueError, match="exact storage budget"):
        read_strategy()


def test_adaptive_matches_develop_amplitude_policy(monkeypatch):
    monkeypatch.setenv("PSPKV_PRECISION", "e4m3")
    monkeypatch.setenv("PSPKV_ADAPTIVE_PRECISION", "1")
    assert read_strategy().adaptive
    assert read_strategy().element_bytes == 1
    maxima = torch.tensor([[0.0, 0.0], [0.1, 0.2], [1.0, 0.0], [200.0, 100.0]])
    assert derive_develop_codes(maxima).tolist() == [1, 3, 1, 1]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the fp32 PSP-KV reference attention (PSPKV_VERIFY oracle).

The reference dequantizes the byte cache the kernels read and computes plain
softmax attention. These tests drive arithmetic invariants over small caches:
uniform V, GQA head mapping, per-group scales, the lossless and int8 formats,
and the sliding-window mask. They run on CPU, so the PSP-KV extension is not
required.
"""

import pytest
import torch

from tests.v1.attention.psp_kv_reference import reference_paged_attention


def _build_cache(
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    num_blocks: int,
    k_fmt: int,
    v_fmt: int,
    k_values: torch.Tensor,
    v_values: torch.Tensor,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack per-token K/V into a token-major byte cache for one block region.

    Returns (cache, block_offsets, precision_table). K and V share one flat
    buffer; offsets hold [K offsets | V offsets].
    """
    bytes_per = {0: 2, 1: 1, 2: 1, 3: 0.5, 4: 1}
    k_be, v_be = bytes_per[k_fmt], bytes_per[v_fmt]
    k_bytes = int(block_size * num_kv_heads * head_dim * k_be)
    v_bytes = int(block_size * num_kv_heads * head_dim * v_be)
    page = k_bytes + v_bytes
    cache = torch.zeros(num_blocks * page, dtype=torch.uint8)

    def pack_region(values: torch.Tensor, fmt: int, region_off: int, be: float):
        # values: [block_size, kv, dim]
        if fmt == 0:
            raw = values.to(dtype).view(torch.uint8).reshape(-1)
            cache[region_off : region_off + raw.numel()] = raw
        elif fmt == 4:
            cache[region_off : region_off + values.numel()] = (
                values.round().to(torch.int8).view(torch.uint8).reshape(-1)
            )
        elif fmt == 3:
            flat = values.to(torch.int64).reshape(-1)
            packed = (flat[0::2] & 0xF) | ((flat[1::2] & 0xF) << 4)
            cache[region_off : region_off + packed.numel()] = packed.to(torch.uint8)
        else:  # fp8: caller passes pre-encoded bytes via values
            cache[region_off : region_off + values.numel()] = values.to(
                torch.uint8
            ).reshape(-1)

    for b in range(num_blocks):
        pack_region(k_values[b], k_fmt, b * page, k_be)
        pack_region(v_values[b], v_fmt, b * page + k_bytes, v_be)

    offsets = torch.cat(
        [
            torch.arange(num_blocks, dtype=torch.int32) * page,
            torch.arange(num_blocks, dtype=torch.int32) * page + k_bytes,
        ]
    )
    # int8 is the uniform sentinel 4, never a packed k|v<<2 value.
    prec_value = 4 if (k_fmt == 4 and v_fmt == 4) else k_fmt | (v_fmt << 2)
    prec = torch.full((num_blocks,), prec_value, dtype=torch.uint8)
    return cache, offsets, prec


def _fp8_bytes(values: torch.Tensor) -> torch.Tensor:
    """Encode float values as e4m3 bytes (0x38 == 1.0)."""
    # e4m3: 1.0 -> 0x38; use the torch float8 cast for general values.
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def test_uniform_v_gives_uniform_output():
    num_kv_heads, head_dim, block_size = 2, 16, 4
    v_vals = torch.ones(1, block_size, num_kv_heads, head_dim)
    k_bytes = _fp8_bytes(torch.zeros(1, block_size, num_kv_heads, head_dim))
    cache, offsets, prec = _build_cache(
        num_kv_heads, head_dim, block_size, 1, 1, 1, k_bytes, _fp8_bytes(v_vals)
    )
    query = torch.zeros(1, 4, head_dim, dtype=torch.float16)
    scales = torch.ones(2, num_kv_heads, 1)  # unit scales
    out = reference_paged_attention(
        query, cache, cache, torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([block_size], dtype=torch.int32), 1, prec, scales, offsets,
        num_kv_heads, block_size, 1.0 / head_dim**0.5, -1,
    )
    torch.testing.assert_close(out, torch.ones_like(out), atol=1e-6, rtol=0)


def test_gqa_head_mapping():
    num_kv_heads, head_dim, block_size = 2, 16, 4
    v_vals = torch.zeros(1, block_size, num_kv_heads, head_dim)
    v_vals[:, :, 0, :] = 2.0
    v_vals[:, :, 1, :] = 3.0
    k_bytes = _fp8_bytes(torch.zeros_like(v_vals))
    cache, offsets, prec = _build_cache(
        num_kv_heads, head_dim, block_size, 1, 1, 1, k_bytes, _fp8_bytes(v_vals)
    )
    query = torch.zeros(1, 4, head_dim, dtype=torch.float16)  # GQA = 2
    scales = torch.ones(2, num_kv_heads, 1)
    out = reference_paged_attention(
        query, cache, cache, torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([block_size], dtype=torch.int32), 1, prec, scales, offsets,
        num_kv_heads, block_size, 1.0 / head_dim**0.5, -1,
    )
    assert out[0, 0, 0].item() == pytest.approx(2.0)
    assert out[0, 2, 0].item() == pytest.approx(3.0)


def test_per_group_scales_are_applied():
    num_kv_heads, head_dim, block_size = 1, 32, 4
    v_vals = torch.ones(1, block_size, num_kv_heads, head_dim)
    k_bytes = _fp8_bytes(torch.zeros_like(v_vals))
    cache, offsets, prec = _build_cache(
        num_kv_heads, head_dim, block_size, 1, 1, 1, k_bytes, _fp8_bytes(v_vals)
    )
    query = torch.zeros(1, 1, head_dim, dtype=torch.float16)
    scales = torch.ones(2, num_kv_heads, 2)  # 2 groups of 16
    scales[1, 0, 1] = 2.0  # second group of V
    out = reference_paged_attention(
        query, cache, cache, torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([block_size], dtype=torch.int32), 1, prec, scales, offsets,
        num_kv_heads, block_size, 1.0 / head_dim**0.5, -1,
    )
    assert out[0, 0, :16].unique().item() == pytest.approx(1.0)
    assert out[0, 0, 16:].unique().item() == pytest.approx(2.0)


def test_lossless_format_without_scales():
    num_kv_heads, head_dim, block_size = 1, 16, 4
    v_vals = torch.ones(1, block_size, num_kv_heads, head_dim)
    k_vals = torch.zeros_like(v_vals)
    cache, offsets, prec = _build_cache(
        num_kv_heads, head_dim, block_size, 1, 0, 0, k_vals, v_vals
    )
    query = torch.zeros(1, 2, head_dim, dtype=torch.float16)
    out = reference_paged_attention(
        query, cache, cache, torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([block_size], dtype=torch.int32), 1, prec, None, offsets,
        num_kv_heads, block_size, 1.0 / head_dim**0.5, -1,
    )
    torch.testing.assert_close(out, torch.ones_like(out), atol=1e-6, rtol=0)


def test_int8_format_with_block_scale():
    num_kv_heads, head_dim, block_size = 1, 16, 4
    v_vals = torch.full((1, block_size, num_kv_heads, head_dim), 127.0)
    k_vals = torch.zeros_like(v_vals)
    cache, offsets, prec = _build_cache(
        num_kv_heads, head_dim, block_size, 1, 4, 4, k_vals, v_vals
    )
    query = torch.zeros(1, 2, head_dim, dtype=torch.float16)
    scales = torch.full((2, num_kv_heads, 1), 1.0 / 127.0)
    out = reference_paged_attention(
        query, cache, cache, torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([block_size], dtype=torch.int32), 1, prec, scales, offsets,
        num_kv_heads, block_size, 1.0 / head_dim**0.5, -1,
    )
    torch.testing.assert_close(out, torch.ones_like(out), atol=1e-6, rtol=0)


def test_sliding_window_masks_old_tokens():
    num_kv_heads, head_dim, block_size = 1, 16, 4
    # V row t holds value (t + 1): the mean of the last 2 rows is 3.5.
    v_vals = torch.arange(1, block_size + 1, dtype=torch.float32).reshape(
        1, block_size, 1, 1
    ).expand(1, block_size, num_kv_heads, head_dim).clone()
    k_bytes = _fp8_bytes(torch.zeros_like(v_vals))
    cache, offsets, prec = _build_cache(
        num_kv_heads, head_dim, block_size, 1, 1, 1, k_bytes, _fp8_bytes(v_vals)
    )
    query = torch.zeros(1, 1, head_dim, dtype=torch.float16)
    scales = torch.ones(2, num_kv_heads, 1)
    out = reference_paged_attention(
        query, cache, cache, torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([block_size], dtype=torch.int32), 1, prec, scales, offsets,
        num_kv_heads, block_size, 1.0 / head_dim**0.5, sliding_window=2,
    )
    assert out[0, 0, 0].item() == pytest.approx(3.5, abs=1e-3)

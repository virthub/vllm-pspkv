# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fp32 reference paged attention over the PSP-KV byte cache.

This is the correctness oracle behind the opt-in ``PSPKV_VERIFY=1``
cross-check in ``vllm/v1/attention/backends/psp_kv_attn.py``: it dequantizes
the same byte cache the PSP-KV kernels read (honoring ``precision_table``,
``block_offsets`` and the per-group ``scale_table``) and computes plain fp32
softmax attention, so any difference to the fused kernels is real numerics,
not layout interpretation.

It is pure torch (CPU/GPU agnostic) and reuses the backend's bit-exact fp8 and
fp4 dequant helpers so the reference can never disagree with the kernels about
format semantics.
"""

from __future__ import annotations

import torch

from vllm.v1.attention.backends.psp_kv_attn import _dequant_fp8, _fp4_byte_table


def _fmt_bytes(fmt: int, scalar_size: int) -> float:
    return {0: float(scalar_size), 1: 1.0, 2: 1.0, 3: 0.5, 4: 1.0}[fmt]


def _unpack(p: int) -> tuple[int, int]:
    """Packed precision_table code -> (k_fmt, v_fmt)."""
    if p == 4:  # int8 sentinel: uniform K=V=int8
        return 4, 4
    if p >= 4:
        return p & 3, p >> 2
    return p, p  # legacy uniform codes below 4


def _dequant_block(
    cache: torch.Tensor,
    off: int,
    fmt: int,
    num_kv_heads: int,
    block_size: int,
    head_dim: int,
    scalar_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize one block's K or V region into [kv, block, dim] fp32.

    The page is token-major: bytes are ordered [token][head][dim].
    """
    nbytes = int(block_size * num_kv_heads * head_dim * _fmt_bytes(fmt, scalar_size))
    buf = cache[off : off + nbytes]
    shape = (block_size, num_kv_heads, head_dim)
    if fmt == 0:
        out = buf.view(dtype).reshape(shape)
    elif fmt == 3:
        table = _fp4_byte_table(cache.device)
        out = table[buf.to(torch.int64)].reshape(shape)
    elif fmt == 4:
        out = buf.to(torch.int8).reshape(shape)
    else:
        out = _dequant_fp8(buf, fmt).reshape(shape)
    return out.permute(1, 0, 2).float()  # [kv, block, dim]


def _apply_scale(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Apply per-head ([kv]) or per-(head, group) ([kv, groups]) scales."""
    if s.dim() == 1:
        return t * s[:, None, None]
    groups = s.size(1)
    group_size = t.size(-1) // groups
    return (
        t.reshape(t.size(0), t.size(1), groups, group_size)
        * s[:, None, :, None]
    ).reshape(t.shape)


def reference_paged_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    format_gen: int,
    precision_table: torch.Tensor,
    scale_table: torch.Tensor | None,
    block_offsets: torch.Tensor,
    num_kv_heads: int,
    block_size: int,
    softmax_scale: float,
    sliding_window: int = -1,
) -> torch.Tensor:
    """fp32 decode attention over the PSP-KV byte cache.

    Args:
        query: ``[num_tokens, num_heads, head_dim]`` (one token per request).
        k_cache/v_cache: flat uint8 byte buffers (K and V share the buffer).
        block_tables: ``[num_tokens, max_blocks]`` int32 physical block ids.
        context_lens: ``[num_tokens]`` int32, including the current token.
        format_gen: the format generation (unused; all generations share the
            byte-level dequant model).
        precision_table: ``[num_blocks]`` uint8 packed ``k_fmt | v_fmt << 2``.
        scale_table: ``[2 * num_blocks, num_kv_heads]`` or
            ``[2 * num_blocks, num_kv_heads, groups]`` float32, or None.
        block_offsets: ``[2 * num_blocks]`` int32 absolute byte offsets (K|V).
        num_kv_heads, block_size, softmax_scale: model/kernel constants.
        sliding_window: attend to the last ``sliding_window`` tokens only;
            values <= 0 disable the mask.

    Returns:
        ``[num_tokens, num_heads, head_dim]`` fp32 attention output.
    """
    del format_gen  # byte model is identical across generations
    device = query.device
    num_tokens, num_heads, head_dim = query.shape
    num_blocks = int(precision_table.numel())
    scalar_size = query.element_size()
    outputs = []
    for i in range(num_tokens):
        ctx = int(context_lens[i].item())
        if ctx <= 0:
            outputs.append(torch.zeros(num_heads, head_dim, device=device))
            continue
        n_blk = (ctx + block_size - 1) // block_size
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for j in range(n_blk):
            b = int(block_tables[i, j].item())
            k_fmt, v_fmt = _unpack(int(precision_table[b].item()))
            k = _dequant_block(
                k_cache, int(block_offsets[b].item()), k_fmt,
                num_kv_heads, block_size, head_dim, scalar_size, query.dtype,
            )
            v = _dequant_block(
                v_cache, int(block_offsets[num_blocks + b].item()), v_fmt,
                num_kv_heads, block_size, head_dim, scalar_size, query.dtype,
            )
            if scale_table is not None:
                k = _apply_scale(k, scale_table[b].float())
                v = _apply_scale(v, scale_table[num_blocks + b].float())
            k_parts.append(k)
            v_parts.append(v)
        k_full = torch.cat(k_parts, dim=1)[:, :ctx, :]  # [kv, ctx, dim]
        v_full = torch.cat(v_parts, dim=1)[:, :ctx, :]  # [kv, ctx, dim]

        q = query[i].float()  # [heads, dim]
        scores = torch.einsum("hd,vtd->hvt", q, k_full) * softmax_scale
        if sliding_window > 0 and ctx > sliding_window:
            keep = torch.arange(ctx, device=device) >= (ctx - sliding_window)
            scores = scores.masked_fill(~keep[None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # [heads, kv, ctx]
        # GQA: query head h attends to KV head h // (num_heads / num_kv_heads).
        gqa = num_heads // num_kv_heads
        kv_idx = torch.arange(num_heads, device=device) // gqa
        w = weights[torch.arange(num_heads, device=device), kv_idx]  # [heads, ctx]
        v_g = v_full[kv_idx]  # [heads, ctx, dim]
        out = torch.einsum("ht,htd->hd", w, v_g)  # [heads, dim]
        outputs.append(out)
    return torch.stack(outputs, dim=0)

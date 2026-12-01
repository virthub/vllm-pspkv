# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Explicit, allocation-free dispatch for the fused paged decode research op.

The extension is loaded once by the caller. No environment switches, global
patches or CPU reads of device metadata are introduced by this module.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

HEAD_DIM = 128
MAX_GQA_GROUP = 8
MAX_SPLITS = 32
PARTIAL_FLOATS = HEAD_DIM + 16
PADDED_SCALAR = 8
CACHE_LAYOUTS = {"nd": 0, "nz32": 1}


@dataclass(frozen=True)
class DecodeWorkspace:
    output: torch.Tensor
    partials: torch.Tensor
    logsumexp: torch.Tensor
    status: torch.Tensor
    splits: int


def load_decode_extension(library: str | Path) -> None:
    """Load the independently built extension without changing stock ops."""
    torch.ops.load_library(str(library))


def validate_geometry(batch: int, heads: int, kv_heads: int, page: int, splits: int) -> None:
    if batch < 1 or kv_heads < 1 or heads < 1:
        raise ValueError("Nonempty batch and heads required")
    if heads % kv_heads or heads // kv_heads > MAX_GQA_GROUP:
        raise ValueError("GQA group must be an integer in [1,8]")
    if page < 64 or page % 64:
        raise ValueError("Page size must be a multiple of 64")
    if not 1 <= splits <= MAX_SPLITS:
        raise ValueError("Splits must be in [1,32]")


def make_decode_workspace(query: torch.Tensor, splits: int = 8, output: torch.Tensor | None = None) -> DecodeWorkspace:
    if query.ndim != 3 or query.shape[-1] != HEAD_DIM or query.dtype != torch.float16:
        raise ValueError("FP16 query [batch,heads,128] required")
    batch, heads, _ = query.shape
    if batch < 1 or heads < 1 or not 1 <= splits <= MAX_SPLITS:
        raise ValueError("Invalid batch/heads/splits")
    if output is None:
        output = torch.empty_like(query, memory_format=torch.contiguous_format)
    elif output.shape != query.shape or output.dtype != query.dtype or output.device != query.device:
        raise ValueError("Output must match query shape, dtype and device")
    return DecodeWorkspace(
        output=output,
        partials=torch.empty(batch, heads, splits, PARTIAL_FLOATS, device=query.device, dtype=torch.float32),
        logsumexp=torch.empty(batch, heads, PADDED_SCALAR, device=query.device, dtype=torch.float32),
        status=torch.empty(batch, heads, PADDED_SCALAR, device=query.device, dtype=torch.int32),
        splits=splits,
    )


def paged_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scale: torch.Tensor,
    key_offset: torch.Tensor,
    value_scale: torch.Tensor,
    value_offset: torch.Tensor,
    sequence_lengths: torch.Tensor,
    block_tables: torch.Tensor,
    workspace: DecodeWorkspace,
    softmax_scale: float | None = None,
    cache_layout: str = "nd",
) -> torch.Tensor:
    """Run complete attention, not dequantization followed by vendor attention.

    Q/output: FP16 [B,Hq,128]. Cache: contiguous physical [P,S,Hkv,128],
    either ordinary ND or logically viewed NZ32 [P,Hkv,4,S,32]. Scales and
    quantizer offsets: FP32 [Hkv,128] (any contiguous equivalent shape).
    Dequantization is (cache-offset)*scale, constant over the token axis.
    A centered K cache is supported with offset=0 because the omitted center
    is a query-wise softmax shift; returned LSE then refers to centered K.

    Device status[...,0]: 0=success, bit1=invalid length, bit2=invalid live
    block. Invalid sequences return zeros / -inf instead of reading OOB.
    Status inspection belongs outside the hot path; normal vLLM metadata is
    expected to satisfy the bounds. One workspace per concurrent stream.
    """
    if query.ndim != 3 or key_cache.ndim != 4:
        raise ValueError("Query rank 3 and cache rank 4 required")
    validate_geometry(query.shape[0], query.shape[1], key_cache.shape[2], key_cache.shape[1], workspace.splits)
    if cache_layout not in CACHE_LAYOUTS:
        raise ValueError("Unknown cache layout")
    scale = HEAD_DIM**-0.5 if softmax_scale is None else softmax_scale
    torch.ops.pspkv_ascend_decode.paged(
        query,
        key_cache,
        value_cache,
        key_scale,
        key_offset,
        value_scale,
        value_offset,
        sequence_lengths,
        block_tables,
        workspace.output,
        workspace.partials,
        workspace.logsumexp,
        workspace.status,
        workspace.splits,
        scale,
        CACHE_LAYOUTS[cache_layout],
    )
    return workspace.output

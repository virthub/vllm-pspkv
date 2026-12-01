# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit per-layer C8 decode integration; stock backend remains default.

Only eager DecodeOnly calls are replaced. Prefill, chunked prefill and the
parent's ACL graph branch continue through the stock backend. The operator
itself supports graph capture, tested independently; serving graph integration
needs separate metadata/lifetime validation.
"""

from dataclasses import dataclass, replace

import torch
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.attention_v1 import AscendC8AttentionBackendImpl, AttentionType
from vllm_ascend.ops.pspkv_decode import (
    CACHE_LAYOUTS,
    HEAD_DIM,
    DecodeWorkspace,
    make_decode_workspace,
    paged_decode,
    validate_geometry,
)


@dataclass(frozen=True)
class PspkvDecodeState:
    workspace: DecodeWorkspace
    scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    cache_layout: str
    max_batch: int


class PspkvC8AttentionBackendImpl(AscendC8AttentionBackendImpl):
    """Same C8 writer and prefill, with custom paged attention for decode."""

    def _forward_c8_decode(self, query, attn_metadata, output, layer):
        state = self._pspkv_decode_state
        batch = len(attn_metadata.seq_lens_list)
        if batch > state.max_batch:
            raise ValueError("Decode batch exceeds configured workspace capacity")
        if query.dtype != torch.float16 or query.ndim != 3:
            raise ValueError("Custom decode requires FP16 [B,H,128] query")
        # Views of preallocated attention workspace; scales are converted once.
        workspace = replace(
            state.workspace,
            output=output[:batch],
            partials=state.workspace.partials[:batch],
            logsumexp=state.workspace.logsumexp[:batch],
            status=state.workspace.status[:batch],
        )
        paged_decode(
            query[:batch],
            self.key_cache,
            self.value_cache,
            *state.scales,
            decode_lengths(attn_metadata, query.device)[:batch],
            attn_metadata.block_tables[:batch],
            workspace,
            softmax_scale=self.scale,
            cache_layout=state.cache_layout,
        )
        self._pspkv_decode_calls += 1
        return output


def decode_lengths(metadata, device):
    """Stage legacy CPU lengths once per forward, shared across all layers.

    Current pinned metadata deliberately uses CPU lengths for FIA. The cache
    lives on the forward context, never on a persistent metadata object, so
    replaying or reusing a metadata object in another forward cannot use stale
    lengths. Device-native metadata requires no copy. No device-to-CPU read.
    """
    if metadata.seq_lens.device == device:
        return metadata.seq_lens
    context = get_forward_context()
    if not hasattr(context, "_pspkv_decode_lengths"):
        context._pspkv_decode_lengths = {}
    key = (id(metadata), device)
    if key not in context._pspkv_decode_lengths:
        context._pspkv_decode_lengths[key] = metadata.seq_lens.to(device=device, dtype=torch.int32, non_blocking=True)
    return context._pspkv_decode_lengths[key]


def configure_pspkv_decode(layer, *, max_batch: int, page_size: int, splits: int = 8, cache_layout: str):
    """Opt in an existing C8 layer after weights/scales are loaded.

    Call in the model worker before timing. Does not invent a quantization
    configuration or calibration scales. Library loading is explicit. Use ND
    for the pinned 0.20.2 plugin; NZ32 requires a compatible cache writer.
    Cache tensor strides alone cannot identify the physical layout.
    """
    impl = layer.impl
    if type(impl) is not AscendC8AttentionBackendImpl:
        raise TypeError("An unmodified, already configured C8 layer is required")
    if impl.head_size != HEAD_DIM or cache_layout not in CACHE_LAYOUTS:
        raise ValueError("Head dimension 128 and an explicit valid layout required")
    if impl.sliding_window is not None or impl.alibi_slopes is not None or impl.attn_type != AttentionType.DECODER:
        raise ValueError("Only full-context decoder attention without ALiBi is supported")
    parallel = impl.vllm_config.parallel_config
    if any(
        getattr(parallel, name, 1) != 1 for name in ("decode_context_parallel_size", "prefill_context_parallel_size")
    ):
        raise ValueError("Context-parallel attention requires a separate adapter")
    validate_geometry(max_batch, impl.num_heads, impl.num_kv_heads, page_size, splits)
    device = layer.k_cache_scale.device
    impl._prepare_c8_scales(layer, device)
    # A research fixture may retain its source parameters on CPU while the
    # prepared/sharded scales are on the model device. Follow prepared scales.
    device = layer._c8_k_scale.device
    if device.type != "npu":
        raise ValueError("Prepare C8 scales on the model NPU before configuration")
    scales = []
    channels = impl.num_kv_heads * HEAD_DIM
    for name in ("_c8_k_scale", "_c8_k_offset", "_c8_v_scale", "_c8_v_offset"):
        value = getattr(layer, name).detach().float()
        if value.numel() == 1:
            value = value.expand(channels)
        scales.append(value.reshape(impl.num_kv_heads, HEAD_DIM).contiguous())
    query = torch.empty(max_batch, impl.num_heads, HEAD_DIM, dtype=torch.float16, device=device)
    impl._pspkv_decode_state = PspkvDecodeState(
        make_decode_workspace(query, splits), tuple(scales), cache_layout, max_batch
    )
    impl._pspkv_decode_calls = 0
    # Upstream C8 also activates per instance this way. Shared backend classes
    # and unrelated model instances are unchanged.
    impl.__class__ = PspkvC8AttentionBackendImpl


def disable_pspkv_decode(layer):
    """Restore the stock C8 decode for this layer only."""
    impl = layer.impl
    if type(impl) is not PspkvC8AttentionBackendImpl:
        raise TypeError("Layer does not use custom decode")
    impl.__class__ = AscendC8AttentionBackendImpl
    del impl._pspkv_decode_state
    del impl._pspkv_decode_calls

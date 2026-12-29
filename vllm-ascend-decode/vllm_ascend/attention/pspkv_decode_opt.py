# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in C8 decode with fused scatter, Vector/Cube engines and ACL Graph.

The original backend, prefill and native FP16 baseline are left intact.
Requires the separate pspkv_ascend_write library for fused-write mode.
"""

from dataclasses import dataclass, field

import os

import torch
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.pspkv_decode import (
    PspkvC8AttentionBackendImpl,
    configure_pspkv_decode,
    decode_lengths,
    disable_pspkv_decode,
)

CUBE_SCRATCH_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class QuantWriteState:
    coefficients: tuple[torch.Tensor, ...]
    status: torch.Tensor
    fused_write: bool
    fused_prefill: bool = False
    engine: str = "vector"
    graph_enabled: bool = False
    cube_scratch: torch.Tensor | None = None
    live_lengths: torch.Tensor | None = None
    # Per-layer ownership, bounded by captured graph buckets. Keep every raw
    # pointer argument alive until the owning model/graphs are destroyed.
    capture_inputs: dict = field(default_factory=dict, compare=False)


class PspkvC8OptimizedImpl(PspkvC8AttentionBackendImpl):
    def _nz_cache_view(self, cache: torch.Tensor, block_size: int) -> torch.Tensor:
        return cache.view(-1, self.num_kv_heads, self.head_size // 32, block_size, 32)

    def _forward_c8_decode(self, query, attn_metadata, output, layer):
        state = self._pspkv_decode_state
        workspace = state.workspace
        capturing = _EXTRA_CTX.capturing and self._pspkv_write_state.graph_enabled
        batch = query.shape[0] if capturing else len(attn_metadata.seq_lens_list)
        if batch > state.max_batch:
            raise ValueError("Decode batch exceeds workspace capacity")
        lengths = (
            graph_live_lengths(attn_metadata, query.device, batch, self._pspkv_write_state)
            if capturing
            else decode_lengths(attn_metadata, query.device)
        )
        tables = attn_metadata.block_tables
        # Native validation remains in place. Avoid constructing dataclasses
        # and repeating Python geometry validation for every layer/token.
        arguments = (
            query if query.shape[0] == batch else query[:batch],
            self.key_cache,
            self.value_cache,
            *state.scales,
            lengths if lengths.numel() == batch else lengths[:batch],
            tables if tables.shape[0] == batch else tables[:batch],
            output if output.shape[0] == batch else output[:batch],
            workspace.partials if batch == state.max_batch else workspace.partials[:batch],
            workspace.logsumexp if batch == state.max_batch else workspace.logsumexp[:batch],
            workspace.status if batch == state.max_batch else workspace.status[:batch],
        )
        write = self._pspkv_write_state
        if write.engine == "cube":
            torch.ops.pspkv_ascend_decode.cube(*arguments, write.cube_scratch, workspace.splits, self.scale)
        else:
            torch.ops.pspkv_ascend_decode.paged(*arguments, workspace.splits, self.scale, 0)
        self._pspkv_decode_calls += 1
        return output

    def _forward_prefill_fused(self, layer, query, key, value, kv_cache, attn_metadata, output):
        """Write the prompt KV cache in one fused quantize+scatter kernel.

        The attention itself still runs on the original FP16 K/V, exactly like
        the legacy C8 prefill path.  Only the separate quantize expression and
        the later npu_scatter_pa_kv_cache launch are replaced.
        """
        if self.key_cache is None:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
        if getattr(self, "kv_sharing_target_layer_name", None) is not None:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata, output)
        if key is None or value is None:
            return super().forward(layer, query, key, value, kv_cache, attn_metadata, output)
        self._prepare_c8_scales(layer, query.device)
        write = self._pspkv_write_state
        num_tokens = attn_metadata.num_actual_tokens
        block_size = self.vllm_config.cache_config.block_size
        k_cache = self._nz_cache_view(self.key_cache, block_size)
        v_cache = self._nz_cache_view(self.value_cache, block_size)
        status = torch.empty(num_tokens * 8, dtype=torch.int32, device=query.device)
        bulk_min = int(os.environ.get("PSPKV_BULK_PREFILL_MIN_TOKENS", "1000000000000000000"))
        if num_tokens >= bulk_min:
            torch.ops.pspkv_ascend_write_nz.scatter_nz_bulk(
                key[:num_tokens],
                value[:num_tokens],
                k_cache,
                v_cache,
                *write.coefficients,
                attn_metadata.slot_mapping[:num_tokens],
                status,
            )
        else:
            torch.ops.pspkv_ascend_write_nz.scatter_nz(
                key[:num_tokens],
                value[:num_tokens],
                k_cache,
                v_cache,
                *write.coefficients,
                attn_metadata.slot_mapping[:num_tokens],
                status,
            )
        self._pspkv_write_calls += 1
        if attn_metadata.attn_state == AscendAttentionState.ChunkedPrefill:
            return self._forward_c8_chunked_prefill(query, key, value, attn_metadata, output, layer)
        return self._forward_c8_fused_infer_attention(
            query, key, value, attn_metadata, output, layer
        )

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None
    ):
        write = self._pspkv_write_state
        graph_decode = write.graph_enabled and _EXTRA_CTX.capturing
        if graph_decode and (
            self.vllm_config.kv_transfer_config is not None
            or key is None
            or value is None
            or output_scale is not None
            or output_block_scale is not None
        ):
            raise NotImplementedError("Custom graph decode requires local KV writes and unquantized output")
        if (
            graph_decode
            and attn_metadata is not None
            and (
                getattr(attn_metadata, "max_query_len", None) not in (None, 1)
                or getattr(attn_metadata, "num_prefills", 0) > 0
            )
        ):
            raise NotImplementedError("Custom graph capture supports decode-only buckets")
        prefill = (
            attn_metadata is not None
            and attn_metadata.attn_state != AscendAttentionState.DecodeOnly
            and not graph_decode
        )
        if (
            prefill
            and write.fused_prefill
            and write.fused_write
            and not _EXTRA_CTX.capturing
            and self.vllm_config.kv_transfer_config is None
            and key is not None
            and value is not None
            and (
                attn_metadata.num_actual_tokens
                <= int(os.environ.get("PSPKV_FUSED_PREFILL_MAX_TOKENS", "1024"))
                or attn_metadata.num_actual_tokens
                >= int(os.environ.get("PSPKV_BULK_PREFILL_MIN_TOKENS", "1000000000000000000"))
            )
            and output_scale is None
            and output_block_scale is None
            and getattr(attn_metadata, "model_runner_type", None) != "pooling"
        ):
            if output is None:
                raise ValueError("Caller-provided output required")
            return self._forward_prefill_fused(layer, query, key, value, kv_cache, attn_metadata, output)
        if (
            not write.fused_write
            or attn_metadata is None
            or (attn_metadata.attn_state != AscendAttentionState.DecodeOnly and not graph_decode)
            or (_EXTRA_CTX.capturing and not write.graph_enabled)
            or self.vllm_config.kv_transfer_config is not None
            or key is None
            or value is None
            or output_scale is not None
            or output_block_scale is not None
        ):
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
        if output is None:
            raise ValueError("Caller-provided output required")
        batch = query.shape[0] if graph_decode else len(attn_metadata.seq_lens_list)
        if (
            not graph_decode and attn_metadata.num_actual_tokens != batch
        ) or batch > self._pspkv_decode_state.max_batch:
            raise ValueError("Only one live query per sequence is supported")
        self._layer_name = layer.layer_name
        if self.key_cache is None:
            self.key_cache, self.value_cache = kv_cache[0], kv_cache[1]
        if graph_decode:
            lengths = graph_live_lengths(attn_metadata, query.device, batch, write)
            if lengths.numel() < batch or attn_metadata.slot_mapping.numel() < batch:
                raise ValueError("Graph metadata must cover every padded query row")
            identity = (batch, query.data_ptr())
            tensors = (
                query,
                key,
                value,
                output,
                lengths,
                attn_metadata.block_tables,
                attn_metadata.slot_mapping,
                self.key_cache,
                self.value_cache,
                graph_decode_lengths(attn_metadata, query.device),
            )
            previous = write.capture_inputs.get(identity)
            if previous is not None and tuple(t.data_ptr() for t in previous) != tuple(t.data_ptr() for t in tensors):
                raise RuntimeError("Graph capture input addresses changed; create a separate graph bucket")
            write.capture_inputs[identity] = tensors
        torch.ops.pspkv_ascend_write.scatter(
            key[:batch],
            value[:batch],
            self.key_cache,
            self.value_cache,
            *write.coefficients,
            attn_metadata.slot_mapping[:batch],
            write.status[:batch],
        )
        self._pspkv_write_calls += 1
        return self._forward_c8_decode(query, attn_metadata, output, layer)


def graph_decode_lengths(metadata, device):
    """Use runner-owned device storage; never bake a CPU length copy into a graph."""
    lengths = getattr(metadata, "seq_lens_gpu", None)
    if lengths is None:
        lengths = metadata.seq_lens
    if lengths.device != device or lengths.dtype != torch.int32:
        raise RuntimeError("Custom graph decode requires runner-updated int32 seq_lens_gpu; CPU lengths are unsafe")
    return lengths


def graph_live_lengths(metadata, device, batch, write):
    """Mask padded rows once per captured forward, shared by all C8 layers.

    A runner can leave old positive lengths in inactive input-buffer rows.
    Slot -1 is the authoritative padding marker. The destination is allocated
    before capture, so warmup, capture and replay use the same address.
    """
    source = graph_decode_lengths(metadata, device)
    if batch == 1:
        return source
    if source.numel() < batch or metadata.slot_mapping.numel() < batch:
        raise ValueError("Graph metadata must cover every padded query row")
    context = get_forward_context()
    if not hasattr(context, "_pspkv_graph_live_lengths"):
        context._pspkv_graph_live_lengths = {}
    key = (source.data_ptr(), metadata.slot_mapping.data_ptr(), batch)
    if key not in context._pspkv_graph_live_lengths:
        if write.live_lengths is None:
            raise RuntimeError("Allocate graph live-length storage before capture")
        destination = write.live_lengths[:batch]
        torch.mul(source[:batch], metadata.slot_mapping[:batch] >= 0, out=destination)
        context._pspkv_graph_live_lengths[key] = destination
    return context._pspkv_graph_live_lengths[key]


def configure_optimized_decode(
    layer,
    *,
    max_batch: int,
    splits: int = 8,
    fused_write: bool = True,
    fused_prefill: bool = False,
    engine: str = "vector",
    graph: bool = False,
):
    if engine not in ("vector", "cube"):
        raise ValueError("engine must be vector or cube")
    if graph and not fused_write:
        raise ValueError("Graph decode requires the allocation-free fused writer")
    if engine == "cube" and not hasattr(torch.ops.pspkv_ascend_decode, "cube"):
        raise RuntimeError("Load the Cube decoder library instead of the legacy Vector-only library")
    configure_pspkv_decode(layer, max_batch=max_batch, page_size=128, splits=splits, cache_layout="nd")
    coefficients = []
    for name in ("_c8_k_inv_scale", "_c8_k_offset", "_c8_v_inv_scale", "_c8_v_offset"):
        tensor = getattr(layer, name).detach()
        if tensor.dtype != torch.float16:
            raise ValueError("Writer requires FP16 coefficients to match original C8 arithmetic")
        if tensor.numel() == 1:
            tensor = tensor.expand(layer.impl.num_kv_heads * 128)
        coefficients.append(tensor.reshape(layer.impl.num_kv_heads, 128).contiguous())
    impl = layer.impl
    impl._pspkv_write_state = QuantWriteState(
        tuple(coefficients),
        torch.empty(max_batch, 8, dtype=torch.int32, device=coefficients[0].device),
        fused_write,
        fused_prefill,
        engine,
        graph,
        torch.empty(CUBE_SCRATCH_BYTES, dtype=torch.uint8, device=coefficients[0].device) if engine == "cube" else None,
        live_lengths=torch.empty(max_batch, dtype=torch.int32, device=coefficients[0].device) if graph else None,
    )
    impl._pspkv_write_calls = 0
    impl.__class__ = PspkvC8OptimizedImpl


def disable_optimized_decode(layer):
    impl = layer.impl
    if type(impl) is not PspkvC8OptimizedImpl:
        raise TypeError("Layer does not use optimized decode")
    if impl._pspkv_write_state.capture_inputs:
        raise RuntimeError("Captured graphs retain this backend; destroy the engine before releasing its workspace")
    impl.__class__ = PspkvC8AttentionBackendImpl
    del impl._pspkv_write_state
    del impl._pspkv_write_calls
    disable_pspkv_decode(layer)

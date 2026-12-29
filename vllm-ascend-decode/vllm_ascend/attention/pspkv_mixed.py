# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit mixed FP16/INT8 backend for fresh prefill and optional decode Graph.

It borrows the native FP16 KV arena, so no duplicate full-size KV cache is
allocated. The scheduler remains conservative: it still budgets FP16 blocks.
"""

from dataclasses import dataclass, field, replace

import torch
from vllm.forward_context import get_forward_context

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState, AttentionType
from vllm_ascend.attention.pspkv_decode import decode_lengths
from vllm_ascend.attention.pspkv_decode_opt import graph_live_lengths
from vllm_ascend.ops.pspkv_decode import DecodeWorkspace, make_decode_workspace, validate_geometry
from vllm_ascend.ops.pspkv_mixed import (
    MixedCache,
    MixedComputePolicy,
    MixedCubeWorkspace,
    MixedPolicy,
    closing_indices,
    fresh_page_ranges,
    make_mixed_cache,
    make_mixed_cube_workspace,
    mixed_cube_decode,
    mixed_decode,
    mixed_write,
    mixed_write_decode,
    mixed_write_prefill,
)


@dataclass(frozen=True)
class MixedState:
    cache: MixedCache
    policy: MixedPolicy
    workspace: DecodeWorkspace
    write_status: torch.Tensor
    max_batch: int
    max_tokens: int
    cube_workspace: MixedCubeWorkspace | None = None
    compute_policy: MixedComputePolicy = MixedComputePolicy()
    graph_enabled: bool = False
    live_lengths: torch.Tensor | None = None
    capture_inputs: dict = field(default_factory=dict, compare=False)
    prefill_writer: str = "legacy"
    prefill_status: torch.Tensor | None = None
    prefill_engine: str = "native"
    decode_writer: str = "legacy"


def closing_slots(metadata, decode):
    context = get_forward_context()
    if not hasattr(context, "_pspkv_mixed_closing"):
        context._pspkv_mixed_closing = {}
    key = (id(metadata), decode)
    if key not in context._pspkv_mixed_closing:
        indices = closing_indices(metadata.seq_lens_list, metadata.actual_seq_lengths_q, decode)
        slots = metadata.slot_mapping
        if indices:
            index = torch.tensor(indices, dtype=torch.int64, device=slots.device)
            result = slots.index_select(0, index)
        else:
            result = slots[:0]
        context._pspkv_mixed_closing[key] = result
    return context._pspkv_mixed_closing[key]


def prefill_ranges(metadata):
    context = get_forward_context()
    if not hasattr(context, "_pspkv_mixed_prefill_ranges"):
        context._pspkv_mixed_prefill_ranges = {}
    key = id(metadata)
    if key not in context._pspkv_mixed_prefill_ranges:
        rows = fresh_page_ranges(metadata.seq_lens_list, metadata.actual_seq_lengths_q)
        context._pspkv_mixed_prefill_ranges[key] = torch.tensor(
            rows, dtype=torch.int64, device=metadata.slot_mapping.device
        ).reshape(-1, 2)
    return context._pspkv_mixed_prefill_ranges[key]


class PspkvMixedAttentionImpl(AscendAttentionBackendImpl):
    def forward_fresh_prefill(self, query, key, value, metadata, output, kv_cache):
        if self._pspkv_mixed.prefill_engine == "native":
            self._pspkv_prefill_native_calls += 1
            return self.forward_fused_infer_attention(query, key, value, metadata, output, kv_cache)
        ends = metadata.actual_seq_lengths_q
        lengths = [end - begin for begin, end in zip([0] + ends[:-1], ends)]
        if not lengths or lengths[0] <= 0 or any(length != lengths[0] for length in lengths):
            raise NotImplementedError("The explicit PFA experiment requires uniform fresh prompt lengths")
        batch, length = len(lengths), lengths[0]
        tokens = batch * length
        q = query[:tokens].reshape(batch, length, self.num_heads, self.head_size).transpose(1, 2).contiguous()
        k, v = [
            tensor[:tokens].reshape(batch, length, self.num_kv_heads, self.head_size).transpose(1, 2).contiguous()
            for tensor in (key, value)
        ]
        # A shared K shift subtracts the same constant from every valid logit
        # in a query row. It reduces PFA score cancellation without changing
        # the causal softmax in exact arithmetic; the persistent cache uses K.
        center = k.mean(dim=2, keepdim=True, dtype=torch.float32).to(k.dtype)
        k = k - center
        attention = torch.ops.npu.npu_prompt_flash_attention(
            q,
            k,
            v,
            num_heads=self.num_heads,
            num_key_value_heads=self.num_kv_heads,
            input_layout="BNSD",
            actual_seq_lengths=lengths,
            actual_seq_lengths_kv=lengths,
            atten_mask=metadata.attn_mask,
            sparse_mode=3,
            scale_value=self.scale,
        )
        output[:tokens] = attention.transpose(1, 2).contiguous().reshape(tokens, self.num_heads, self.head_size)
        self._pspkv_prefill_pfa_calls += 1
        return output

    def forward(
        self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None
    ):
        if output is None:
            raise ValueError("Preallocated output required")
        if attn_metadata is None:
            return output.fill_(0)
        state = self._pspkv_mixed
        graph_decode = _EXTRA_CTX.capturing and state.graph_enabled
        if (
            (_EXTRA_CTX.capturing and not state.graph_enabled)
            or output_scale is not None
            or output_block_scale is not None
        ):
            raise NotImplementedError("Enable mixed graph explicitly; output quantization is unsupported")
        if graph_decode and (
            getattr(attn_metadata, "max_query_len", None) not in (None, 1)
            or getattr(attn_metadata, "num_prefills", 0) > 0
        ):
            raise NotImplementedError("Mixed graph supports decode-only buckets")
        self._layer_name = layer.layer_name
        tokens = query.shape[0] if graph_decode else attn_metadata.num_actual_tokens
        if tokens > state.max_tokens or key is None or value is None:
            raise ValueError("Mixed writer capacity exceeded or missing K/V")
        slots = attn_metadata.slot_mapping[:tokens]
        decode = graph_decode or attn_metadata.attn_state == AscendAttentionState.DecodeOnly
        if decode:
            batch = tokens if graph_decode else len(attn_metadata.seq_lens_list)
            if tokens != batch or batch > state.max_batch:
                raise NotImplementedError("One live query per sequence required")
        else:
            # Validate fresh prompts before writing into a differently laid-out
            # cache. Never silently send a mixed cache to a stock cache reader.
            closing_indices(attn_metadata.seq_lens_list, attn_metadata.actual_seq_lengths_q, False)
            fresh = (
                attn_metadata
                if attn_metadata.attn_state == AscendAttentionState.PrefillNoCache
                else replace(attn_metadata, attn_state=AscendAttentionState.PrefillNoCache)
            )
            attention = self.forward_fresh_prefill(query, key, value, fresh, output, kv_cache)
            if attention is not output:
                output[:tokens] = attention[:tokens]
        if graph_decode:
            lengths = graph_live_lengths(attn_metadata, query.device, batch, state)
            identity = (batch, query.data_ptr())
            tensors = (query, key, value, output, lengths, attn_metadata.block_tables, slots)
            previous = state.capture_inputs.get(identity)
            if previous is not None and tuple(t.data_ptr() for t in previous) != tuple(t.data_ptr() for t in tensors):
                raise RuntimeError("Mixed graph input addresses changed within a captured bucket")
            state.capture_inputs[identity] = tensors
        if not decode and state.prefill_writer == "direct":
            ranges = prefill_ranges(attn_metadata)
            if state.prefill_status is None or ranges.shape[0] > state.prefill_status.shape[0]:
                raise ValueError("Fresh prefill descriptor capacity exceeded")
            mixed_write_prefill(
                key[:tokens],
                value[:tokens],
                slots,
                ranges,
                state.cache,
                state.prefill_status[: ranges.shape[0]],
                state.policy,
            )
            self._pspkv_last_prefill_pages = ranges.shape[0]
        elif decode and state.decode_writer == "fused":
            mixed_write_decode(
                key[:tokens], value[:tokens], slots, state.cache, state.write_status[:tokens], state.policy
            )
        else:
            # The legacy captured writer checks a fixed-size array on device.
            events = slots if graph_decode else closing_slots(attn_metadata, decode)
            mixed_write(
                key[:tokens],
                value[:tokens],
                slots,
                events,
                state.cache,
                state.write_status[:tokens],
                state.policy,
            )
        self._pspkv_mixed_writes += 1
        self._pspkv_last_write_tokens = tokens
        if not decode:
            self._pspkv_mixed_prefills += 1
            return output
        workspace = replace(
            state.workspace,
            output=output[:batch],
            partials=state.workspace.partials[:batch],
            logsumexp=state.workspace.logsumexp[:batch],
            status=state.workspace.status[:batch],
        )
        if not graph_decode:
            lengths = decode_lengths(attn_metadata, query.device)[:batch]
        if state.cube_workspace is None:
            mixed_decode(query[:batch], lengths, attn_metadata.block_tables[:batch], state.cache, workspace, self.scale)
        else:
            cube = replace(
                state.cube_workspace,
                decode=workspace,
                diagnostics=state.cube_workspace.diagnostics[:batch],
            )
            mixed_cube_decode(
                query[:batch],
                lengths,
                attn_metadata.block_tables[:batch],
                state.cache,
                cube,
                state.compute_policy,
                self.scale,
            )
        self._pspkv_mixed_decodes += 1
        self._pspkv_last_lengths = tuple(attn_metadata.seq_lens_list)
        self._pspkv_last_tables = attn_metadata.block_tables[:batch]
        self._pspkv_last_lengths_gpu = lengths
        return output


def configure_mixed_attention(
    layer,
    *,
    policy: MixedPolicy,
    max_batch=1,
    max_tokens=1024,
    splits=8,
    engine="vector",
    max_query_nmse=1e-5,
    max_probability_nmse=1e-5,
    graph=False,
    cube_optimization="none",
    max_context_tokens=None,
    prefill_writer="legacy",
    prefill_engine="native",
    decode_writer="legacy",
):
    """Call between completed requests after a stock FP16 warmup binds cache."""
    impl = layer.impl
    if prefill_engine not in ("native", "prompt_bnsd"):
        raise ValueError("Unsupported fresh prefill engine")
    if prefill_writer not in ("legacy", "direct"):
        raise ValueError("Unsupported fresh prefill writer")
    if prefill_writer == "direct" and not hasattr(torch.ops.pspkv_ascend_mixed, "write_prefill"):
        raise RuntimeError("Load the direct-prefill library")
    if decode_writer not in ("legacy", "fused"):
        raise ValueError("Unsupported decode writer")
    if decode_writer == "fused" and not hasattr(torch.ops.pspkv_ascend_mixed, "write_decode"):
        raise RuntimeError("Load the fused decode writer library")
    if engine not in ("vector", "cube_fp16", "cube_int8", "cube_int8_pv", "cube_int8_pair", "cube_int8_pair_pv"):
        raise ValueError("Unsupported mixed attention engine")
    compute_policy = MixedComputePolicy(
        engine in ("cube_int8", "cube_int8_pv", "cube_int8_pair", "cube_int8_pair_pv"),
        max_query_nmse,
        engine in ("cube_int8_pv", "cube_int8_pair_pv"),
        max_probability_nmse,
        2 if engine in ("cube_int8_pair", "cube_int8_pair_pv") else 1,
        cube_optimization,
    )
    if cube_optimization != "none" and engine not in ("cube_fp16", "cube_int8", "cube_int8_pair", "cube_int8_pair_pv"):
        raise ValueError("Cube optimization requires an explicit Cube engine or the matched FP16 control")
    if compute_policy.optimization_flags:
        required = "cube_pair_opt" if compute_policy.int8_components == 2 else "cube_opt"
        if not hasattr(torch.ops.pspkv_ascend_mixed, required):
            raise RuntimeError("Load the optimized mixed Cube library")
    if engine != "vector" and not hasattr(torch.ops.pspkv_ascend_mixed, "cube"):
        raise RuntimeError("Load mixed_cube.asc library before configuring the Cube engine")
    if compute_policy.int8_pv and not hasattr(torch.ops.pspkv_ascend_mixed, "cube_pv"):
        raise RuntimeError("Load the INT8 PV library before configuring cube_int8_pv")
    if compute_policy.int8_components == 2 and not hasattr(torch.ops.pspkv_ascend_mixed, "cube_pair"):
        raise RuntimeError("Load the paired INT8 library before configuring a pair engine")
    if type(impl) is not AscendAttentionBackendImpl:
        raise TypeError("An unmodified native FP16 backend is required")
    if (
        impl.head_size != 128
        or impl.sliding_window is not None
        or impl.alibi_slopes is not None
        or impl.attn_type != AttentionType.DECODER
        or getattr(impl, "sinks", None) is not None
    ):
        raise NotImplementedError("Only full-context D=128 decoder attention is supported")
    config = impl.vllm_config
    if (
        config.cache_config.enable_prefix_caching
        or config.kv_transfer_config is not None
        or getattr(config.parallel_config, "decode_context_parallel_size", 1) != 1
        or getattr(config.parallel_config, "prefill_context_parallel_size", 1) != 1
    ):
        raise NotImplementedError("Prefix cache, KV transfer and context parallel require separate integration")
    k, v = impl.key_cache, impl.value_cache
    if k is None or v is None or k.dtype != torch.float16 or v.dtype != torch.float16:
        raise ValueError("Run a completed native FP16 request before configuring mixed attention")
    if k.ndim != 4 or k.shape != v.shape or k.shape[1:] != (128, impl.num_kv_heads, 128):
        raise ValueError("Native cache must be ND [pages,128,kv_heads,128]")
    validate_geometry(max_batch, impl.num_heads, impl.num_kv_heads, 128, splits)
    if compute_policy.packed_value and impl.num_heads > 2 * impl.num_kv_heads:
        raise ValueError("Packed V requires GQA <= 2")
    if max_tokens < max_batch:
        raise ValueError("Writer capacity must cover decode batch")
    cache = make_mixed_cache(
        k.shape[0],
        impl.num_kv_heads,
        k.device,
        key_arena=k.view(torch.uint8).view(-1),
        value_arena=v.view(torch.uint8).view(-1),
        packed_value=compute_policy.packed_value,
    )
    query = torch.empty(max_batch, impl.num_heads, 128, dtype=torch.float16, device=k.device)
    workspace = make_decode_workspace(query, splits)
    if compute_policy.optimization_flags & 2 and (max_context_tokens is None or max_context_tokens <= 0):
        raise ValueError("Page controls need max_context_tokens before graph capture")
    control_pages = ((max_context_tokens + 127) // 128 + 15) // 16 * 16 if max_context_tokens else None
    impl._pspkv_mixed = MixedState(
        cache,
        policy,
        workspace,
        torch.empty(
            max_batch if prefill_writer == "direct" else max_tokens,
            impl.num_kv_heads,
            8,
            dtype=torch.int32,
            device=k.device,
        ),
        max_batch,
        max_tokens,
        make_mixed_cube_workspace(
            query, impl.num_kv_heads, splits, decode=workspace, policy=compute_policy, max_pages=control_pages
        )
        if engine != "vector"
        else None,
        compute_policy,
        graph_enabled=graph,
        live_lengths=torch.empty(max_batch, dtype=torch.int32, device=k.device) if graph else None,
        prefill_writer=prefill_writer,
        prefill_engine=prefill_engine,
        decode_writer=decode_writer,
        prefill_status=torch.empty(
            (max_tokens + 127) // 128 + max_batch, impl.num_kv_heads, 8, dtype=torch.int32, device=k.device
        )
        if prefill_writer == "direct"
        else None,
    )
    impl._pspkv_mixed_writes = 0
    impl._pspkv_mixed_decodes = 0
    impl._pspkv_mixed_prefills = 0
    impl._pspkv_last_write_tokens = 0
    impl._pspkv_last_prefill_pages = 0
    impl._pspkv_prefill_native_calls = 0
    impl._pspkv_prefill_pfa_calls = 0
    impl._pspkv_last_lengths = ()
    impl._pspkv_last_tables = None
    impl._pspkv_last_lengths_gpu = None
    impl.__class__ = PspkvMixedAttentionImpl


def disable_mixed_attention(layer):
    """Between requests only; prefix caching must stay disabled."""
    impl = layer.impl
    if type(impl) is not PspkvMixedAttentionImpl:
        raise TypeError("Layer is not using mixed precision")
    if impl._pspkv_mixed.capture_inputs:
        raise RuntimeError("Destroy the engine before releasing a captured mixed workspace")
    impl.__class__ = AscendAttentionBackendImpl
    for name in (
        "_pspkv_mixed",
        "_pspkv_mixed_writes",
        "_pspkv_mixed_decodes",
        "_pspkv_mixed_prefills",
        "_pspkv_last_write_tokens",
        "_pspkv_last_prefill_pages",
        "_pspkv_prefill_native_calls",
        "_pspkv_prefill_pfa_calls",
        "_pspkv_last_lengths",
        "_pspkv_last_tables",
        "_pspkv_last_lengths_gpu",
    ):
        delattr(impl, name)

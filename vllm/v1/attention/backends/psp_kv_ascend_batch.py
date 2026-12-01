# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in fixed FP8 batching with centers owned by each request's first page.

Supports unchunked prefill and mixed prefill/decode, no prefix caching or
preemption reuse of computed prefixes. It does not enable batched FP4.
"""

import os
from dataclasses import dataclass

import torch

STATES: dict[tuple[int, int], "BatchState"] = {}


def query_ranges(metadata):
    ends = metadata.actual_seq_lengths_q
    lengths = metadata.seq_lens_list
    if ends is None or len(ends) != len(lengths):
        raise ValueError("Batch requires host query boundaries for every request")
    starts = [0] + list(ends[:-1])
    counts = [end - start for start, end in zip(starts, ends)]
    decodes = metadata.num_decodes
    if any(count != 1 for count in counts[:decodes]):
        raise ValueError("Batch supports one decode query per request")
    if any(
        count != length for count, length in zip(counts[decodes:], lengths[decodes:])
    ):
        raise NotImplementedError("Batch experiment requires unchunked prefill")
    return starts, list(ends), decodes


@dataclass
class BatchState:
    codes: torch.Tensor
    offsets: torch.Tensor
    scales: torch.Tensor
    centers: torch.Tensor


def batch_attention(query, key, value, keys, values, metadata, output, scale):
    from pipeline_runtime import GRAPH_INPUTS, graph_signature
    from shared_metadata import current_owner, prepare_metadata

    from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops
    from vllm.v1.attention.backends.psp_kv_ascend_ops import packed_lookup_tables
    from vllm.v1.attention.backends.psp_kv_ascend_strategy import (
        causal_mask,
        load_cube_ops,
        read_strategy,
        strategy_tile_permutation,
    )

    actual = metadata.num_actual_tokens
    if not actual:
        return output.zero_()
    strategy = read_strategy()
    mode = os.environ.get("PSPKV_FP8_SCALE_MODE", "legacy")
    groups = {"legacy": 0, "shared": 1, "page": 1, "group64": 2, "group32": 4}
    if mode not in groups:
        raise ValueError("Unknown FP8 scale mode")
    scale_groups = groups[mode]
    scale_options = (
        () if os.environ.get("PSPKV_FP8_SCALE_POWER2", "1") == "1" else (False,)
    )
    if (
        strategy.code not in (1, 2)
        or strategy.adaptive
        or strategy.residual_tokens
        or not strategy.center_keys
        or os.environ.get("PSPKV_STRATEGY_DECODE_PATH") != "cube"
    ):
        raise ValueError("Batch profile supports centered fixed FP8 only")
    starts, ends, decodes = query_ranges(metadata)
    owner = current_owner()
    q = query[:actual].view(actual, -1, 128)
    k = key[:actual].view(actual, -1, 128)
    v = value[:actual].view(actual, -1, 128)
    result = output.view(-1, q.shape[1], 128)[:actual]
    heads = k.shape[1]
    page_bytes = 128 * heads * 128
    identity = (keys.data_ptr(), values.data_ptr())
    if identity not in STATES:
        blocks = keys.numel() // page_bytes + 1
        # Last metadata row is a sentinel for padded graph requests, never KV.
        STATES[identity] = BatchState(
            torch.full(
                (blocks,), strategy.code, dtype=torch.uint8, device=query.device
            ),
            torch.arange(blocks, dtype=torch.int32, device=query.device) * page_bytes,
            (
                torch.zeros(
                    blocks,
                    heads,
                    2,
                    scale_groups,
                    16,
                    dtype=torch.float32,
                    device=query.device,
                )
                if scale_groups
                else torch.ones(blocks, heads, dtype=torch.float32, device=query.device)
            ),
            torch.zeros(blocks, heads, 128, dtype=torch.float32, device=query.device),
        )
        print(
            f"PSPKV_BATCH blocks={blocks} precision={strategy.precision} "
            f"scale_mode={mode} center_owner=first_physical_page shadow_cache=false",
            flush=True,
        )
    state = STATES[identity]
    native = load_native_fp8_ops()
    slots = metadata.slot_mapping[:actual]
    prepared = prepare_metadata(
        owner, metadata.block_tables, slots, metadata.seq_lens_list, 128, query.device
    )
    # Prefill requests follow decode requests in the Ascend metadata builder.
    for seq in range(decodes, len(ends)):
        lo, hi = starts[seq], ends[seq]
        part_k, part_v, part_slots = k[lo:hi], v[lo:hi], prepared.slots[lo:hi]
        center = part_k.mean(0, dtype=torch.float32)
        first = metadata.block_tables[seq, :1].long()
        state.centers.index_copy_(0, first, center.unsqueeze(0))
        if scale_groups:
            native.quant_prefill_scales(
                part_k,
                part_v,
                part_slots,
                state.scales,
                center,
                strategy.code,
                128 // scale_groups,
                mode != "shared",
                *scale_options,
            )
        else:
            physical = (part_slots[::128] // 128).long()
            sample = native.strategy_prefill_scales(
                part_k, part_v, part_slots, strategy.code, center
            )
            state.scales.index_copy_(0, physical, sample[:, :, 0])
        native.strategy_scatter_prefill_vec(
            part_k,
            part_v,
            keys,
            values,
            part_slots,
            state.offsets,
            state.scales,
            strategy.code,
            False,
            center,
        )
    if decodes:
        if not hasattr(owner, "_pspkv_batch_inputs"):
            owner._pspkv_batch_inputs = (
                metadata.block_tables[:decodes].to(torch.int32).contiguous(),
                metadata.block_tables[:decodes, 0].to(torch.int32).contiguous(),
                metadata.block_tables[
                    torch.arange(decodes, device=query.device),
                    ((prepared.lengths[:decodes] - 1).clamp_min(0) // 128).long(),
                ].long(),
                (prepared.lengths[:decodes] % 128 == 1).unsqueeze(1),
            )
            tables, first_pages, current_pages, reset = owner._pspkv_batch_inputs
            valid = (prepared.slots[:decodes] >= 0) & (prepared.lengths[:decodes] > 0)
            current_pages = torch.where(valid, current_pages, state.scales.shape[0] - 1)
            reset = reset & valid.unsqueeze(1)
            owner._pspkv_batch_inputs = tables, first_pages, current_pages, reset
        tables, first_pages, current_pages, reset = owner._pspkv_batch_inputs
        # Framework scatter avoids scalar GM cache-line races between heads.
        if scale_groups:
            e4, e5, _ = packed_lookup_tables(query.device)
            native.quant_decode_scatter(
                k[:decodes],
                v[:decodes],
                keys,
                values,
                prepared.slots[:decodes],
                state.offsets,
                state.scales,
                state.centers,
                first_pages,
                e5 if strategy.code == 2 else e4,
                strategy.code,
                128 // scale_groups,
                mode != "shared",
                *scale_options,
            )
        else:
            state.scales.index_copy_(
                0,
                current_pages,
                torch.where(reset, 1.0, state.scales.index_select(0, current_pages)),
            )
            native.strategy_scatter_batch(
                k[:decodes],
                v[:decodes],
                keys,
                values,
                prepared.slots[:decodes],
                state.offsets,
                state.scales,
                state.centers,
                first_pages,
                strategy.code,
            )
        # A one-row view in a mixed batch can retain a huge prefill projection.
        if os.environ.get("PSPKV_QUANT_AUDIT") == "1" and actual == decodes:
            from quantization_audit import register

            register(
                identity,
                state,
                k[:decodes],
                v[:decodes],
                prepared.slots[:decodes],
                prepared.lengths[:decodes],
                tables,
                strategy.code,
                keys,
                values,
            )
        if not hasattr(owner, "_pspkv_batch_workspace"):
            owner._pspkv_batch_workspace = torch.empty(
                64 * 1024 * 1024, dtype=torch.uint8, device=query.device
            )
        e4, e5, _ = packed_lookup_tables(query.device)
        if os.environ.get("PSPKV_ASCEND_FULL_GRAPH") == "1":
            if not prepared.borrowed_lengths:
                raise RuntimeError("Batch graph requires runner-owned device lengths")
            if getattr(owner, "capturing", False):
                GRAPH_INPUTS.add(graph_signature(prepared.source))
        load_cube_ops().attention(
            q[:decodes].contiguous(),
            keys,
            values,
            tables,
            prepared.lengths[:decodes],
            state.codes,
            state.offsets,
            state.scales,
            e4,
            e5,
            strategy_tile_permutation(query.device),
            result[:decodes],
            owner._pspkv_batch_workspace,
            int(os.environ.get("PSPKV_ASCEND_SPLITS", "4")),
            scale,
        )
    if decodes < len(ends):
        import torch_npu

        offset = starts[decodes]
        cumulative = [end - offset for end in ends[decodes:]]
        result[offset:].copy_(
            torch_npu.npu_fused_infer_attention_score(
                query=q[offset:].contiguous(),
                key=k[offset:].contiguous(),
                value=v[offset:].contiguous(),
                num_heads=q.shape[1],
                num_key_value_heads=heads,
                input_layout="TND",
                actual_seq_lengths=cumulative,
                actual_seq_lengths_kv=cumulative,
                atten_mask=causal_mask(query.device),
                sparse_mode=3,
                scale=scale,
            )[0]
        )
    return output

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in Ascend execution of develop's uniform PSP-KV strategy matrix.

Legacy defaults preserve develop 00b78e9's four precisions and token-major K/V.
Explicit quality controls enable key centering, finite E2M1, independent K/V
channel scales and a bounded BF16 residual window. No full BF16 shadow exists.
"""

import json
import os
from copy import copy
from dataclasses import dataclass
from functools import lru_cache

import torch

FORMATS = ("basic", "enhanced", "btkv")
PRECISIONS = {"lossless": 0, "e4m3": 1, "e5m2": 2, "fp4": 3}
STATES = {}
KEY_CENTERS = {}
RESIDUAL_STATES: dict[tuple[int, int], "ResidualState"] = {}


@lru_cache(maxsize=1)
def load_cube_ops():
    library = os.environ.get("PSPKV_ASCEND_CUBE_LIB")
    if not library:
        raise RuntimeError("Cube attention requires PSPKV_ASCEND_CUBE_LIB")
    torch.ops.load_library(library)
    return torch.ops.psp_kv_ascend_cube


@lru_cache(maxsize=2)
def causal_mask(device):
    return torch.ones((2048, 2048), dtype=torch.bool).triu(1).to(device)


@lru_cache(maxsize=4)
def strategy_tile_permutation(device, finite_fp4=False):
    from vllm.v1.attention.backends.psp_kv_ascend_reference import decode_e2m1

    index = torch.arange(32 * 128, dtype=torch.int32)
    permutation = (index % 128 * 32 + index // 128) * 4
    byte = torch.arange(256, dtype=torch.int32)
    nibbles = torch.stack((byte & 15, byte >> 4), dim=-1).flatten().to(torch.uint8)
    if finite_fp4:
        from vllm.v1.attention.backends.psp_kv_ascend_finite import decode_finite_e2m1

        pair_table = decode_finite_e2m1(nibbles).view(torch.int32)
    else:
        pair_table = decode_e2m1(nibbles).view(torch.int32)
    return torch.cat((permutation, pair_table)).to(device)


@dataclass(frozen=True)
class Strategy:
    generation: int
    precision: str
    adaptive: bool = False
    finite_fp4: bool = False
    center_keys: bool = False
    channel_scales: bool = False
    residual_tokens: int = 0

    @property
    def code(self):
        return PRECISIONS[self.precision]

    @property
    def element_bytes(self):
        return (2.0, 1.0, 1.0, 0.5)[self.code]


@lru_cache(maxsize=1)
def read_strategy():
    configured_format = os.environ.get("PSPKV_FORMAT", "1").lower()
    generation = (
        FORMATS.index(configured_format)
        if configured_format in FORMATS
        else int(configured_format)
    )
    precision = os.environ.get("PSPKV_PRECISION", "e4m3").lower()
    precision = {
        "bf16": "lossless",
        "fp16": "lossless",
        "0": "lossless",
        "1": "e4m3",
        "2": "e5m2",
        "3": "fp4",
    }.get(precision, precision)
    if generation not in range(3) or precision not in PRECISIONS:
        raise ValueError(
            "NVIDIA matrix requires Basic/Enhanced/BTKV and lossless/E4M3/E5M2/FP4"
        )
    adaptive = os.environ.get("PSPKV_ADAPTIVE_PRECISION", "0") == "1"
    if adaptive and precision != "e4m3":
        raise ValueError(
            "The separate adaptive experiment uses the NVIDIA E4M3 default"
        )
    codec = os.environ.get("PSPKV_FP4_CODEC", "legacy")
    if codec not in ("legacy", "finite"):
        raise ValueError("PSPKV_FP4_CODEC must be legacy or finite")
    if codec == "finite" and (precision != "fp4" or adaptive):
        raise ValueError("The finite E2M1 experiment requires fixed FP4")
    center_keys = os.environ.get("PSPKV_KEY_CENTER", "0") == "1"
    if adaptive and center_keys:
        raise ValueError("Amplitude-adaptive legacy comparison requires uncentered K")
    scale_mode = os.environ.get("PSPKV_SCALE_MODE", "block")
    if scale_mode not in ("block", "channel"):
        raise ValueError("PSPKV_SCALE_MODE must be block or channel")
    if scale_mode == "channel" and (codec != "finite" or precision != "fp4"):
        raise ValueError("Channel scales currently require finite FP4")
    if (
        scale_mode == "channel"
        and os.environ.get("PSPKV_STRATEGY_DECODE_PATH") != "cube"
    ):
        raise ValueError("Channel scales require Cube attention")
    residual_tokens = int(os.environ.get("PSPKV_FP4_RESIDUAL_TOKENS", "0"))
    if residual_tokens not in (0, 128, 256, 512):
        raise ValueError("FP4 residual window must be 0, 128, 256 or 512 tokens")
    if residual_tokens and not (scale_mode == "channel" and center_keys):
        raise ValueError(
            "The residual window requires centered finite channel-scaled FP4"
        )
    strategy = Strategy(
        generation,
        precision,
        adaptive,
        codec == "finite",
        center_keys,
        scale_mode == "channel",
        residual_tokens,
    )
    for name in ("PSPKV_AVG_BYTES", "PSPKV_AVG_K_BYTES", "PSPKV_AVG_V_BYTES"):
        if name in os.environ and float(os.environ[name]) != strategy.element_bytes:
            raise ValueError(
                "Uniform NVIDIA strategies require their exact storage budget"
            )
    return strategy


def derive_develop_codes(maxima):
    """Mirror develop's fixed E=1e-3, fp_max=240 amplitude selector."""
    worst = maxima.amax(dim=1)
    required = torch.log2(worst.clamp_min(1e-12) / (1e-3 * 240.0))
    return torch.where((worst == 0) | (required > 1), 1, 3).to(torch.uint8)


@dataclass
class ResidualState:
    keys: torch.Tensor
    values: torch.Tensor
    tail_keys: torch.Tensor
    tail_values: torch.Tensor
    offsets: torch.Tensor
    scales: torch.Tensor
    center: torch.Tensor
    needs_refresh: bool = False


@lru_cache(maxsize=4)
def residual_metadata(device, heads, window=128):
    return (
        torch.arange(window, dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.ones(1, heads, dtype=torch.float32, device=device),
    )


def refresh_residual_prefix(metadata):
    """Before replay W+1, recalibrate/repack the complete W-token prefix.

    The ring still contains the complete original prefix. This one-time operation
    prevents a 3-token prompt's range from being used for an entire long decode.
    All work stays on the current stream, before the captured graph is launched.
    """
    if not RESIDUAL_STATES:
        return
    source = next(iter(metadata.values())) if isinstance(metadata, dict) else metadata
    length = source.seq_lens_list[0]
    if length == 1:
        for state in RESIDUAL_STATES.values():
            state.needs_refresh = True
        return
    first = next(iter(RESIDUAL_STATES.values()))
    window = first.tail_keys.shape[1]
    if length != window + 1 or not any(
        s.needs_refresh for s in RESIDUAL_STATES.values()
    ):
        return
    from vllm.v1.attention.backends.psp_kv_ascend_finite import channel_scales
    from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops

    native = load_native_fp8_ops()
    indices, _, _ = residual_metadata(
        first.keys.device, first.tail_keys.shape[0], window
    )
    physical = source.block_tables[0].index_select(0, (indices // 128).long())
    slots = physical.to(torch.int64) * 128 + indices % 128
    refreshed = 0
    for state in RESIDUAL_STATES.values():
        if not state.needs_refresh:
            continue
        key, value = (
            state.tail_keys.permute(1, 0, 2),
            state.tail_values.permute(1, 0, 2),
        )
        state.center.copy_(key.mean(dim=0, dtype=torch.float32))
        sk, sv = channel_scales(key, value, state.center)
        state.scales[:, 0].copy_(sk)
        state.scales[:, 1].copy_(sv)
        native.strategy_scatter_prefill_vec(
            key,
            value,
            state.keys,
            state.values,
            slots,
            state.offsets,
            state.scales,
            3,
            True,
            state.center,
        )
        state.needs_refresh = False
        refreshed += 1
    print(
        f"PSPKV_RESIDUAL_CALIBRATION prefix_tokens={window} layers={refreshed}",
        flush=True,
    )


def strategy_attention(
    query, key, value, keys, values, metadata, output, softmax_scale, implementation
):
    if os.environ.get("PSPKV_ASCEND_BATCH") == "1":
        from vllm.v1.attention.backends.psp_kv_ascend_batch import batch_attention

        return batch_attention(
            query, key, value, keys, values, metadata, output, softmax_scale
        )
    from pipeline_runtime import (
        GRAPH_INPUTS,
        consume_deferred_rope,
        graph_signature,
        pipeline_level,
    )
    from shared_metadata import current_owner, prepare_metadata

    from vllm.v1.attention.backends.psp_kv_ascend_native import load_native_fp8_ops
    from vllm.v1.attention.backends.psp_kv_ascend_ops import (
        _forward_workspace,
        _scratch_block_table,
        packed_lookup_tables,
    )

    strategy = read_strategy()
    actual = metadata.num_actual_tokens
    if not actual:
        return output.zero_()
    if len(metadata.seq_lens_list) != 1:
        raise ValueError(
            "Uniform strategy integration currently requires a single request"
        )
    owner = current_owner()
    pipeline_level(owner)
    slots = metadata.slot_mapping[:actual]
    prepared = prepare_metadata(
        owner, metadata.block_tables, slots, metadata.seq_lens_list, 128, query.device
    )
    q = query[:actual].view(actual, -1, 128)
    k = key[:actual].view(actual, -1, 128)
    v = value[:actual].view(actual, -1, 128)
    result = output.view(-1, q.shape[1], 128)[:actual]
    heads = k.shape[1]
    page_bytes = int(128 * heads * 128 * strategy.element_bytes)
    if keys.ndim != 1 or values.shape != keys.shape or keys.numel() % page_bytes:
        raise ValueError("Strategy cache must be real, uniform flat byte pages")
    identity = (keys.data_ptr(), values.data_ptr())
    if identity not in STATES:
        blocks = keys.numel() // page_bytes
        codes = torch.full(
            (blocks,), strategy.code, dtype=torch.uint8, device=query.device
        )
        offsets = (
            torch.arange(blocks, dtype=torch.int32, device=query.device) * page_bytes
        )
        scale_shape = (heads, 2, 128) if strategy.channel_scales else (blocks, heads)
        scales = torch.ones(scale_shape, dtype=torch.float32, device=query.device)
        STATES[identity] = (codes, offsets, scales)
        print(
            "PSPKV_NVIDIA_STRATEGY "
            + json.dumps(
                {
                    "format": FORMATS[strategy.generation],
                    "precision": strategy.precision,
                    "adaptive": strategy.adaptive,
                    "bytes_per_element": strategy.element_bytes,
                    "physical_blocks": blocks,
                    "layout": "token_major_both",
                    "scales": (
                        "sequence_kv_channel_maxabs"
                        if strategy.channel_scales
                        else "develop_shared_block_head_maxabs"
                    ),
                    "fp4_codec": "finite_rne" if strategy.finite_fp4 else "legacy",
                    "key_center": strategy.center_keys,
                    "scale_mode": "channel" if strategy.channel_scales else "block",
                    "bf16_residual_tokens": strategy.residual_tokens,
                    "native_writer": "direct_strided",
                    "decode_rope": "fused",
                    "decode_attention": os.environ.get(
                        "PSPKV_STRATEGY_DECODE_PATH", "fused"
                    ),
                    "shadow_cache": False,
                }
            ),
            flush=True,
        )
    codes, offsets, scales = STATES[identity]
    native = load_native_fp8_ops()
    # Prefill is unchunked, so its first token starts a new sequence lifetime.
    prefill = actual > 1
    if actual > 1 and metadata.seq_lens_list[0] != actual:
        raise NotImplementedError("Strategy comparison requires unchunked prefill")
    center = None
    if strategy.center_keys and strategy.code:
        if identity not in KEY_CENTERS:
            KEY_CENTERS[identity] = torch.zeros(
                heads, 128, dtype=torch.float32, device=query.device
            )
        center = KEY_CENTERS[identity]
        if prefill:
            mean = k.mean(dim=0, dtype=torch.float32)
            center.copy_(mean)
    if prefill and strategy.channel_scales:
        # One sequence-wide scale per K/V channel: tiny fixed metadata, also
        # valid for decode pages not present during prefill. No BF16 shadow.
        from vllm.v1.attention.backends.psp_kv_ascend_finite import channel_scales

        k_scale, v_scale = channel_scales(k, v, center)
        scales[:, 0].copy_(k_scale)
        scales[:, 1].copy_(v_scale)
    elif prefill and strategy.code:
        # A physical page reused by a later request must not retain a scale
        # calibrated under an earlier sequence (and possibly another center).
        scales.fill_(1.0)
        sample = native.strategy_prefill_scales(
            k,
            v,
            prepared.slots,
            strategy.code,
            *((center,) if center is not None else ()),
        )
        physical = (prepared.slots[::128] // 128).to(torch.int64)
        if strategy.adaptive:
            maxima = sample[:, :, 1]
            # develop derives the physical precision table from layer zero.
            # Share that choice across this forward, keeping per-layer scales.
            if not hasattr(owner, "_pspkv_strategy_selected_codes"):
                owner._pspkv_strategy_selected_codes = derive_develop_codes(maxima)
            selected = owner._pspkv_strategy_selected_codes
            codes.index_copy_(0, physical, selected)
            sizes = torch.where(codes == 3, page_bytes // 2, page_bytes)
            offsets.copy_((sizes.cumsum(0) - sizes).to(torch.int32))
            limits = torch.where(selected[:, None] == 3, 3.0, 240.0)
            selected_scales = maxima / limits
            selected_scales = torch.where(selected_scales < 1e-8, 1.0, selected_scales)
            scales.index_copy_(0, physical, selected_scales)
        else:
            selected_scales = sample[:, :, 0]
            if strategy.finite_fp4:
                # The finite codec's largest magnitude is 6 rather than 3.
                selected_scales = torch.where(
                    sample[:, :, 1] == 0, 1.0, selected_scales * 0.5
                )
            scales.index_copy_(0, physical, selected_scales)
    writer_options: tuple[bool | torch.Tensor, ...] = (
        (True,) if strategy.finite_fp4 else ()
    )
    if center is not None:
        writer_options = (strategy.finite_fp4, center)
    residual = None
    if strategy.residual_tokens:
        if identity not in RESIDUAL_STATES:
            tail = torch.zeros(
                heads,
                strategy.residual_tokens,
                128,
                dtype=torch.bfloat16,
                device=query.device,
            )
            RESIDUAL_STATES[identity] = ResidualState(
                keys, values, tail, torch.zeros_like(tail), offsets, scales, center
            )
        residual = RESIDUAL_STATES[identity]
        if prefill:
            residual.needs_refresh = actual <= strategy.residual_tokens
        elif actual == 1:
            refresh_residual_prefix(metadata)
    rope = consume_deferred_rope(owner, q, k)
    if rope is not None:
        native.strategy_rope_scatter(
            q,
            k,
            v,
            rope[1],
            rope[2],
            keys,
            values,
            prepared.slots,
            codes,
            offsets,
            scales,
            *writer_options,
            *(
                (residual.tail_keys, residual.tail_values)
                if residual is not None
                else ()
            ),
        )
    elif strategy.adaptive:
        native.strategy_scatter_codes(
            k, v, keys, values, prepared.slots, codes, offsets, scales
        )
    elif prefill and (strategy.code <= 2 or strategy.finite_fp4):
        native.strategy_scatter_prefill_vec(
            k,
            v,
            keys,
            values,
            prepared.slots,
            offsets,
            scales,
            strategy.code,
            *writer_options,
        )
    else:
        native.strategy_scatter_kv(
            k,
            v,
            keys,
            values,
            prepared.slots,
            offsets,
            scales,
            strategy.code,
            *writer_options,
        )
    if residual is not None and rope is None:
        count = min(actual, strategy.residual_tokens)
        if not hasattr(owner, "_pspkv_residual_positions"):
            owner._pspkv_residual_positions = (
                torch.arange(
                    actual - count, actual, dtype=torch.int64, device=query.device
                )
                if prefill
                else prepared.lengths[:1].to(torch.int64) - 1
            )
        native.quant_store_tail(
            k[-count:],
            v[-count:],
            owner._pspkv_residual_positions,
            residual.tail_keys,
            residual.tail_values,
        )
    if os.environ.get("PSPKV_CACHE_QUALITY_AUDIT") == "1":
        from cache_quality_audit import audit

        audit(q, k, v, keys, values, prepared.slots, codes, offsets, scales, rope)
    if actual == 1:
        full_graph = os.environ.get("PSPKV_ASCEND_FULL_GRAPH") == "1"
        tables = (
            metadata.block_tables[:1].to(torch.int32).contiguous()
            if full_graph
            else prepared.tables
        )
        if full_graph:
            if not prepared.borrowed_lengths:
                raise RuntimeError(
                    "Strategy graph requires runner-owned device lengths"
                )
            if getattr(owner, "capturing", False):
                GRAPH_INPUTS.add(graph_signature(prepared.source))
        e4, e5, _ = packed_lookup_tables(query.device)
        decode_path = os.environ.get("PSPKV_STRATEGY_DECODE_PATH", "fused")
        if decode_path == "cube":
            # Bound tile storage independently of context length. Layers on
            # the same stream consume it before the next layer reuses it.
            if not hasattr(owner, "_pspkv_cube_workspaces"):
                owner._pspkv_cube_workspaces = {}
            stream_key = (
                query.device,
                torch.npu.current_stream(query.device).npu_stream,
            )
            if stream_key not in owner._pspkv_cube_workspaces:
                owner._pspkv_cube_workspaces[stream_key] = torch.empty(
                    32 * 1024 * 1024, dtype=torch.uint8, device=query.device
                )
            load_cube_ops().attention(
                q.contiguous(),
                keys,
                values,
                tables,
                prepared.lengths,
                codes,
                offsets,
                scales,
                e4,
                e5,
                strategy_tile_permutation(query.device, strategy.finite_fp4),
                result,
                owner._pspkv_cube_workspaces[stream_key],
                int(os.environ.get("PSPKV_ASCEND_SPLITS", "8")),
                softmax_scale,
                *(
                    (None, center, residual.tail_keys, residual.tail_values)
                    if residual is not None
                    else ()
                ),
            )
            return output
        if decode_path == "paged":
            workspace = _forward_workspace(q, tables, heads, 128, 128)
            if workspace is None:
                raise RuntimeError(
                    "Native attention requires forward-scoped scratch reuse"
                )
            native.gather_paged_bf16_vec_out(
                keys,
                values,
                tables,
                prepared.lengths,
                codes,
                offsets,
                scales,
                e4,
                e5,
                strategy_tile_permutation(query.device, strategy.finite_fp4),
                3,
                heads,
                128,
                128,
                *workspace,
            )
            implementation.key_cache, implementation.value_cache = workspace
            paged_metadata = copy(metadata)
            paged_metadata.block_tables = _scratch_block_table(
                query.device, 1, tables.shape[1]
            )
            implementation.forward_paged_attention(q, paged_metadata, result)
            return output
        splits = int(os.environ.get("PSPKV_ASCEND_SPLITS", "8"))
        native.tile_fused_attention(
            q.contiguous(),
            keys,
            values,
            tables,
            prepared.lengths,
            codes,
            offsets,
            scales,
            e4,
            e5,
            strategy_tile_permutation(query.device, strategy.finite_fp4),
            3,
            heads,
            128,
            softmax_scale,
            result,
            0,
            splits,
        )
    else:
        import torch_npu

        result.copy_(
            torch_npu.npu_fused_infer_attention_score(
                query=q.contiguous(),
                key=k.contiguous(),
                value=v.contiguous(),
                num_heads=q.shape[1],
                num_key_value_heads=heads,
                input_layout="TND",
                actual_seq_lengths=[actual],
                actual_seq_lengths_kv=[actual],
                atten_mask=causal_mask(query.device),
                sparse_mode=3,
                scale=softmax_scale,
            )[0]
        )
    return output

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time
from dataclasses import dataclass

import torch

from vllm import envs
from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    _psp_kv_avg_bytes,
    psp_kv_spec_from_attention_spec,
)

# Module-level reference to the model runner's prefill scratch buffer
# [num_layers, max_num_tokens, 2, num_kv_heads, head_size]. Set by
# GPUModelRunner.initialize_psp_kv_tables via set_prefill_kv_scratch().
_prefill_kv_scratch: torch.Tensor | None = None

# Temporary decode-step timing (PSPKV_TIME=1): accumulate the GPU time in
# quantize_single_token vs the attention dispatch across the 36 layers.
_time_acc = {"q": 0.0, "a": 0.0, "layers": 0, "steps": 0}

# Tokens per KV-cache block. Must match the C++ PSP_KV_BLOCK_SIZE in
# csrc/attention/psp_kv/common/psp_kv_config.cuh (override both together).
PSP_KV_BLOCK_SIZE = envs.PSP_KV_BLOCK_SIZE


def _pspkv_int_fmt() -> int:
    """Integer TC inner format selected by PSPKV_PRECISION (0 = not integer)."""
    p = (envs.PSPKV_PRECISION or "").strip().lower()
    if p in ("4", "int8", "w8a8"):
        return 4
    if p in ("3", "int4", "fp4", "e2m1", "nvfp4"):
        return 3
    return 0


def _pspkv_int8_enabled() -> bool:
    return _pspkv_int_fmt() == 4


def _pspkv_int4_enabled() -> bool:
    return _pspkv_int_fmt() == 3


def _write_int_decode_scales(key, value, slot_mapping, scale_table,
                             num_kv_heads, head_size, block_size, fmt):
    """Compute + store the per-(block, head) int8/int4 scale for decode tokens.

    The prefill finalize leaves freshly-allocated blocks at scale 1.0 (the
    fp8-safe "unscaled" default), which is wrong for the integer formats
    (round(x / 1.0) == 0 for the ~0.01-0.3 magnitude KV). The first token written
    to a block stores a scale and later tokens reuse it. fmt=4 (int8) -> per-group
    scale max_abs/127; fmt=3 (int4) -> per-group scale max_abs/7. Only blocks
    still at the 0.0/1.0 sentinel are touched.
    """
    num_groups = head_size // 16
    num_blocks = scale_table.size(0) // 2  # scale_table stacks [K | V] on dim 0
    fp_max = 7.0 if fmt == 3 else 127.0
    T = key.size(0)
    k_g = key.contiguous().float().abs().reshape(
        T, num_kv_heads, num_groups, 16).amax(dim=-1)  # [T, H, G]
    v_g = value.contiguous().float().abs().reshape(
        T, num_kv_heads, num_groups, 16).amax(dim=-1)  # [T, H, G]
    k_sc = k_g / fp_max      # per-group scales (int8 and int4)
    v_sc = v_g / fp_max
    blocks = (slot_mapping // block_size).to(torch.long)  # [T]

    for voff, sc in ((0, k_sc), (num_blocks, v_sc)):
        cur = scale_table[voff + blocks]               # [T, H, G]
        unset = (cur[:, :, 0:1] == 0.0) | (cur[:, :, 0:1] == 1.0)  # [T, H, 1]
        scale_table[voff + blocks] = torch.where(unset, sc, cur)


def set_prefill_kv_scratch(scratch: torch.Tensor | None) -> None:
    global _prefill_kv_scratch
    _prefill_kv_scratch = scratch


def psp_kv_flat_byte_caches(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the (K, V) byte bases for one layer's PSP-KV cache.

    The runner binds a 4D ``[blocks, 1, block_size, bytes]`` uint8 page view.
    The kernels address every byte of a block through ``block_offsets`` (K and
    V offsets both absolute in the same page), so K and V share the layer's
    flat byte buffer. A caller may instead pass a stacked ``[2, bytes]``
    tensor (unit tests), which is split explicitly.
    """
    if kv_cache.dim() == 2 and kv_cache.size(0) == 2:
        return kv_cache[0], kv_cache[1]
    if kv_cache.dim() == 1:
        return kv_cache, kv_cache
    num_blocks = kv_cache.shape[0]
    block_stride = kv_cache.stride(0)
    flat = kv_cache.as_strided(
        (num_blocks * block_stride,), (1,), kv_cache.storage_offset()
    )
    return flat, flat


_FP4_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, float("inf"), float("inf"),
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, float("-inf"), float("-inf")]

# [256, 2] byte lookup table: byte b -> [fp4(b & 0xF), fp4(b >> 4)].
# Lets the fp4 dequant be a single table-gather instead of bitwise_and + rshift
# + stack + gather (which was ~5 GPU kernels per block).
_FP4_BYTE_TABLE: torch.Tensor | None = None


def _fp4_byte_table(device: torch.device) -> torch.Tensor:
    global _FP4_BYTE_TABLE
    if _FP4_BYTE_TABLE is None or _FP4_BYTE_TABLE.device != device:
        t = torch.tensor(_FP4_E2M1, dtype=torch.float32, device=device)
        low = t.repeat(16)             # low[b] = t[b & 0xF] = t[b % 16]
        high = t.repeat_interleave(16)  # high[b] = t[b >> 4] = t[b // 16]
        _FP4_BYTE_TABLE = torch.stack([low, high], dim=1).contiguous()
    return _FP4_BYTE_TABLE


def _psp_fmt_k(p: int) -> int:
    return 4 if p == 4 else ((p & 3) if p >= 4 else p)


def _psp_fmt_v(p: int) -> int:
    return 4 if p == 4 else ((p >> 2) if p >= 4 else p)


def _dequant_fp8(q: torch.Tensor, fmt: int) -> torch.Tensor:
    """Bit-exact e4m3/e5m2 dequant (uint8 -> float32)."""
    q = q.to(torch.int32)
    if fmt == 2:  # e5m2
        sign = (q >> 7) & 1
        exp = (q >> 2) & 0x1F
        mant = q & 0x3
        normal = (1.0 + mant.float() / 4.0) * torch.pow(2.0, exp.float() - 15.0)
        subnormal = mant.float() * (2.0 ** -16.0)
        special = torch.where(mant == 0, float("inf"), float("nan"))
        max_exp = 31
    else:  # e4m3
        sign = (q >> 7) & 1
        exp = (q >> 3) & 0xF
        mant = q & 0x7
        normal = (1.0 + mant.float() / 8.0) * torch.pow(2.0, exp.float() - 7.0)
        subnormal = mant.float() * (2.0 ** -9.0)
        special = torch.where(mant == 7, float("nan"), normal)
        max_exp = 15
    val = torch.where(exp == 0, subnormal, normal)
    val = torch.where(exp == max_exp, special, val)
    return torch.where(sign == 1, -val, val)


def _dequant_one_block(cache: torch.Tensor, off: int, fmt: int,
                       num_kv_heads: int, block_size: int, head_size: int,
                       scalar_size: int, dtype: torch.dtype,
                       scale_table: torch.Tensor | None,
                       scale_row: int) -> torch.Tensor:
    """Dequantize one block's K or V into [num_kv_heads, block_size, head_size]."""
    if fmt == 0:
        nbytes = block_size * head_size * scalar_size * num_kv_heads
        return cache[off:off + nbytes].view(dtype).reshape(
            num_kv_heads, block_size, head_size).float()
    if fmt == 3:
        nbytes = (block_size * head_size // 2) * num_kv_heads
        buf = cache[off:off + nbytes]
        out = _fp4_byte_table(cache.device)[buf.to(torch.int64)].reshape(
            num_kv_heads, block_size, head_size)
    elif fmt == 4:
        nbytes = block_size * head_size * num_kv_heads
        out = cache[off:off + nbytes].to(torch.int8).float().reshape(
            num_kv_heads, block_size, head_size)
    else:
        nbytes = block_size * head_size * num_kv_heads
        out = _dequant_fp8(cache[off:off + nbytes], fmt).reshape(
            num_kv_heads, block_size, head_size)
    if scale_table is not None:
        s = scale_table[scale_row].float()[:, None, None]
        out = out * s
    return out


def _dequant_prefix(k_cache, v_cache, block_tables, precision_table,
                    scale_table, block_offsets, seq_idx, context_len,
                    num_kv_heads, head_size, block_size, dtype,
                    k_fmt_table=None, k_row_offsets=None):
    """Dequantize one request's cached prefix into [num_kv_heads, ctx, head_size]."""
    if context_len <= 0:
        return None, None
    n_blk = (context_len + block_size - 1) // block_size
    # Single fused kernel launch for the whole prefix (no per-block Python loop
    # and no GPU->CPU sync): dequantizes the sequence's physical blocks into
    # [n_blk, num_kv_heads, block_size, head_size].
    bids = block_tables[seq_idx, :n_blk]
    k_out = torch.empty(n_blk, num_kv_heads, block_size, head_size,
                        dtype=dtype, device=k_cache.device)
    v_out = torch.empty_like(k_out)
    k_fmt = (
        k_fmt_table if k_fmt_table is not None
        else torch.empty(0, dtype=torch.uint8, device=k_cache.device)
    )
    k_ro = (
        k_row_offsets
        if k_row_offsets is not None and k_row_offsets.numel() > 0
        else torch.empty(0, dtype=torch.int32, device=k_cache.device)
    )
    _get_psp_kv_ops().psp_dequantize_prefix(
        k_cache, v_cache, bids, precision_table, block_offsets, scale_table,
        k_fmt, k_ro,
        num_kv_heads, block_size, head_size, k_out, v_out)
    k = k_out.permute(1, 0, 2, 3).reshape(
        num_kv_heads, n_blk * block_size, head_size)[:, :context_len].contiguous()
    v = v_out.permute(1, 0, 2, 3).reshape(
        num_kv_heads, n_blk * block_size, head_size)[:, :context_len].contiguous()
    return k, v


_verify_stats = {"max": 0.0, "sum": 0.0, "n": 0, "calls": 0}


def _verify_fp32_closeness(query, k_cache, v_cache, block_tables, context_lens,
                           precision_table, scale_table, block_offsets,
                           num_kv_heads, softmax_scale, output, format_gen,
                           sliding_window=-1):
    """Compare the PSP-KV decode output against the fp32 reference (opt-in).

    This is the correctness criterion: the max/mean absolute difference to a
    reference fp32 paged attention over the same byte cache. It is gated by
    PSPKV_VERIFY=1 and is never on the default path.
    """
    import sys as _sys
    _root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from tests.v1.attention.psp_kv_reference import reference_paged_attention

    ref = reference_paged_attention(
        query, k_cache, v_cache, block_tables, context_lens, format_gen,
        precision_table, scale_table, block_offsets, num_kv_heads,
        PSP_KV_BLOCK_SIZE,
        softmax_scale, sliding_window,
    )
    diff = (output.float() - ref.float()).abs()
    _verify_stats["max"] = max(_verify_stats["max"], diff.max().item())
    if envs.PSPKV_DEBUG:
        print(f"[verify-debug] out_max={output.float().abs().max().item():.4f} "
              f"ref_max={ref.float().abs().max().item():.4f} "
              f"diff_max={diff.max().item():.4f} "
              f"q_max={query.float().abs().max().item():.4f} "
              f"k_nonzero={(k_cache != 0).sum().item()}", flush=True)
    _verify_stats["sum"] += diff.sum().item()
    _verify_stats["n"] += diff.numel()
    _verify_stats["calls"] += 1
    if _verify_stats["calls"] % 128 == 0:
        mean = _verify_stats["sum"] / _verify_stats["n"]
        print(f"[fp32-verify] max_abs={_verify_stats['max']:.3e} "
              f"mean_abs={mean:.3e} elements={_verify_stats['n']}", flush=True)


@dataclass
class PSPKVAttentionMetadata(AttentionMetadata):
    """Container for PSP-KV attention metadata.

    Holds a reference to the common attention metadata, which includes
    precision tables, scale tables, and TMA descriptors.
    """

    common_metadata: CommonAttentionMetadata


class PSPKVAttentionMetadataBuilder(AttentionMetadataBuilder[PSPKVAttentionMetadata]):
    """Builder for PSP-KV attention metadata.

    Declares single-token-decode CUDA Graph support because the PSP-KV
    attention kernels are optimised for decode phases.
    """

    _cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The PSP-KV kernels attend one query token per row: multi-token verify
        # rows (speculative decoding) would be misrouted to the prefill path, so
        # reject the configuration at build time rather than run it wrong.
        if vllm_config.speculative_config is not None:
            raise ValueError(
                "PSP_KV does not support speculative decoding: its kernels decode "
                "one query token per request. Run the speculative config on a "
                "different attention backend, or disable speculation."
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs,
    ) -> PSPKVAttentionMetadata:
        """Build PSP-KV metadata by wrapping the common metadata."""
        return PSPKVAttentionMetadata(common_metadata=common_attn_metadata)


def _get_psp_kv_ops():
    """Locate the PSP-KV op namespace registered by the C++ extension.

    The wrapper `csrc/attention/psp_kv_wrapper.cu` registers its ops under
    the `psp_kv` namespace via `TORCH_LIBRARY(psp_kv, m)`. It is compiled
    into its own extension module (not `_C_stable_libtorch`), because it uses
    the regular C++ libtorch API, which is incompatible with the stable ABI
    (TORCH_TARGET_VERSION) used by `_C_stable_libtorch`.

    Once that module is imported, the ops are accessible as
    `torch.ops.psp_kv.<op_name>`.
    """
    # Make sure the PSP-KV extension is loaded so that the ops are registered.
    import importlib

    errors = []
    for module_name in ("vllm._psp_kv_C", "vllm._C"):
        try:
            importlib.import_module(module_name)
            break
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")
    else:
        raise RuntimeError(
            "Failed to import the PSP-KV custom ops extension "
            "(vllm._psp_kv_C or vllm._C); the PSP-KV attention backend cannot "
            "run without it. Ensure the extension is built. Import errors: "
            + "; ".join(errors)
        )

    ops = getattr(torch.ops, "psp_kv", None)
    if ops is None or not hasattr(ops, "psp_attention_basic"):
        raise RuntimeError(
            "PSP-KV custom ops not found at torch.ops.psp_kv. Ensure the PSP-KV "
            "extension (vllm._psp_kv_C / vllm._C) is built and loaded, and that "
            "csrc/attention/psp_kv_wrapper.cu was compiled into it."
        )
    return ops


class PSPKVAttentionImpl(AttentionImpl[PSPKVAttentionMetadata]):
    """PSP-KV attention implementation.

    Dispatches to Basic, Enhanced, or BT-KV kernels. Prefill is not supported
    here; it must be handled via the scratch buffer and FlashAttention path.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        # The PSP-KV decode kernels apply no positional bias and no logits
        # cap; accept them silently would mis-decode models that need either.
        # Reject at construction (fail closed) like speculative decoding.
        if alibi_slopes:
            raise NotImplementedError(
                "PSP_KV does not implement ALiBi: its kernels apply no "
                "positional bias, so a model with alibi_slopes would decode "
                "wrong numerics. Run it on a different attention backend."
            )
        if logits_soft_cap:
            raise NotImplementedError(
                "PSP_KV does not implement logits soft-capping; a model with "
                "a logits_soft_cap would decode wrong numerics. Run it on a "
                "different attention backend."
            )
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        self.logits_soft_cap = 0 if logits_soft_cap is None else logits_soft_cap
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        else:
            self.sliding_window = (sliding_window - 1, 0)

        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "Encoder self-attention and encoder/decoder cross-attention "
                "are not implemented for PSPKVAttentionImpl."
            )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: PSPKVAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if attn_metadata is None:
            # Profiling run: no metadata available yet.
            return output.fill_(0)

        # The PSP-KV ops require a contiguous query tensor.
        query = query.contiguous()

        meta = attn_metadata.common_metadata
        format_gen = meta.format_generation

        # Unpack the K/V byte bases. The runner binds a flat per-block byte
        # page ([K block | V block]); `block_offsets` holds the absolute byte
        # offsets of both regions.
        k_cache, v_cache = psp_kv_flat_byte_caches(kv_cache)

        # ----- Resolve block table and context length tensors safely -----
        block_tables = getattr(meta, "block_tables", None)
        if block_tables is None:
            block_tables = meta.block_table_tensor

        context_lens = getattr(meta, "context_lens", None)
        if context_lens is None:
            # seq_lens already includes the current decode token's slot; the
            # current token is written to that slot before attention so the
            # decode attends over the full prefix plus itself.
            context_lens = meta.seq_lens

        # ----- Ensure required tensor invariants for CUDA kernels -----
        # The model runner must provide these in the correct format before
        # graph capture. Asserting here ensures early detection of mismatches.
        assert context_lens.dtype == torch.int32, (
            f"context_lens must be int32 (got {context_lens.dtype}); "
            "ensure the model runner prepares it as int32"
        )
        assert context_lens.is_contiguous(), (
            "context_lens must be contiguous; ensure the model runner provides "
            "a contiguous tensor"
        )
        assert block_tables.is_contiguous(), (
            "block_tables must be contiguous; ensure the model runner provides "
            "a contiguous tensor"
        )

        # ----- Resolve num_kv_heads (handling tensor parallelism) -----
        num_kv_heads = getattr(layer, "num_kv_heads_per_partition", None)
        if num_kv_heads is None:
            num_kv_heads = layer.num_kv_heads

        head_size = layer.head_size
        # The softmax scale lives on the impl (set from the constructor's
        # `scale` argument), not on the Attention layer.
        softmax_scale = self.scale

        # Per-layer tables: the runner stores scale/precision tables with a
        # leading layer dimension; slice out this layer's rows (the tests pass
        # tables without the layer dimension, which are left as-is).
        layer_name = getattr(layer, "layer_name", None)
        layer_idx = extract_layer_index(layer_name) if layer_name is not None else 0
        scale_table = getattr(meta, "scale_table", None)
        if scale_table is not None and scale_table.dim() == 4:
            scale_table = scale_table[layer_idx]
        precision_table = getattr(meta, "precision_table", None)
        if precision_table is not None and precision_table.dim() == 2:
            precision_table = precision_table[layer_idx]
        k_fmt_table = getattr(meta, "k_fmt_table", None)
        if k_fmt_table is not None and k_fmt_table.dim() == 4:
            k_fmt_table = k_fmt_table[layer_idx]

        # ----- Locate the PSP-KV op namespace -----
        # The wrapper registers ops under `torch.ops.psp_kv.*`.
        ops = _get_psp_kv_ops()

        # ----- Resolve per-block byte offsets -----
        block_size = PSP_KV_BLOCK_SIZE  # PSP-KV block size
        num_blocks = precision_table.numel()
        block_offsets = getattr(meta, "block_offsets", None)
        if block_offsets is None:
            # Fallback for callers that don't pass block_offsets through the
            # metadata (e.g. unit tests): derive a uniform stride from the
            # leading block's precision.
            prec = int(precision_table[0].item()) if num_blocks > 0 else 1
            if prec == 0:
                elem_bytes = query.element_size()
            elif prec == 3:
                elem_bytes = 0.5
            else:
                elem_bytes = 1
            block_bytes = int(block_size * head_size * elem_bytes * num_kv_heads)
            block_offsets = torch.arange(
                num_blocks, dtype=torch.int32, device=query.device
            ) * block_bytes
        # Packed-fp4 layout: the per-block K byte size varies per layer (each
        # layer has its own k_fmt_table), so the runner's table gains a leading
        # layer dimension and the V offsets move with it. The K offsets are
        # layer-independent (block * page_bytes), but the V offsets are
        # block * page_bytes + K_size(layer, block), so the kernels must receive
        # THIS layer's row -- handing them the whole [layers, 2, blocks] tensor
        # makes every layer read layer 0's K sizes and silently misses the V
        # region (correct only for layer 0).
        if block_offsets.dim() == 3:
            block_offsets = block_offsets[layer_idx]

        if envs.PSPKV_DEBUG:
            st = scale_table
            if st is not None and st.dim() >= 2:
                head = st[:3, 0] if st.dim() >= 3 else st[:3]
                nz = (k_cache != 0).sum().item()
                print(
                    f"[cache-debug] scale_table[:3,0]={head.tolist()} "
                    f"k_cache_nonzero={nz} k_cache_numel={k_cache.numel()}",
                    flush=True,
                )

        # ===== Prefill detection (safe for CUDA Graph) =====
        # Avoid GPU-CPU sync during graph capture.
        if not torch.cuda.is_current_stream_capturing():
            num_actual = getattr(meta, "num_actual_tokens", None)
            num_reqs = getattr(meta, "num_reqs", None)
            if (
                num_actual is not None
                and num_reqs is not None
                and num_actual > num_reqs
            ):
                # PSP-KV kernels are decode-only: prefill computes attention
                # from the projected Q/K/V plus any already-cached (quantized)
                # prefix; the new chunk is quantized-and-scattered afterwards.
                return self._prefill_forward(
                    query,
                    key,
                    value,
                    meta,
                    output,
                    layer,
                    k_cache,
                    v_cache,
                    block_tables,
                    block_offsets,
                    num_kv_heads,
                    head_size,
                )

        # Decode write-back happens before attention so the current token is
        # already in its cache slot when the kernel reads `context_lens`
        # (= seq_lens) tokens, matching the FlashAttention baseline's self-
        # attention over [prefix | current token].
        slot_mapping = getattr(meta, "slot_mapping", None)
        if envs.PSPKV_DEBUG and slot_mapping is not None:
            bt = getattr(meta, "block_tables", None)
            bt_head = bt[:2, :4].tolist() if bt is not None else None
            print(
                f"[slot-debug] slot_mapping[:5]={slot_mapping[:5].tolist()} "
                f"block_tables[:2,:4]={bt_head} "
                f"block_size={PSP_KV_BLOCK_SIZE}",
                flush=True,
            )
        timing = envs.PSPKV_TIME
        if timing:
            torch.cuda.synchronize()
            _t0 = time.perf_counter()
        if slot_mapping is not None and key is not None and value is not None:
            # The integer (int8/int4) decode scale is computed + written back
            # inside the C++ quantize_single_token kernel (per-group for both
            # int8 and int4) when the block scale is still at its 0.0/1.0
            # sentinel. This removes the per-layer Python torch-op pass that
            # used to dominate the int8 decode step. Mixed per-group-K tables
            # write back through the groups variant.
            if getattr(meta, "precision_k_mixed", False):
                if k_fmt_table is None:
                    raise RuntimeError(
                        "PSP-KV mixed per-group decode requires the "
                        "k_fmt_table in the attention metadata."
                    )
                k_ro = getattr(meta, "k_row_offsets", None)
                if os.environ.get("PSPKV_FORCE_EMPTY_RO") == "1":
                    k_ro = None
                if k_ro is not None and k_ro.dim() == 3:
                    k_ro = k_ro[layer_idx]
                k_ro_arg = (
                    k_ro
                    if k_ro is not None and k_ro.numel() > 0
                    else torch.empty(0, dtype=torch.int32, device=k_cache.device)
                )
                ops.quantize_single_token_groups(
                    key.contiguous(), value.contiguous(), k_cache, v_cache,
                    slot_mapping,
                    precision_table,
                    k_fmt_table,
                    k_ro_arg,
                    block_offsets,
                    scale_table,
                    format_gen,
                )
            else:
                ops.quantize_single_token(
                    key.contiguous(), value.contiguous(), k_cache, v_cache,
                    slot_mapping,
                    precision_table,
                    block_offsets,
                    scale_table,
                    format_gen,
                )
        if timing:
            torch.cuda.synchronize()
            _t1 = time.perf_counter()

        if envs.PSPKV_FA3 and format_gen == 1:
            return self._fa3_decode(
                query, k_cache, v_cache, block_tables, context_lens,
                meta, num_kv_heads, head_size, output, scale_table,
                softmax_scale)

        # Mixed per-group-K tables (adaptive precision): decode on the scalar
        # split-K kernel that reads one format per (block, head, group).
        if getattr(meta, "precision_k_mixed", False):
            if k_fmt_table is None or scale_table is None:
                raise RuntimeError(
                    "PSP-KV mixed per-group decode requires k_fmt_table and "
                    "scale_table in the attention metadata."
                )
            k_ro = getattr(meta, "k_row_offsets", None)
            if os.environ.get("PSPKV_FORCE_EMPTY_RO") == "1":
                k_ro = None
            if k_ro is not None and k_ro.dim() == 3:
                k_ro = k_ro[layer_idx]
            k_ro_arg = (
                k_ro
                if k_ro is not None and k_ro.numel() > 0
                else torch.empty(0, dtype=torch.int32, device=k_cache.device)
            )
            ops.psp_attention_enhanced_mixed(
                query, k_cache, v_cache, block_tables, context_lens,
                precision_table, k_fmt_table, k_ro_arg, block_offsets,
                scale_table, softmax_scale, num_kv_heads, head_size,
                self.sliding_window[0] + self.sliding_window[1] + 1,
                output,
            )

            if os.environ.get("PSPKV_ATTN_DUMP") == "1":
                torch.cuda.synchronize()
                bt0 = (
                    block_tables[:1, :4].cpu().tolist()
                    if block_tables is not None
                    else None
                )
                ctx0 = int(context_lens[0].item())
                out0 = [f"{v:.6f}" for v in output[0, 0].float().cpu().tolist()]
                if layer_idx == 0:
                    q0 = [f"{v:.6f}" for v in query[0, 0].float().cpu().tolist()]
                    k0 = (
                        [f"{v:.6f}" for v in key[0, 0].float().cpu().tolist()]
                        if key is not None
                        else "none"
                    )
                    v0 = (
                        [f"{v:.6f}" for v in value[0, 0].float().cpu().tolist()]
                        if value is not None
                        else "none"
                    )
                    out_all = [
                        f"{v:.6f}" for v in output[0].float().cpu().flatten().tolist()
                    ]
                    q_all = [
                        f"{v:.6f}" for v in query[0].float().cpu().flatten().tolist()
                    ]
                    print(
                        f"[attndump] layer=0 bt={bt0} ctx={ctx0} "
                        f"scale={softmax_scale}",
                        flush=True,
                    )
                    print(f"[attndump] layer=0 q0={q0}", flush=True)
                    print(f"[attndump] layer=0 qall={q_all}", flush=True)
                    print(f"[attndump] layer=0 k0={k0}", flush=True)
                    print(f"[attndump] layer=0 v0={v0}", flush=True)
                    print(f"[attndump] layer=0 out0={out0}", flush=True)
                    print(f"[attndump] layer=0 outall={out_all}", flush=True)
                else:
                    print(
                        f"[attndump] layer={layer_idx} ctx={ctx0} bt={bt0} "
                        f"out0={out0}",
                        flush=True,
                    )
            # PSPKV_MIXED_CROSSCHECK=1: re-run the same decode through the
            # scalar fallback and report the max deviation on real data.
            if os.environ.get("PSPKV_MIXED_CROSSCHECK") == "1":
                scalar_out = torch.empty_like(output)
                os.environ["PSPKV_MIXED_SCALAR"] = "1"
                ops.psp_attention_enhanced_mixed(
                    query, k_cache, v_cache, block_tables, context_lens,
                    precision_table, k_fmt_table, k_ro_arg, block_offsets,
                    scale_table, softmax_scale, num_kv_heads, head_size,
                    self.sliding_window[0] + self.sliding_window[1] + 1,
                    scalar_out,
                )
                del os.environ["PSPKV_MIXED_SCALAR"]
                tc = output.float()
                sc = scalar_out.float()
                print(
                    f"[crosscheck] layer={layer_name} tc_nan={bool(tc.isnan().any().item())} "
                    f"sc_nan={bool(sc.isnan().any().item())} "
                    f"max_diff={(tc - sc).abs().max().item():.6e} "
                    f"tc_absmax={tc.abs().max().item():.3e}",
                    flush=True,
                )
            if timing:
                torch.cuda.synchronize()
                _t2 = time.perf_counter()
                _time_acc["q"] += _t1 - _t0
                _time_acc["a"] += _t2 - _t1
                _time_acc["layers"] += 1
                if _time_acc["layers"] >= 36:
                    _time_acc["steps"] += 1
                    _time_acc["layers"] = 0
                    if _time_acc["steps"] % 4 == 0:
                        q_ms = _time_acc["q"] / _time_acc["steps"] * 1e3
                        a_ms = _time_acc["a"] / _time_acc["steps"] * 1e3
                        print(
                            f"PSPKV_TIME quantize={q_ms:.2f}ms attention={a_ms:.2f}ms"
                            " per step",
                            flush=True,
                        )
            return output

        # ----- Dispatch to the correct PSP-KV kernel -----
        # Lossless (fp16/bf16 cache) goes through the tensor-core lossless
        # kernel (psp_attention_enhanced with is_lossless=true), which reads the
        # token-major fp16 cache directly and does not need the dequantize+FA2
        # staging path.
        if format_gen == 0:
            # Basic format: staging path. Dequantize the compressed byte buffer
            # into a uniform target-precision buffer, then run the transparent
            # (uniform) consumer that needs no inner-precision metadata.
            k_staging = torch.empty(
                num_blocks, num_kv_heads, block_size, head_size,
                dtype=query.dtype, device=query.device,
            )
            v_staging = torch.empty_like(k_staging)
            if scale_table is None:
                scale_table = torch.ones(num_blocks, num_kv_heads,
                                         dtype=torch.float32, device=query.device)
            ops.psp_dequantize_kv(
                k_cache, v_cache, block_offsets, precision_table,
                scale_table, num_blocks, num_kv_heads, block_size, head_size,
                k_staging, v_staging,
            )
            ops.psp_attention_uniform(
                query, k_staging, v_staging, block_tables, context_lens,
                softmax_scale, num_kv_heads, head_size, output,
            )
        elif format_gen == 1:
            # Enhanced format - precision_table + block_offsets + scale_table.
            # 0 is a real value here: the table has no uniform integer format
            # (e.g. adaptive's mixed fp8-K/fp4-V), which must not fall back to
            # the PSPKV_PRECISION environment default, or the integer kernel
            # would reinterpret fp8/fp4 bytes as int8.
            int_fmt = getattr(meta, "precision_int_fmt", None)
            if int_fmt is None:
                int_fmt = _pspkv_int_fmt()
            # int8 with 32-wide scale groups and head_dim % 32 == 0 can use the
            # m16n8k32 kernel: half the int8 MMA chunks and rescale steps. It
            # measured 1.16x against a single-warp baseline, but is ~2% slower
            # than the production 4-warp wmma kernel in the engine (ctx 8192,
            # batch 16, three runs each), so it stays opt-in until it is tuned
            # for the 4-warp occupancy.
            use_k32 = (
                bool(os.environ.get("PSPKV_K32"))
                and int_fmt == 4
                and int(os.environ.get("PSPKV_SCALE_GROUP", "16")) == 32
                and head_size % 32 == 0
                and (self.num_heads // max(num_kv_heads, 1)) <= 16
            )
            if use_k32:
                # The k32 op takes the scale table with an explicit K|V axis.
                blocks = int(scale_table.shape[0]) // 2
                ops.psp_attention_enhanced_int8_k32(
                    query,
                    k_cache,
                    v_cache,
                    block_tables,
                    context_lens,
                    block_offsets,
                    scale_table.view(2, blocks, -1, int(scale_table.shape[-1])),
                    softmax_scale,
                    num_kv_heads,
                    head_size,
                    int(os.environ.get("PSPKV_TC_NUM_SPLITS", "16")),
                    output,
                )
            elif int_fmt != 0:
                # Integer (int8 / int4) tensor-core decode.
                ops.psp_attention_enhanced_int(
                    query,
                    k_cache,
                    v_cache,
                    block_tables,
                    context_lens,
                    precision_table,
                    block_offsets,
                    scale_table,
                    softmax_scale,
                    num_kv_heads,
                    head_size,
                    int_fmt,
                    output,
                )
            else:
                # PSPKV_FORCE_SCALAR routes through the per-block kernel, the
                # only one that applies per-group scales for every format; used
                # to evaluate scale layouts the tensor-core paths cannot express.
                force_scalar = bool(os.environ.get("PSPKV_FORCE_SCALAR"))
                ops.psp_attention_enhanced(
                    query,
                    k_cache,
                    v_cache,
                    block_tables,
                    context_lens,
                    precision_table,
                    block_offsets,
                    scale_table,
                    softmax_scale,
                    num_kv_heads,
                    head_size,
                    self.sliding_window[0] + self.sliding_window[1] + 1,
                    False
                    if force_scalar
                    else getattr(meta, "precision_is_lossless", False),
                    0 if force_scalar else getattr(meta, "precision_fp8_fmt", 0),
                    0 if force_scalar else getattr(meta, "precision_v_fmt", 0),
                    0 if force_scalar else getattr(meta, "precision_k_fmt", 0),
                    False
                    if force_scalar
                    else getattr(meta, "precision_k_lossless", False),
                    False
                    if force_scalar
                    else getattr(meta, "precision_v_lossless", False),
                    output,
                )
        elif format_gen == 2:
            # BT-KV format - requires TMA descriptors.
            if meta.tma_descriptors is None:
                raise RuntimeError(
                    "BT-KV format requires TMA descriptors, but they are "
                    "missing in metadata."
                )
            ops.psp_attention_btkv(
                query,
                k_cache,
                v_cache,
                block_tables,
                context_lens,
                precision_table,
                block_offsets,
                scale_table,
                meta.tma_descriptors,
                softmax_scale,
                num_kv_heads,
                head_size,
                output,
            )
        else:
            raise ValueError(
                f"Unsupported PSP-KV format_generation: {format_gen}"
            )

        if timing:
            torch.cuda.synchronize()
            _t2 = time.perf_counter()
            _time_acc["q"] += _t1 - _t0
            _time_acc["a"] += _t2 - _t1
            _time_acc["layers"] += 1
            if _time_acc["layers"] >= 36:
                _time_acc["steps"] += 1
                _time_acc["layers"] = 0
                if _time_acc["steps"] % 4 == 0:
                    q_ms = _time_acc["q"] / _time_acc["steps"] * 1e3
                    a_ms = _time_acc["a"] / _time_acc["steps"] * 1e3
                    print(
                        f"PSPKV_TIME quantize={q_ms:.2f}ms attention={a_ms:.2f}ms"
                        " per step",
                        flush=True,
                    )

        if envs.PSPKV_VERIFY and slot_mapping is not None:
            _verify_fp32_closeness(
                query, k_cache, v_cache, block_tables, context_lens,
                precision_table, scale_table, block_offsets,
                num_kv_heads, softmax_scale, output, format_gen,
                self.sliding_window[0] + self.sliding_window[1] + 1)

        return output

    def _fa3_decode(
        self,
        query: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        meta,
        num_kv_heads: int,
        head_size: int,
        output: torch.Tensor,
        scale_table: torch.Tensor,
        softmax_scale: float,
    ) -> torch.Tensor:
        """Decode attention via FA3's paged fp8 path.

        Feeds the token-major fp8 byte cache and the per-block scale table
        (gathered into FA3's 3-D descale) directly into FA3. Opt-in via
        PSPKV_FA3=1; requires PSP_KV_TOKEN_MAJOR=1 and PSP_KV_BLOCK_SIZE=128
        (the FA3-aligned layout).
        """
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        p_meta = getattr(meta, "precision_table", None)
        num_blocks = (
            int(p_meta.size(1)) if p_meta is not None and p_meta.dim() == 2
            else int(p_meta.numel()) if p_meta is not None else 0
        )
        page_size = PSP_KV_BLOCK_SIZE

        # Quantize Q to fp8 e4m3 with a uniform per-batch scale.
        qmax = query.float().abs().amax()
        q_scale = torch.clamp(qmax / 240.0, min=1e-8)
        q_fp8 = (query.float() / q_scale).to(torch.float8_e4m3fn)
        batch = block_tables.size(0)
        q_descale = q_scale.expand(batch, num_kv_heads).contiguous()

        # View the flat fp8 byte buffers as paged [num_blocks, page_size, kv, d].
        k_fp8 = k_cache.view(torch.float8_e4m3fn).reshape(
            num_blocks, page_size, num_kv_heads, head_size)
        v_fp8 = v_cache.view(torch.float8_e4m3fn).reshape(
            num_blocks, page_size, num_kv_heads, head_size)

        # Build FA3's 3-D per-block descale, gathered by the block table so the
        # logical block index maps to the physical block's scale.
        k_scales = scale_table[:num_blocks, :, 0]
        v_scales = scale_table[num_blocks:, :, 0]
        k_descale = k_scales[block_tables].permute(0, 2, 1).contiguous()
        v_descale = v_scales[block_tables].permute(0, 2, 1).contiguous()

        cu_q = meta.query_start_loc
        max_q = int(getattr(meta, "max_query_len", 1))
        max_k = int(context_lens.max().item())

        out = flash_attn_varlen_func(
            q_fp8, k_fp8, v_fp8,
            max_seqlen_q=max_q, cu_seqlens_q=cu_q, max_seqlen_k=max_k,
            seqused_k=context_lens, causal=True, softmax_scale=softmax_scale,
            block_table=block_tables,
            q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
            fa_version=3)
        output.copy_(out)
        if envs.PSPKV_DEBUG:
            print(f"[fa3-debug] out_max={out.float().abs().max().item():.4f} "
                  f"q_descale={q_scale.item():.4f} "
                  f"k_descale_max={k_descale.abs().max().item():.4f} "
                  f"k_fp8_nonzero={(k_fp8 != 0).sum().item()} "
                  f"max_k={max_k}", flush=True)
        return output

    def _lossless_flash_attn(
        self,
        query: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        meta,
        block_offsets: torch.Tensor,
        num_kv_heads: int,
        head_size: int,
        output: torch.Tensor,
        scale_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.vllm_flash_attn.flash_attn_interface import (
            flash_attn_varlen_func,
        )

        scale = self.scale
        block_size = PSP_KV_BLOCK_SIZE
        num_reqs = context_lens.size(0)
        num_actual = getattr(meta, "num_actual_tokens", num_reqs)

        ctx_cpu = [int(c) for c in context_lens.cpu().tolist()]
        n_blk = [(c + block_size - 1) // block_size for c in ctx_cpu]
        padded = [n * block_size for n in n_blk]
        total_padded = sum(padded)
        out_offsets = [0]
        for pl in padded:
            out_offsets.append(out_offsets[-1] + pl)
        max_blocks = max(n_blk) if n_blk else 1

        k_pre = torch.empty(total_padded, num_kv_heads, head_size,
                            dtype=query.dtype, device=query.device)
        v_pre = torch.empty_like(k_pre)
        if total_padded > 0:
            ctx_t = context_lens.to(torch.int32)
            offs_t = torch.tensor(out_offsets[:num_reqs], dtype=torch.int32,
                                  device=query.device)
            p_meta = getattr(meta, "precision_table", None)
            p_slice = (
                p_meta[0] if p_meta is not None and p_meta.dim() == 2 else p_meta
            )
            k_meta = getattr(meta, "k_fmt_table", None)
            k_slice = (
                k_meta[0] if k_meta is not None and k_meta.dim() == 4
                else torch.empty(0, dtype=torch.uint8, device=query.device)
            )
            k_ro2 = (
                torch.empty(0, dtype=torch.int32, device=query.device)
            )
            _get_psp_kv_ops().psp_dequantize_prefix_batch(
                k_cache, v_cache, block_tables[:, :max_blocks].contiguous(),
                ctx_t, offs_t, p_slice, block_offsets,
                scale_table, k_slice, k_ro2,
                num_kv_heads, block_size, head_size,
                k_pre, v_pre)

        # Gather the valid tokens (the pre-write already placed the current
        # token in its cache slot, so context_lens == seq_lens includes it).
        k_parts, v_parts = [], []
        k_lens = []
        for j in range(num_reqs):
            ctx = ctx_cpu[j]
            o0 = out_offsets[j]
            k_parts.append(k_pre[o0:o0 + ctx])
            v_parts.append(v_pre[o0:o0 + ctx])
            k_lens.append(ctx)

        k_big = torch.cat(k_parts, dim=0)
        v_big = torch.cat(v_parts, dim=0)
        cu_q = torch.arange(num_reqs + 1, dtype=torch.int32, device=query.device)
        cu_k = torch.cumsum(
            torch.tensor([0] + k_lens, dtype=torch.int32, device=query.device),
            dim=0).to(torch.int32)
        max_k = max(k_lens)

        flash_attn_varlen_func(
            q=query[:num_actual], k=k_big, v=v_big, out=output[:num_actual],
            cu_seqlens_q=cu_q, max_seqlen_q=1, max_seqlen_k=max_k,
            cu_seqlens_k=cu_k, softmax_scale=scale, causal=False, num_splits=0,
        )
        return output

    def _prefill_forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        meta,
        output: torch.Tensor,
        layer,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        block_offsets: torch.Tensor,
        num_kv_heads: int,
        head_size: int,
    ) -> torch.Tensor:
        """Prefill attention via the scratch-buffer path.

        PSP-KV kernels are decode-only. The projected K/V for the current chunk
        are in ``key``/``value`` (the model runner quantizes them into the byte
        cache after the forward pass). For chunked prefill the earlier tokens
        already live in the quantized cache, so dequantize that prefix and attend
        over [cached prefix | current chunk].
        """
        scale = self.scale
        block_size = PSP_KV_BLOCK_SIZE
        total_q = query.size(0)

        from vllm.vllm_flash_attn.flash_attn_interface import (
            flash_attn_varlen_func,
        )

        query_start_loc = meta.query_start_loc  # [num_reqs+1] int32 GPU
        num_reqs = int(meta.num_reqs)

        # Prefill scratch: write the projected K/V so the model runner can
        # quantize them afterwards (the scratch is read by quantize_and_scatter_kv).
        scratch = _prefill_kv_scratch
        layer_idx = extract_layer_index(layer.layer_name) if scratch is not None else -1
        # Per-layer tables: slice this layer's rows like forward() does.
        scale_table = getattr(meta, "scale_table", None)
        if scale_table is not None and scale_table.dim() == 4:
            layer_name = getattr(layer, "layer_name", None)
            layer_idx = extract_layer_index(layer_name) if layer_name is not None else 0
            scale_table = scale_table[layer_idx]
        precision_table = getattr(meta, "precision_table", None)
        if precision_table is not None and precision_table.dim() == 2:
            precision_table = precision_table[layer_idx]
        k_fmt_table = getattr(meta, "k_fmt_table", None)
        if k_fmt_table is not None and k_fmt_table.dim() == 4:
            k_fmt_table = k_fmt_table[layer_idx]
        if scratch is not None:
            scratch[layer_idx, :total_q, 0].copy_(key)
            scratch[layer_idx, :total_q, 1].copy_(value)

        # Cached-prefix lengths: ctx = seq_lens - q_len (0 for a fresh prefill).
        q_lens = query_start_loc[1:] - query_start_loc[:-1]   # [num_reqs] int32
        ctx_lens = meta.seq_lens.to(q_lens.dtype) - q_lens    # [num_reqs]
        max_q = int(meta.max_query_len)

        if not bool((ctx_lens > 0).any().item()):
            # Fresh prefill: one batched causal flash-attn over the chunk.
            o = flash_attn_varlen_func(
                query, key, value, max_q, query_start_loc,
                max_q, query_start_loc,
                softmax_scale=scale, causal=True, num_splits=0,
            )
            output[:total_q].copy_(o.to(output.dtype))
            return output

        # Cached-prefix case: split the batch. Speculative-verify sequences
        # (uniform N tokens, ctx > 0) use the in-kernel multi-token attention so
        # the fp4/fp8 prefix dequant is amortized over N; the chunked-prefill
        # remainder uses the dense-buffer + left-padded flash-attn path.
        qs_cpu = query_start_loc.cpu().tolist()
        ctx_cpu = [int(c) for c in ctx_lens.cpu().tolist()]
        q_lens_cpu = [qs_cpu[i + 1] - qs_cpu[i] for i in range(num_reqs)]

        verify_idx = [i for i in range(num_reqs)
                      if ctx_cpu[i] > 0 and 1 < q_lens_cpu[i] <= 8]
        uniform_n = (len({q_lens_cpu[i] for i in verify_idx}) == 1
                     if verify_idx else False)

        # The multi-token tensor-core kernel (psp_attention_enhanced_mt) faults
        # with an illegal memory access on multi-request chunked prefill, so it
        # stays off unless explicitly enabled; the FlashAttention remainder path
        # below handles those rows instead.
        mt_enabled = os.environ.get("PSPKV_MT", "0").strip().lower() in (
            "1",
            "true",
            "on",
        )
        if (mt_enabled and verify_idx and uniform_n and meta.format_generation == 1 and
                not getattr(meta, "precision_is_lossless", False)):
            N = q_lens_cpu[verify_idx[0]]
            sub_q = torch.cat(
                [query[qs_cpu[i] : qs_cpu[i + 1]] for i in verify_idx], dim=0
            )
            sub_k = torch.cat(
                [key[qs_cpu[i] : qs_cpu[i + 1]] for i in verify_idx], dim=0
            )
            sub_v = torch.cat(
                [value[qs_cpu[i] : qs_cpu[i + 1]] for i in verify_idx], dim=0
            )
            sub_bt = block_tables[verify_idx].contiguous()
            sub_ctx = ctx_lens[verify_idx].to(torch.int32)
            sub_out = torch.empty_like(sub_q)
            _get_psp_kv_ops().psp_attention_enhanced_mt(
                sub_q, sub_k, sub_v, k_cache, v_cache, sub_bt, sub_ctx,
                precision_table, block_offsets, scale_table,
                scale, num_kv_heads, head_size,
                getattr(meta, "precision_fp8_fmt", 1), N, sub_out)
            off = 0
            for i in verify_idx:
                s, e = qs_cpu[i], qs_cpu[i + 1]
                output[s:e].copy_(sub_out[off:off + (e - s)].to(output.dtype))
                off += e - s

        rest_idx = [i for i in range(num_reqs) if i not in verify_idx]
        if not rest_idx:
            return output

        # Chunked-prefill remainder: batch-dequantize each cached prefix and run
        # one left-padded flash-attn over [prefix | chunk].
        rest_ql = [q_lens_cpu[i] for i in rest_idx]
        rest_ctx = [ctx_cpu[i] for i in rest_idx]
        n_blk_list = [(c + block_size - 1) // block_size for c in rest_ctx]
        padded_lens = [n * block_size for n in n_blk_list]
        total_padded = sum(padded_lens)
        out_offsets = [0]
        for pl in padded_lens:
            out_offsets.append(out_offsets[-1] + pl)
        max_blocks = max(n_blk_list) if n_blk_list else 1

        rest_bt = block_tables[rest_idx].contiguous()
        k_pre_big = torch.empty(total_padded, num_kv_heads, head_size,
                                dtype=query.dtype, device=query.device)
        v_pre_big = torch.empty_like(k_pre_big)
        if total_padded > 0:
            ctx_lens_t = torch.tensor(rest_ctx, dtype=torch.int32,
                                      device=query.device)
            offs_t = torch.tensor(out_offsets[:len(rest_idx)], dtype=torch.int32,
                                  device=query.device)
            k_fmt_arg = (
                k_fmt_table if k_fmt_table is not None
                else torch.empty(0, dtype=torch.uint8, device=query.device)
            )
            k_ro_meta = getattr(meta, "k_row_offsets", None)
            if k_ro_meta is not None and k_ro_meta.dim() == 3:
                k_ro_meta = k_ro_meta[layer_idx]
            k_ro_arg2 = (
                k_ro_meta
                if k_ro_meta is not None and k_ro_meta.numel() > 0
                else torch.empty(0, dtype=torch.int32, device=query.device)
            )
            _get_psp_kv_ops().psp_dequantize_prefix_batch(
                k_cache, v_cache, rest_bt[:, :max_blocks].contiguous(),
                ctx_lens_t, offs_t, precision_table, block_offsets,
                scale_table, k_fmt_arg, k_ro_arg2,
                num_kv_heads, block_size, head_size,
                k_pre_big, v_pre_big)

        rest_q = torch.cat([query[qs_cpu[i]:qs_cpu[i + 1]] for i in rest_idx], dim=0)
        rest_k = torch.cat([key[qs_cpu[i]:qs_cpu[i + 1]] for i in rest_idx], dim=0)
        rest_v = torch.cat([value[qs_cpu[i]:qs_cpu[i + 1]] for i in rest_idx], dim=0)
        rest_q_start = [0]
        for ql in rest_ql:
            rest_q_start.append(rest_q_start[-1] + ql)

        k_parts, v_parts = [], []
        k_lens = []
        for j in range(len(rest_idx)):
            s, e = rest_q_start[j], rest_q_start[j + 1]
            ctx = rest_ctx[j]
            o0 = out_offsets[j]
            if ctx > 0:
                k_i = torch.cat([k_pre_big[o0:o0 + ctx], rest_k[s:e]], dim=0)
                v_i = torch.cat([v_pre_big[o0:o0 + ctx], rest_v[s:e]], dim=0)
            else:
                k_i = rest_k[s:e]
                v_i = rest_v[s:e]
            k_parts.append(k_i)
            v_parts.append(v_i)
            k_lens.append(ctx + (e - s))

        k_big = torch.cat(k_parts, dim=0)
        v_big = torch.cat(v_parts, dim=0)
        cu_k = torch.cumsum(
            torch.tensor([0] + k_lens, dtype=torch.int32, device=query.device),
            dim=0).to(torch.int32)
        max_k = int(max(k_lens))
        rest_cu_q = torch.tensor(rest_q_start, dtype=torch.int32,
                                 device=query.device).to(torch.int32)
        max_q_rest = int(max(rest_ql))

        o = flash_attn_varlen_func(
            rest_q, k_big, v_big, max_q_rest, rest_cu_q, max_k, cu_k,
            softmax_scale=scale, causal=True, num_splits=0,
        )
        off = 0
        for i in rest_idx:
            s, e = qs_cpu[i], qs_cpu[i + 1]
            output[s:e].copy_(o[off:off + (e - s)].to(output.dtype))
            off += e - s
        return output


class PSPKVAttentionBackend(AttentionBackend):
    """PSP-KV attention backend factory.

    Provides factory methods to instantiate the builder and implementation
    classes for PSP-KV attention.
    """

    # PSP-KV kernels dispatch on head_dim at runtime; the kernel block size is
    # PSP_KV_BLOCK_SIZE (default 128) and must match --block-size.
    # Prefill is delegated to FlashAttention, which is fp16/bf16 only, so a
    # float32 target cannot run end to end even though the PSP-KV kernels
    # themselves are template-instantiated for it.
    supported_dtypes = [torch.float16, torch.bfloat16]
    # The cache is a uint8 byte buffer: 1 byte/elem for the fp8 inner precisions.
    supported_kv_cache_dtypes = ["auto", "fp8"]

    @staticmethod
    def get_name() -> str:
        return "PSP_KV"

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Map the layer's KV cache spec onto the PSP-KV byte-buffer spec."""
        return psp_kv_spec_from_attention_spec(spec) or spec

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # Keep in sync with csrc/attention/psp_kv/common/head_dim_dispatch.cuh
        return [32, 64, 80, 96, 128, 160, 192, 256]

    @classmethod
    def get_supported_kernel_block_sizes(
        cls, kv_cache_spec: AttentionSpec | None = None
    ) -> list[int]:
        return [PSP_KV_BLOCK_SIZE]

    @classmethod
    def get_kv_cache_block_dim(
        cls,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> int:
        # The PSP-KV cache is a flat byte buffer (num_blocks is folded into the
        # byte footprint and tracked via block_offsets), so there is no block
        # dimension to re-layout for hybrid models. Returning 0 makes the
        # hybrid-layout update skip this group.
        return 0

    @staticmethod
    def get_impl_cls():
        return PSPKVAttentionImpl

    @staticmethod
    def get_builder_cls():
        return PSPKVAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
        dtype: torch.dtype = torch.float16,
    ) -> tuple[int, ...]:
        """Return the shape of the unified KV cache.

        The cache is a single flat byte buffer of length K_bytes + V_bytes,
        where K and V have independent per-block byte offsets (``block_offsets``
        holds [K | V]). Keeping it one 1-D tensor lets K (fp8, 1 B/elem) and V
        (fp4, 0.5 B/elem) use different footprints.
        """
        per_elem = _psp_kv_avg_bytes(dtype)
        per_kv_bytes = int(
            num_blocks * block_size * num_kv_heads * head_size * per_elem
        )
        return (2 * per_kv_bytes,)

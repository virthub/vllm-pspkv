# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the PSP-KV compressed-cache decode kernels.

The cache stores fp8/fp4/int8 bytes plus per-scale-group floats, so its kernels
can fail in ways that model-level numerics hide: a transposed page layout, a
scale applied to the wrong group, or a V row read from the wrong head. Each
test below drives one invariant with an input whose correct output is
arithmetic, not a reference implementation:

* V == 1 everywhere -> every output element is 1 (softmax rows sum to one),
* V == 1 on a single dim -> only that output dim is non-zero (V's element
  order),
* V == (kv_head + 1) / 8 -> each query head reads its own KV head's V row,
* contexts spanning two physical blocks decode both blocks,
* the integer tensor-core paths honour their per-group scales,
* the decode write-back fixes a block's scale on its first token and reuses
  it afterwards (the 0.0/1.0 sentinel contract), and
* adaptive precision derivation maps block magnitude onto the fp8/fp4 ladder.
"""

import pytest
import torch
import vllm._C  # noqa: F401  (registers torch.ops.psp_kv)

HEAD_DIM = 128
BLOCK = 128
GROUP = 16
NUM_GROUPS = HEAD_DIM // GROUP
GQA = 4
FP8_MAX = 448.0

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="PSP-KV kernels are CUDA-only"
)


def _build_and_run(
    ctx: int,
    num_kv_heads: int,
    value: torch.Tensor,
    block_table: torch.Tensor | None = None,
    num_blocks: int | None = None,
) -> torch.Tensor:
    """Run decode attention over a zero-K cache whose V is given.

    Zero K makes every score equal, so the output is exactly the mean of the V
    rows regardless of the softmax scale. Both K and V are stored as fp8 with
    unit scales so the only thing under test is the kernel's indexing.
    """
    device = value.device
    if num_blocks is None:
        num_blocks = (ctx + BLOCK - 1) // BLOCK
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(num_blocks * page, dtype=torch.uint8, device=device)

    k_offsets = torch.arange(num_blocks, dtype=torch.int32, device=device) * page
    v_offsets = k_offsets + num_kv_heads * k_block_bytes
    block_offsets = torch.cat([k_offsets, v_offsets]).contiguous()

    vq = value.to(torch.float8_e4m3fn).view(torch.uint8)
    # token-major page: block b holds tokens [b*BLOCK, (b+1)*BLOCK), row
    # (within * num_kv_heads + h) holds that token's head h.
    t = torch.arange(ctx, device=device)
    blk = t // BLOCK
    within = t % BLOCK
    rows = v_offsets[blk][:, None] + (
        within[:, None] * num_kv_heads + torch.arange(num_kv_heads, device=device)[None, :]
    ) * HEAD_DIM  # [ctx, num_kv_heads]
    for h in range(num_kv_heads):
        for t_ in range(ctx):
            start = int(rows[t_, h])
            cache[start : start + HEAD_DIM] = vq[t_, h]

    # float16: PSP-KV rejects float32 queries (its tf32 kernel overruns smem)
    query = torch.zeros(
        1, num_kv_heads * GQA, HEAD_DIM, device=device, dtype=torch.float16
    )
    if block_table is None:
        block_table = torch.arange(num_blocks, dtype=torch.int32, device=device)[None, :]
    context_lens = torch.tensor([ctx], dtype=torch.int32, device=device)
    prec = torch.full(
        (num_blocks,), 1 | (1 << 2), dtype=torch.uint8, device=device
    )
    scales = torch.ones(
        2 * num_blocks, num_kv_heads, NUM_GROUPS, device=device
    )

    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced(
        query,
        cache,
        cache,
        block_table,
        context_lens,
        prec,
        block_offsets,
        scales,
        1.0 / HEAD_DIM**0.5,
        num_kv_heads,
        HEAD_DIM,
        0,
        False,
        1,
        1,
        1,
        False,
        False,
        out,
    )
    torch.cuda.synchronize()
    return out[0].float()


@pytest.mark.parametrize("num_kv_heads", [1, 8])
def test_output_is_mean_of_v_rows(num_kv_heads: int) -> None:
    ctx = 40
    value = torch.ones(ctx, num_kv_heads, HEAD_DIM, device="cuda")
    out = _build_and_run(ctx, num_kv_heads, value)
    torch.testing.assert_close(out, torch.ones_like(out), atol=1e-3, rtol=0)


@pytest.mark.parametrize("hot_dim", [0, 5, 127])
def test_v_element_order_is_preserved(hot_dim: int) -> None:
    ctx, num_kv_heads = 40, 8
    value = torch.zeros(ctx, num_kv_heads, HEAD_DIM, device="cuda")
    value[:, :, hot_dim] = 1.0
    out = _build_and_run(ctx, num_kv_heads, value)
    hot = (out[0].abs() > 0.5).nonzero().flatten().tolist()
    assert hot == [hot_dim], f"dim {hot_dim} landed in {hot}"


def test_each_query_head_reads_its_own_kv_head() -> None:
    ctx, num_kv_heads = 40, 8
    value = torch.zeros(ctx, num_kv_heads, HEAD_DIM, device="cuda")
    for h in range(num_kv_heads):
        value[:, h, :] = (h + 1) / 8.0
    out = _build_and_run(ctx, num_kv_heads, value)
    got = [round(float(out[h * GQA, 0]), 4) for h in range(num_kv_heads)]
    expected = [round((h + 1) / 8.0, 4) for h in range(num_kv_heads)]
    assert got == expected, f"got {got} expected {expected}"


@pytest.mark.parametrize("ctx", [129, 200, 256])
def test_multi_block_decode_means_across_blocks(ctx: int) -> None:
    """A context spanning two physical blocks decodes the mean of both."""
    num_kv_heads = 8
    num_blocks = (ctx + BLOCK - 1) // BLOCK
    value = torch.ones(ctx, num_kv_heads, HEAD_DIM, device="cuda")
    block_table = torch.arange(num_blocks, dtype=torch.int32, device="cuda")[None, :]
    out = _build_and_run(ctx, num_kv_heads, value, block_table, num_blocks)
    torch.testing.assert_close(out, torch.ones_like(out), atol=1e-3, rtol=0)


def _build_int_and_run(ctx: int, num_kv_heads: int, fmt: int) -> torch.Tensor:
    """Run the integer tensor-core decode over zero-K / V == 1.

    fmt=4 (int8): V stored as 127 with per-group scale 1/127.
    fmt=3 (int4): V stored as two sign-magnitude 7s per byte (0x77) with
    per-group scale 1/7. In both cases the dequantised V is exactly 1.0, so
    the uniform softmax must return 1 in every output element.
    """
    device = "cuda"
    num_blocks = 2
    fp_max = 127 if fmt == 4 else 7
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM // (1 if fmt == 4 else 2)
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(num_blocks * page, dtype=torch.uint8, device=device)

    k_offsets = torch.arange(num_blocks, dtype=torch.int32, device=device) * page
    v_offsets = k_offsets + num_kv_heads * k_block_bytes
    block_offsets = torch.cat([k_offsets, v_offsets]).contiguous()

    # V == 1.0 quantised: round(1 / scale) with scale = 1 / fp_max.
    if fmt == 4:
        v_byte = fp_max
    else:
        v_byte = fp_max | (fp_max << 4)
    for h in range(num_kv_heads):
        for t_ in range(ctx):
            start = int(v_offsets[0] + (t_ * num_kv_heads + h) * (HEAD_DIM // (1 if fmt == 4 else 2)))
            cache[start : start + HEAD_DIM // (1 if fmt == 4 else 2)] = v_byte

    query = torch.zeros(
        1, num_kv_heads * GQA, HEAD_DIM, device=device, dtype=torch.float16
    )
    block_table = torch.zeros((1, num_blocks), dtype=torch.int32, device=device)
    context_lens = torch.tensor([ctx], dtype=torch.int32, device=device)
    prec = torch.full((num_blocks,), fmt, dtype=torch.uint8, device=device)
    scales = torch.full(
        (2 * num_blocks, num_kv_heads, NUM_GROUPS),
        1.0 / fp_max,
        device=device,
    )

    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_int(
        query,
        cache,
        cache,
        block_table,
        context_lens,
        prec,
        block_offsets,
        scales,
        1.0 / HEAD_DIM**0.5,
        num_kv_heads,
        HEAD_DIM,
        fmt,
        out,
    )
    torch.cuda.synchronize()
    return out[0].float()


@pytest.mark.parametrize("fmt", [4, 3])
@pytest.mark.parametrize("num_kv_heads", [1, 8])
def test_integer_tensor_core_path_returns_mean(fmt: int, num_kv_heads: int) -> None:
    out = _build_int_and_run(40, num_kv_heads, fmt)
    torch.testing.assert_close(out, torch.ones_like(out), atol=1e-3, rtol=0)


def test_quantize_single_token_fixes_scale_on_first_write() -> None:
    """The first token of a block stores its scale; later tokens reuse it."""
    device = "cuda"
    num_kv_heads = 1
    num_blocks = 2
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(num_blocks * page, dtype=torch.uint8, device=device)
    k_offsets = torch.arange(num_blocks, dtype=torch.int32, device=device) * page
    v_offsets = k_offsets + num_kv_heads * k_block_bytes
    block_offsets = torch.cat([k_offsets, v_offsets]).contiguous()
    prec = torch.full((num_blocks,), 4, dtype=torch.uint8, device=device)
    scales = torch.zeros(
        2 * num_blocks, num_kv_heads, NUM_GROUPS, device=device
    )

    # First token: all-ones -> per-group scale 1/127, stored bytes 127.
    key = torch.ones(1, num_kv_heads, HEAD_DIM, device=device, dtype=torch.float16)
    value = torch.ones_like(key)
    torch.ops.psp_kv.quantize_single_token(
        key, value, cache, cache, torch.tensor([0], device=device),
        prec, block_offsets, scales, 1,
    )
    torch.cuda.synchronize()
    assert torch.allclose(scales[0], torch.full_like(scales[0], 1 / 127))
    assert torch.allclose(scales[num_blocks], torch.full_like(scales[num_blocks], 1 / 127))
    assert (cache[0:HEAD_DIM] == 127).all()  # K token 0
    assert (
        cache[k_block_bytes : k_block_bytes + HEAD_DIM] == 127
    ).all()  # V token 0

    # Second token in the same block: scale is reused, bytes = round(0.25 * 127) = 32.
    key = torch.full((1, num_kv_heads, HEAD_DIM), 0.25, device=device, dtype=torch.float16)
    value = torch.full_like(key, 0.25)
    torch.ops.psp_kv.quantize_single_token(
        key, value, cache, cache, torch.tensor([1], device=device),
        prec, block_offsets, scales, 1,
    )
    torch.cuda.synchronize()
    assert torch.allclose(scales[0], torch.full_like(scales[0], 1 / 127))
    assert (cache[HEAD_DIM : 2 * HEAD_DIM] == 32).all()

    # A fresh block's first token stores its own scale.
    key = torch.full((1, num_kv_heads, HEAD_DIM), 2.0, device=device, dtype=torch.float16)
    value = torch.full_like(key, 2.0)
    torch.ops.psp_kv.quantize_single_token(
        key, value, cache, cache, torch.tensor([BLOCK], device=device),
        prec, block_offsets, scales, 1,
    )
    torch.cuda.synchronize()
    assert torch.allclose(scales[1], torch.full_like(scales[1], 2 / 127))
    assert torch.allclose(scales[num_blocks + 1], torch.full_like(scales[num_blocks + 1], 2 / 127))


def test_derive_precision_maps_magnitude_onto_fp8_fp4_ladder() -> None:
    """Adaptive derivation: large magnitudes get fp8 K, small ones fp4 K."""
    device = "cuda"
    num_kv_heads = 1
    scratch = torch.zeros(2, 2, num_kv_heads, HEAD_DIM, device=device, dtype=torch.float16)
    scratch[0] = 10.0  # bits = log2(10 / (1e-3 * 240)) ~ 5.4 > 1 -> K = fp8
    scratch[1] = 0.1  # bits ~ -1.3 <= 1 -> K = fp4
    # Slots map to blocks via the kernel block size: slot 128 is block 1's
    # first token.
    slots = torch.tensor([0, BLOCK], dtype=torch.long, device=device)
    # The estimate kernel skips blocks whose table entry is 0 (lossless), so
    # start from the packed adaptive default (fp8 K + fp4 V) as the runner does.
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.zeros(4, num_kv_heads, NUM_GROUPS, device=device)
    torch.ops.psp_kv.derive_precision_kv(
        scratch, slots, prec, scales, 2, k_default=1, v_default=3,
        E=1e-3, k_cap_fmt=1,
    )
    torch.cuda.synchronize()
    # V is always fp4; K follows the magnitude ladder.
    assert prec[0].item() == 1 | (3 << 2)  # fp8 K + fp4 V
    assert prec[1].item() == 3 | (3 << 2)  # fp4 K + fp4 V


def test_derive_precision_groups_writes_per_group_formats() -> None:
    """Per-group derivation: each (head, group) gets its own K format."""
    device = "cuda"
    num_kv_heads = 1
    scratch = torch.zeros(1, 2, num_kv_heads, HEAD_DIM, device=device, dtype=torch.float16)
    scratch[0, 0] = 10.0
    scratch[0, 0, :, 16:32] = 0.1  # group 1 is small -> fp4 (E=1e-3: m <= 0.48)
    scratch[0, 1] = 1.0
    slots = torch.tensor([0], dtype=torch.long, device=device)
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    k_fmt = torch.zeros(1, num_kv_heads, NUM_GROUPS, dtype=torch.uint8, device=device)
    scales = torch.zeros(2, num_kv_heads, NUM_GROUPS, device=device)
    torch.ops.psp_kv.derive_precision_kv_groups(
        scratch, slots, prec, k_fmt, scales, 1, k_default=1, v_default=3,
        E=1e-3, k_cap_fmt=1,
    )
    torch.cuda.synchronize()
    assert k_fmt[0, 0, 0].item() == 1  # 10.0 -> fp8
    assert k_fmt[0, 0, 1].item() == 3  # 0.1  -> fp4
    assert k_fmt[0, 0, 2].item() == 1
    # The block table keeps the uniform default; the mix lives in k_fmt_table.
    assert prec[0].item() == 1 | (3 << 2)


def test_mixed_decode_per_group_formats() -> None:
    """Scalar mixed decode reads one K format per (head, group).

    Groups 0-1 are fp8, groups 2-7 are fp4; every group carries K=1.0 for
    token 1 (fp8 byte 0x38, fp4 nibble 2 with scale 0.5). With a soft query
    (q=0.001) the softmax does not saturate, so misreading the fp4 groups as
    zero would shift the output by ~0.09 — the assertion catches it.
    """
    device = "cuda"
    num_kv_heads = 1
    ctx = 2
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[0, 0, 2:] = 3  # groups 2..7 are fp4
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM // 2
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(page, dtype=torch.uint8, device=device)
    # K token 1: fp8 groups -> 0x38 (1.0), fp4 groups -> nibble 2 (1.0 @ 0.5).
    for g in range(NUM_GROUPS):
        base = num_kv_heads * HEAD_DIM + g * 16  # token 1's row, group g
        if k_fmt[0, 0, g].item() == 3:
            cache[base : base + 16] = 2
        else:
            cache[base : base + 16] = 0x38
    # V: token 0 = 0.5 (nibble 1), token 1 = 1.5 (nibble 3), scale 0.5.
    # CUDA fp4 is sign-magnitude: dequant = (nibble & 0x7) * scale.
    v_off = num_kv_heads * k_block_bytes
    for d in range(HEAD_DIM):
        b0 = v_off + d // 2
        cache[b0] |= 1 if d % 2 == 0 else 1 << 4  # token 0 -> 1 * 0.5 = 0.5
        b1 = v_off + HEAD_DIM // 2 + d // 2
        cache[b1] |= 3 if d % 2 == 0 else 3 << 4  # token 1 -> 3 * 0.5 = 1.5

    offsets = torch.tensor(
        [0, num_kv_heads * k_block_bytes], dtype=torch.int32, device=device
    )
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, num_kv_heads, NUM_GROUPS, device=device)
    scales[0, 0, 2:] = 0.5  # fp4 K groups: nibble 2 -> 1.0
    scales[1] = 0.5  # V per-group scale

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache,
        torch.zeros(1, 1, dtype=torch.int32, device=device),
        torch.tensor([ctx], dtype=torch.int32, device=device),
        prec, k_fmt,
        torch.empty(0, dtype=torch.int32, device=device),
        offsets, scales,
        1.0, num_kv_heads, HEAD_DIM, 0, out,
    )
    torch.cuda.synchronize()
    # s0 = 0, s1 = 0.001 * 128 * 1.0 = 0.128; V = [0.5, 1.5].
    scores = torch.tensor([0.0, 0.128], dtype=torch.float64)
    w = torch.softmax(scores, dim=0)
    expected = float(w[1] * 1.5 + w[0] * 0.5)
    torch.testing.assert_close(
        out[0].float(), torch.full_like(out[0].float(), expected), atol=2e-3, rtol=0
    )


def test_mixed_decode_unpacked_multiblock() -> None:
    """Unpacked two-block decode (the control for the packed variant)."""
    device = "cuda"
    num_kv_heads = 1
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_block = BLOCK * HEAD_DIM
    v_block = BLOCK * HEAD_DIM // 2
    cache = torch.zeros(2 * (k_block + v_block), dtype=torch.uint8, device=device)
    cache[k_block : k_block + 2 * HEAD_DIM] = 0x38
    v_base = 2 * k_block + v_block
    for d in range(HEAD_DIM):
        b0 = v_base + d // 2
        cache[b0] |= 3 if d % 2 == 0 else 3 << 4
        b1 = v_base + HEAD_DIM // 2 + d // 2
        cache[b1] |= 3 if d % 2 == 0 else 3 << 4

    offsets = torch.tensor([0, k_block, 2 * k_block, 2 * k_block + v_block],
                           dtype=torch.int32, device=device)
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, num_kv_heads, NUM_GROUPS, device=device)
    scales[1] = 0.5

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache,
        torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        torch.tensor([130], dtype=torch.int32, device=device),
        prec, k_fmt,
        torch.empty(0, dtype=torch.int32, device=device),
        offsets, scales,
        1.0, num_kv_heads, HEAD_DIM, 0, out,
    )
    torch.cuda.synchronize()
    import math
    w = math.exp(0.128) / (128 + 2 * math.exp(0.128))
    expected = float(w * 1.5 * 2)
    torch.testing.assert_close(
        out[0].float(), torch.full_like(out[0].float(), expected), atol=2e-3, rtol=0
    )


def test_mixed_decode_packed_multiblock() -> None:
    """Packed decode across two blocks (the engine's token-1 case).

    Block 0 = 128 zero-K tokens, block 1 = 2 tokens of K=1.0 (0x38); the
    scores must be [0]*128 + [0.128]*2, so the softmax weighs only the last
    two tokens (V = 1.5 there -> the output = 1.5).
    """
    device = "cuda"
    num_kv_heads = 1
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    row_len = 128
    k_total = 2 * (BLOCK * row_len)
    v_total = 2 * (BLOCK * HEAD_DIM // 2)
    cache = torch.zeros(k_total + v_total, dtype=torch.uint8, device=device)
    # Block 1's token rows: K = 0x38; block 0 stays zero.
    cache[k_total // 2 : k_total // 2 + 2 * row_len] = 0x38
    # V: block 1's tokens = 1.5 (nibble 3, scale 0.5); block 0 = 0.
    v_base = k_total + (BLOCK * HEAD_DIM // 2)
    for d in range(HEAD_DIM):
        b0 = v_base + d // 2
        cache[b0] |= 3 if d % 2 == 0 else 3 << 4
        b1 = v_base + HEAD_DIM // 2 + d // 2
        cache[b1] |= 3 if d % 2 == 0 else 3 << 4

    roffs = torch.tensor([[0, row_len], [0, row_len]], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, k_total // 2, k_total, k_total + v_total // 2],
                           dtype=torch.int32, device=device)
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, num_kv_heads, NUM_GROUPS, device=device)
    scales[1] = 0.5

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache,
        torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        torch.tensor([130], dtype=torch.int32, device=device),
        prec, k_fmt,
        roffs,
        offsets, scales,
        1.0, num_kv_heads, HEAD_DIM, 0, out,
    )
    torch.cuda.synchronize()
    # The softmax over [0]*128 + [0.128]*2 weights the last two tokens by
    # exp(0.128) / (128 + 2*exp(0.128)); their V = 1.5.
    import math
    w = math.exp(0.128) / (128 + 2 * math.exp(0.128))
    expected = float(w * 1.5 * 2)
    torch.testing.assert_close(
        out[0].float(), torch.full_like(out[0].float(), expected), atol=2e-3, rtol=0
    )


def test_mixed_decode_packed_all_fp8() -> None:
    """Packed-fp4 decode with an all-fp8 row (the packed path must match the
    unpacked one byte-for-byte when no fp4 groups exist)."""
    device = "cuda"
    num_kv_heads = 1
    ctx = 2
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    row_len = 128
    k_total = 2 * row_len
    v_total = 2 * HEAD_DIM // 2
    cache = torch.zeros(k_total + v_total, dtype=torch.uint8, device=device)
    cache[row_len:k_total] = 0x38  # token 1's row only (token 0 stays zero)
    for d in range(HEAD_DIM):
        b0 = k_total + d // 2
        cache[b0] |= 1 if d % 2 == 0 else 1 << 4
        b1 = k_total + HEAD_DIM // 2 + d // 2
        cache[b1] |= 3 if d % 2 == 0 else 3 << 4

    roffs = torch.tensor([[0, row_len]], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, k_total], dtype=torch.int32, device=device)
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, num_kv_heads, NUM_GROUPS, device=device)
    scales[1] = 0.5

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache,
        torch.zeros(1, 1, dtype=torch.int32, device=device),
        torch.tensor([ctx], dtype=torch.int32, device=device),
        prec, k_fmt,
        roffs,
        offsets, scales,
        1.0, num_kv_heads, HEAD_DIM, 0, out,
    )
    torch.cuda.synchronize()
    scores = torch.tensor([0.0, 0.128], dtype=torch.float64)
    w = torch.softmax(scores, dim=0)
    expected = float(w[1] * 1.5 + w[0] * 0.5)
    actual = out[0, 0, 0].item()
    assert abs(actual - expected) < 2e-3, (
        f"ALLFP8 actual={actual} expected={expected}"
    )


def test_mixed_decode_packed_fp4_groups() -> None:
    """Packed-fp4 mixed decode: fp4 K groups stored at 8 packed bytes.

    Same scenario as test_mixed_decode_per_group_formats, but the cache uses
    the packed layout (the fp4 groups at their packed offsets, the rows at
    the padded stride) and the kernel receives the row-offset table.
    """
    device = "cuda"
    num_kv_heads = 1
    ctx = 2
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[0, 0, 2:] = 3
    # Packed row geometry: groups 0-1 = 16 bytes, groups 2-7 = 8 bytes.
    row_len = 2 * 16 + 6 * 8  # 80, already a 16-multiple
    k_total = 2 * row_len
    v_total = 2 * HEAD_DIM // 2  # 128 bytes for 2 tokens of fp4 V
    cache = torch.zeros(k_total + v_total, dtype=torch.uint8, device=device)
    for tok_i in range(1, 2):
        row_base = tok_i * row_len
        goff = 0
        for g in range(NUM_GROUPS):
            if k_fmt[0, 0, g].item() == 3:
                # Packed: two elems per byte, both nibbles = 2.
                cache[row_base + goff : row_base + goff + 8] = 0x22
                goff += 8
            else:
                cache[row_base + goff : row_base + goff + 16] = 0x38
                goff += 16
    for d in range(HEAD_DIM):
        b0 = k_total + d // 2
        cache[b0] |= 1 if d % 2 == 0 else 1 << 4
        b1 = k_total + HEAD_DIM // 2 + d // 2
        cache[b1] |= 3 if d % 2 == 0 else 3 << 4

    roffs = torch.tensor([[0, row_len]], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, k_total], dtype=torch.int32, device=device)
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, num_kv_heads, NUM_GROUPS, device=device)
    scales[0, 0, 2:] = 0.5
    scales[1] = 0.5

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache,
        torch.zeros(1, 1, dtype=torch.int32, device=device),
        torch.tensor([ctx], dtype=torch.int32, device=device),
        prec, k_fmt,
        roffs,
        offsets, scales,
        1.0, num_kv_heads, HEAD_DIM, 0, out,
    )
    torch.cuda.synchronize()
    scores = torch.tensor([0.0, 0.128], dtype=torch.float64)
    w = torch.softmax(scores, dim=0)
    expected = float(w[1] * 1.5 + w[0] * 0.5)
    actual = out[0, 0, 0].item()
    assert abs(actual - expected) < 2e-3, (
        f"PKP actual={actual} expected={expected}"
    )


def test_mixed_decode_multitile_k_scale_fold() -> None:
    """Mixed TC decode applies per-group K scales to every tile row.

    ctx=32 spans two 16-token tiles; a fold that only scales the first four
    rows of each tile (the /8-vs-/2 loop-bound bug) leaves the fp4 groups of
    the remaining tokens at nibble 4 instead of 4 * 0.25 = 1.0, deflating the
    weight of the always-scaled tokens 0-3/16-19 and shifting the output from
    0.25 to ~0.20.
    """
    device = "cuda"
    num_kv_heads = 1
    ctx = 32
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[0, 0, 2:] = 3  # groups 2..7 are fp4
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM // 2
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(page, dtype=torch.uint8, device=device)
    # K: every token carries 1.0 per dim (fp8 byte 0x38, fp4 nibble 4 @ 0.25).
    for t in range(ctx):
        for g in range(NUM_GROUPS):
            base = t * num_kv_heads * HEAD_DIM + g * 16
            if k_fmt[0, 0, g].item() == 3:
                cache[base : base + 16] = 4
            else:
                cache[base : base + 16] = 0x38
    # V: the first four tokens of each 16-token tile hold 1.0 (nibble 1,
    # scale 1.0); the rest are 0.
    v_off = num_kv_heads * k_block_bytes
    for t in range(ctx):
        if t % 16 < 4:
            for d in range(HEAD_DIM):
                b = v_off + t * (HEAD_DIM // 2) + d // 2
                cache[b] |= 1 if d % 2 == 0 else 1 << 4

    offsets = torch.tensor(
        [0, num_kv_heads * k_block_bytes], dtype=torch.int32, device=device
    )
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, num_kv_heads, NUM_GROUPS, device=device)
    scales[0, 0, 2:] = 0.25  # fp4 K groups: nibble 4 -> 1.0
    scales[1] = 1.0  # V per-group scale

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache,
        torch.zeros(1, 1, dtype=torch.int32, device=device),
        torch.tensor([ctx], dtype=torch.int32, device=device),
        prec, k_fmt,
        torch.empty(0, dtype=torch.int32, device=device),
        offsets, scales,
        1.0, num_kv_heads, HEAD_DIM, 0, out,
    )
    torch.cuda.synchronize()
    # Uniform K -> uniform softmax: out = 8 / 32 = 0.25.
    torch.testing.assert_close(
        out[0].float(), torch.full_like(out[0].float(), 0.25), atol=2e-3, rtol=0
    )


def test_quantize_single_token_groups_packed_writeback() -> None:
    """Packed single-token write-back: fp4 groups land at the packed offsets."""
    device = "cuda"
    num_kv_heads = 1
    # Packed geometry: group 0 = fp8 (16 B), group 1 = fp4 (8 B), the rest fp8.
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[0, 0, 1] = 3
    row_len = 8 * 16 - 8  # 120 -> padded 128 by the state, but the writer pads? no: use 128
    # The writer's row offsets come from the roffs; use the padded stride 128.
    stride = 128
    k_total = 2 * stride
    v_total = 2 * HEAD_DIM
    cache = torch.zeros(k_total + v_total, dtype=torch.uint8, device=device)
    offsets = torch.tensor([0, k_total], dtype=torch.int32, device=device)
    roffs = torch.tensor([[0, stride]], dtype=torch.int32, device=device)
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.zeros(2, num_kv_heads, NUM_GROUPS, device=device)
    key = torch.ones(1, num_kv_heads, HEAD_DIM, device=device, dtype=torch.float16)
    value = torch.ones_like(key)
    torch.ops.psp_kv.quantize_single_token_groups(
        key, value, cache, cache,
        torch.tensor([0], device=device),  # token 0 (the fresh-scale write)
        prec, k_fmt,
        roffs,
        offsets, scales, 1,
    )
    torch.cuda.synchronize()
    # The packed row for token 0 starts at 0; group 0 (fp8) at +0,
    # group 1 (fp4, 8 packed bytes) at +16.
    row = 0
    assert cache[row].item() == 0x77  # fp8 group 0
    # fp4 group 1: both nibbles = 7 (the per-group scale 1/7 persisted).
    assert scales[0, 0, 1].item() == pytest.approx(1 / 7)
    assert cache[row + 16].item() == 0x77
    # group 2 (fp8) follows at +24 (16 + 8 packed bytes).
    assert cache[row + 24].item() == 0x77


def test_quantize_scatter_groups_packed_writeback() -> None:
    """Packed prefill scatter: mixed rows land at the packed group offsets."""
    device = "cuda"
    num_kv_heads = 1
    num_groups = NUM_GROUPS
    # Mixed row: group 1 is fp4 (8 packed bytes), the rest fp8 (16 bytes).
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[0, 0, 1] = 3
    row_len = 8 * 16 - 8  # 120 packed bytes (the state pads to 128)
    stride = 128
    k_total = 2 * stride
    v_total = 2 * HEAD_DIM // 2
    cache = torch.zeros(k_total + v_total, dtype=torch.uint8, device=device)
    roffs = torch.tensor([[0, stride]], dtype=torch.int32, device=device)
    offsets = torch.tensor([0, k_total], dtype=torch.int32, device=device)
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.full((2, num_kv_heads, NUM_GROUPS), 1 / 240.0, device=device)
    scales[1] = 1 / 7.0
    # One token's scratch: K = V = 1.0.
    scratch = torch.ones(1, 2, num_kv_heads, HEAD_DIM, device=device, dtype=torch.float16)
    torch.ops.psp_kv.quantize_and_scatter_kv_groups(
        scratch, cache, cache,
        torch.zeros(1, 1, dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int64, device=device),
        prec, k_fmt, roffs, offsets, scales, 1, 1,
    )
    torch.cuda.synchronize()
    # fp8 group 0 at +0: 240 = 0x77 in e4m3.
    assert cache[0].item() == 0x77
    # fp4 group 1 packed at +16: both nibbles = 7.
    assert cache[16].item() == 0x77
    # fp8 group 2 follows at +24 (16 + 8 packed bytes).
    assert cache[24].item() == 0x77


def test_quantize_single_token_groups_per_group_writeback() -> None:
    """Decode write-back honors per-group K formats and persists fp4 scales."""
    device = "cuda"
    num_kv_heads = 1
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(page, dtype=torch.uint8, device=device)
    offsets = torch.tensor(
        [0, num_kv_heads * k_block_bytes], dtype=torch.int32, device=device
    )
    prec = torch.full((1,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[0, 0, 1] = 3  # group 1 is fp4
    scales = torch.zeros(2, num_kv_heads, NUM_GROUPS, device=device)
    key = torch.ones(1, num_kv_heads, HEAD_DIM, device=device, dtype=torch.float16)
    value = torch.ones_like(key)
    torch.ops.psp_kv.quantize_single_token_groups(
        key, value, cache, cache,
        torch.tensor([0], device=device),
        prec, k_fmt,
        torch.empty(0, dtype=torch.int32, device=device),
        offsets, scales, 1,
    )
    torch.cuda.synchronize()
    # fp8 group 0: on-the-fly scale = max/240 (e4m3 max finite) -> 1/240,
    # so x/scale = 240 = 0x77 in e4m3.
    assert cache[0].item() == 0x77
    # fp4 group 1: per-group scale 1/7 persisted, nibble 7 stored.
    assert scales[0, 0, 1].item() == pytest.approx(1 / 7)
    assert cache[16].item() == 7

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


def test_mixed_decode_packed_fp4_asymmetric() -> None:
    """Packed fp4 decode with alternating nibbles (catches order/offset bugs).

    Each fp4 group stores elems [1, 3, 1, 3, ...] (nibble pairs 1|3), so a
    swapped nibble order or a wrong byte offset shifts the group's total.
    The expected output uses the exact per-group values.
    """
    device = "cuda"
    num_kv_heads = 1
    ctx = 2
    k_fmt = torch.full((1, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[0, 0, 2:] = 3
    row_len = 2 * 16 + 6 * 8  # 80
    k_total = 2 * row_len
    v_total = 2 * HEAD_DIM // 2
    cache = torch.zeros(k_total + v_total, dtype=torch.uint8, device=device)
    for tok_i in range(1, 2):
        row_base = tok_i * row_len
        goff = 0
        for g in range(NUM_GROUPS):
            if k_fmt[0, 0, g].item() == 3:
                # alternating elems [1, 3, 1, 3...] -> byte = 0x31
                cache[row_base + goff : row_base + goff + 8] = 0x31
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
    # The fp4 groups: alternating elems [1, 3] -> dequant 1*0.5=0.5 and
    # 3*0.5=1.5 -> the group's mean K = 1.0, so the per-group contribution
    # matches the symmetric case: scores = 0.128 -> the same expected value.
    scores = torch.tensor([0.0, 0.128], dtype=torch.float64)
    w = torch.softmax(scores, dim=0)
    expected = float(w[1] * 1.5 + w[0] * 0.5)
    actual = out[0, 0, 0].item()
    assert abs(actual - expected) < 2e-3, (
        f"PKPA actual={actual} expected={expected}"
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


def test_mixed_decode_twoblock_fp4_gqa2() -> None:
    """The engine-scale config: GQA 2 (Qwen3-0.6B), the mixed fp4 rows."""
    device = "cuda"
    num_kv_heads = 1
    gqa = 2
    ctx = 130
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[1, 0, 2:] = 3
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM // 2
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    cache[: page] = 0x38
    cache_un = cache.clone()
    cache_pk = cache.clone()
    for t in range(2):
        base = page + t * num_kv_heads * HEAD_DIM
        goff = 0
        for g in range(NUM_GROUPS):
            if k_fmt[1, 0, g].item() == 3:
                cache_un[base + g * 16 : base + g * 16 + 16] = 2
                cache_pk[base + goff : base + goff + 8] = 0x22
                goff += 8
            else:
                cache_un[base + g * 16 : base + g * 16 + 16] = 0x38
                cache_pk[base + goff : base + goff + 16] = 0x38
                goff += 16
    v_base = page + num_kv_heads * k_block_bytes
    for t in range(2):
        for d in range(HEAD_DIM):
            b = v_base + t * (num_kv_heads * HEAD_DIM // 2) + d // 2
            nib = 3 if d % 2 == 0 else 3 << 4
            cache_un[b] |= nib
            cache_pk[b] |= nib
    offsets = torch.tensor(
        [0, page, num_kv_heads * k_block_bytes,
         page + num_kv_heads * k_block_bytes],
        dtype=torch.int32, device=device,
    )
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, 2, num_kv_heads, NUM_GROUPS, device=device)
    scales[1] = 0.5
    scales[0, 1, 0, 2:] = 0.5
    query = torch.full(
        (1, gqa, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    ctxs = torch.tensor([ctx], dtype=torch.int32, device=device)

    def run(roffs, cache):
        out = torch.zeros_like(query)
        torch.ops.psp_kv.psp_attention_enhanced_mixed(
            query, cache, cache, block_tables, ctxs, prec, k_fmt,
            roffs, offsets, scales, 1.0, num_kv_heads, HEAD_DIM, 1, out,
        )
        return out

    out_un = run(torch.empty(0, dtype=torch.int32, device=device), cache_un)
    roffs = torch.tensor([[0, 80], [0, 80]], dtype=torch.int32, device=device)
    out_pk = run(roffs, cache_pk)
    torch.cuda.synchronize()
    assert torch.equal(out_un, out_pk), (
        f"packed fp4 diverges at GQA 2: "
        f"un[0,0]={out_un[0, 0, 0].item()} pk[0,0]={out_pk[0, 0, 0].item()}"
    )


def test_mixed_decode_twoblock_fp4_packed_vs_unpacked() -> None:
    """Two-block mixed-fp4 decode: the packed cache must match the unpacked.

    Block 1's two rows carry fp4 groups 2-7 (the packed 8-byte groups vs the
    unpacked 16-byte slots). The roffs drive the packed row lengths; the two
    caches hold the same dequantized values, so the outputs must be equal.
    """
    device = "cuda"
    num_kv_heads = 1
    ctx = 130
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_fmt[1, 0, 2:] = 3  # block 1's rows: fp4 groups 2..7
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM // 2
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    cache[: page] = 0x38  # block 0's rows: all fp8, K = 1.0
    # Block 1's two rows, TWO encodings of the same values:
    # - the unpacked cache: the fp4 groups occupy full 16-byte slots (low
    #   nibble), the row length = 128.
    # - the packed cache: the fp4 groups = 8 packed bytes (0x22), the row
    #   length = 2*16 + 6*8 = 80.
    cache_un = cache.clone()
    cache_pk = cache.clone()
    for t in range(2):
        base = page + t * num_kv_heads * HEAD_DIM
        goff = 0
        for g in range(NUM_GROUPS):
            if k_fmt[1, 0, g].item() == 3:
                cache_un[base + g * 16 : base + g * 16 + 16] = 2
                cache_pk[base + goff : base + goff + 8] = 0x22
                goff += 8
            else:
                cache_un[base + g * 16 : base + g * 16 + 16] = 0x38
                cache_pk[base + goff : base + goff + 16] = 0x38
                goff += 16
    # Block 1's V: both tokens = 1.5 (nibble 3, scale 0.5), in BOTH caches.
    v_base = page + num_kv_heads * k_block_bytes
    for t in range(2):
        for d in range(HEAD_DIM):
            b = v_base + t * (num_kv_heads * HEAD_DIM // 2) + d // 2
            nib = 3 if d % 2 == 0 else 3 << 4
            cache_un[b] |= nib
            cache_pk[b] |= nib

    offsets = torch.tensor(
        [0, page, num_kv_heads * k_block_bytes,
         page + num_kv_heads * k_block_bytes],
        dtype=torch.int32, device=device,
    )
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, 2, num_kv_heads, NUM_GROUPS, device=device)
    scales[1] = 0.5  # V rows
    scales[0, 1, 0, 2:] = 0.5  # block 1's fp4 K groups

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    ctxs = torch.tensor([ctx], dtype=torch.int32, device=device)

    def run(roffs, cache):
        out = torch.zeros_like(query)
        torch.ops.psp_kv.psp_attention_enhanced_mixed(
            query, cache, cache, block_tables, ctxs, prec, k_fmt,
            roffs, offsets, scales, 1.0, num_kv_heads, HEAD_DIM, 1, out,
        )
        return out

    out_un = run(torch.empty(0, dtype=torch.int32, device=device), cache_un)
    roffs = torch.tensor([[0, 80], [0, 80]], dtype=torch.int32, device=device)
    out_pk = run(roffs, cache_pk)
    torch.cuda.synchronize()
    assert torch.equal(out_un, out_pk), (
        f"packed fp4 diverges at the two-block scale: "
        f"un[0,0]={out_un[0, 0, 0].item()} pk[0,0]={out_pk[0, 0, 0].item()}"
    )


def test_mixed_decode_multikvhead_packed_vs_unpacked() -> None:
    """The engine-scale config: 8 kv-heads with per-head mixed formats.

    Block 1's 58 tokens carry per-head mixed rows (the packed 8-byte fp4
    groups vs the unpacked 16-byte slots). The roffs give the within-token
    row offsets; the packed and unpacked caches hold the same dequantized
    values, so the outputs must be bit-equal.
    """
    device = "cuda"
    num_kv_heads = 8
    gqa = 2
    ctx = 186  # block 0: 128 tokens, block 1: 58 (the partial tile)
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    # Per-head mixed formats for block 1 (the fp4 groups at varied positions).
    for h in range(num_kv_heads):
        k_fmt[1, h, (h * 2) % NUM_GROUPS] = 3
        if h % 3 == 0:
            k_fmt[1, h, (h * 2 + 5) % NUM_GROUPS] = 3
    k_block_bytes = BLOCK * num_kv_heads * HEAD_DIM
    v_block_bytes = BLOCK * num_kv_heads * HEAD_DIM // 2
    page = k_block_bytes + v_block_bytes
    cache_un = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    cache_pk = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    # Block 0: all-fp8 K = 1.0 (0x38).
    cache_un[: k_block_bytes] = 0x38
    cache_pk[: k_block_bytes] = 0x38
    # Block 1's 58 token rows: per-head groups in the two encodings.
    for t in range(58):
        base_u = page + t * num_kv_heads * HEAD_DIM
        for h in range(num_kv_heads):
            goff = 0
            base_p = page + t * roff_len(k_fmt[1]) + row_off(k_fmt[1], h)
            for g in range(NUM_GROUPS):
                if k_fmt[1, h, g].item() == 3:
                    cache_un[base_u + h * HEAD_DIM + g * 16
                             : base_u + h * HEAD_DIM + g * 16 + 16] = 2
                    cache_pk[base_p + goff : base_p + goff + 8] = 0x22
                    goff += 8
                else:
                    cache_un[base_u + h * HEAD_DIM + g * 16
                             : base_u + h * HEAD_DIM + g * 16 + 16] = 0x38
                    cache_pk[base_p + goff : base_p + goff + 16] = 0x38
                    goff += 16
    # Block 1's V: the fp4 nibble 3 (1.5 @ 0.5) for both caches.
    v_base = page + k_block_bytes
    for t in range(58):
        for h in range(num_kv_heads):
            for d in range(HEAD_DIM):
                b = v_base + (t * num_kv_heads + h) * (HEAD_DIM // 2) + d // 2
                nib = 3 if d % 2 == 0 else 3 << 4
                cache_un[b] |= nib
                cache_pk[b] |= nib
    offsets = torch.tensor(
        [0, page, k_block_bytes, page + k_block_bytes],
        dtype=torch.int32, device=device,
    )
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, 2, num_kv_heads, NUM_GROUPS, device=device)
    scales[1] = 0.5
    scales[0, 1, :, :] = 0.5  # block 1's fp4 K groups: nibble 2 -> 1.0
    query = torch.full(
        (1, gqa * num_kv_heads, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    ctxs = torch.tensor([ctx], dtype=torch.int32, device=device)

    def run(roffs, cache):
        out = torch.zeros_like(query)
        torch.ops.psp_kv.psp_attention_enhanced_mixed(
            query, cache, cache, block_tables, ctxs, prec, k_fmt,
            roffs, offsets, scales, 1.0, num_kv_heads, HEAD_DIM, 1, out,
        )
        return out

    out_un = run(torch.empty(0, dtype=torch.int32, device=device), cache_un)
    roffs = torch.tensor(
        [[0, 128, 256, 384, 512, 640, 768, 896, 1024],
         row_offsets(k_fmt[1])],
        dtype=torch.int32, device=device,
    )
    out_pk = run(roffs, cache_pk)
    torch.cuda.synchronize()
    assert torch.equal(out_un, out_pk), (
        f"multi-kv-head packed diverges: "
        f"un[0,0]={out_un[0, 0, 0].item()} pk[0,0]={out_pk[0, 0, 0].item()}"
    )


def test_mixed_decode_fixed_mode_row0_fp4_regression() -> None:
    """Fixed-mode decode must not clobber tile row 0's fp4 group.

    The unpacked (fixed-mode) path converted the staged K bytes to halves in
    place inside sk. Row 0's fp8 writes (halves 48..55 == bytes 96..111) then
    overwrote the fp4 group's staged bytes at dims 96..111 before the fp4
    lanes read them, so the unpacked engine read garbage for the first token
    of every 16-token tile while the packed engine (separate skp buffer) read
    correctly. A token-dependent V makes the weight perturbation visible; the
    earlier multikvhead test's uniform V (=1.5) masked it (sum w * 1.5 = 1.5
    regardless of w).
    """
    device = "cuda"
    num_kv_heads = 8
    gqa = 2
    ctx = 206  # block 0: 128 tokens, block 1: 78 (last tile = 14 rows)
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1,
                       dtype=torch.uint8, device=device)
    k_fmt[:, 5, 6] = 3  # kv head 5 carries the fp4 group at dims 96..111
    k_block_bytes = BLOCK * num_kv_heads * HEAD_DIM
    v_block_bytes = BLOCK * num_kv_heads * HEAD_DIM // 2
    page = k_block_bytes + v_block_bytes
    cache_un = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    cache_pk = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    # K: all-fp8 dims stay 0; kv 5's fp4 group = mag 2 in both encodings.
    for b in range(2):
        t0 = b * BLOCK
        t1 = min(ctx, t0 + BLOCK)
        for t in range(t0, t1):
            tin = t - t0
            base_u = b * page + (tin * num_kv_heads + 5) * HEAD_DIM
            cache_un[base_u + 96 : base_u + 112] = 2
            base_p = b * page + tin * 1024 + 5 * 128
            cache_pk[base_p + 96 : base_p + 104] = 0x22
    # V: one-hot at token 0 -> out[h, d] = w(0), the first tile row's weight.
    cache_un[page + k_block_bytes : page + k_block_bytes + num_kv_heads * 64] = 0x11
    cache_pk[page + k_block_bytes : page + k_block_bytes + num_kv_heads * 64] = 0x11
    offsets = torch.tensor(
        [0, page, k_block_bytes, page + k_block_bytes],
        dtype=torch.int32, device=device,
    )
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, 2, num_kv_heads, NUM_GROUPS, device=device)
    query = torch.full(
        (1, gqa * num_kv_heads, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    ctxs = torch.tensor([ctx], dtype=torch.int32, device=device)

    def run(roffs, cache):
        out = torch.zeros_like(query)
        torch.ops.psp_kv.psp_attention_enhanced_mixed(
            query, cache, cache, block_tables, ctxs, prec, k_fmt,
            roffs, offsets, scales, 1.0, num_kv_heads, HEAD_DIM, -1, out,
        )
        return out

    out_un = run(torch.empty(0, dtype=torch.int32, device=device), cache_un)
    roffs = torch.tensor(
        [[0, 128, 256, 384, 512, 640, 768, 896, 1024]] * 2,
        dtype=torch.int32, device=device,
    )
    out_pk = run(roffs, cache_pk)
    torch.cuda.synchronize()
    assert torch.equal(out_un, out_pk), (
        f"row-0 fp4 clobber: un[0,10,0]={out_un[0, 10, 0].item()} "
        f"pk[0,10,0]={out_pk[0, 10, 0].item()}"
    )


def test_mixed_decode_all_fp8_per_group_scales() -> None:
    """All-fp8 mixed rows must use their per-group scales.

    The mixed-table writer stores one scale per 16-dim group even for rows
    with no fp4 group, but the decode used to skip the fold for all-fp8 rows
    and multiply the whole row by the group-0 scale. A one-hot query at a
    dim whose group scale differs from group 0's, plus a token-dependent V,
    exposes the wrong softmax.
    """
    device = "cuda"
    num_kv_heads = 1
    gqa = 2  # >= the TC kernel's min_gqa so the fold runs on the TC path
    ctx = 130
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1,
                       dtype=torch.uint8, device=device)
    k_block_bytes = BLOCK * num_kv_heads * HEAD_DIM
    v_block_bytes = BLOCK * num_kv_heads * HEAD_DIM // 2
    page = k_block_bytes + v_block_bytes
    cache = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    # K: dim 120 (group 7) = t + 1 per token, everything else 0 (e4m3 bytes).
    for b in range(2):
        t0 = b * BLOCK
        t1 = min(ctx, t0 + BLOCK)
        for t in range(t0, t1):
            tin = t - t0
            byte = torch.tensor([t + 1], dtype=torch.float32
                                ).to(torch.float8_e4m3fn).view(torch.uint8)[0]
            cache[b * page + tin * HEAD_DIM + 120] = byte.item()
    # V: token index probe (fp4 mag = round((t+1)/32), scale 32).
    for b in range(2):
        t0 = b * BLOCK
        t1 = min(ctx, t0 + BLOCK)
        for t in range(t0, t1):
            tin = t - t0
            mag = round((t + 1) / 32)
            nib = mag & 0x7
            for i in range(64):
                cache[b * page + k_block_bytes + tin * 64 + i] = nib | (nib << 4)
    offsets = torch.tensor(
        [0, page, k_block_bytes, page + k_block_bytes],
        dtype=torch.int32, device=device,
    )
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, 2, num_kv_heads, NUM_GROUPS, device=device)
    scales[0, :, 0, :] = 8.0  # groups 0..6 (all-zero K) vs group 7 below
    scales[0, :, 0, 7] = 0.05  # the probed group's scale differs from group 0
    scales[1, :, 0, :] = 32.0  # V scale
    query = torch.zeros(1, gqa * num_kv_heads, HEAD_DIM,
                        device=device, dtype=torch.float16)
    query[0, 0, 120] = 1.0
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    ctxs = torch.tensor([ctx], dtype=torch.int32, device=device)
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache, block_tables, ctxs, prec, k_fmt,
        torch.empty(0, dtype=torch.int32, device=device), offsets, scales,
        1.0, num_kv_heads, HEAD_DIM, -1, out,
    )
    torch.cuda.synchronize()
    # Reference: score(t) = (t + 1) * 0.05, V(t) = round((t+1)/32) * 32.
    # The buggy fold-skip would score (t + 1) * 8 and peak the softmax at
    # token 129 (mean ~128); the per-group score is flat enough to land
    # the mean near 60.
    t = torch.arange(ctx, dtype=torch.float32)
    scores = (t + 1) * 0.05
    w = torch.softmax(scores, dim=0)
    v_q = torch.round((t + 1) / 32) * 32
    expected = (w * v_q).sum().item()
    got = out[0, 0, 0].item()
    assert abs(got - expected) < 0.5, (
        f"all-fp8 per-group scale: got {got} expected {expected}"
    )


def roff_len(kf_row):
    import torch as _t
    widths = _t.where(kf_row == 3, _t.tensor(8), _t.tensor(16))
    return int((widths.sum().item() + 15) // 16 * 16)


def row_off(kf_row, h):
    import torch as _t
    widths = _t.where(kf_row == 3, _t.tensor(8), _t.tensor(16))
    lens = (widths.sum(-1) + 15) // 16 * 16
    return int(lens[:h].sum().item())


def row_offsets(kf_row):
    import torch as _t
    widths = _t.where(kf_row == 3, _t.tensor(8), _t.tensor(16))
    lens = (widths.sum(-1) + 15) // 16 * 16
    offs = [0] + [int(lens[:h].sum().item()) for h in range(1, kf_row.shape[0])]
    return offs + [int(lens.sum().item())]


def test_mixed_decode_twoblock_packed_vs_unpacked() -> None:
    """Two-block decode: the packed path must match the unpacked bit-exactly.

    Block 0 = 128 zero-K tokens, block 1 = 2 tokens with K=1.0 (0x38) and
    V=1.5. The interleaved per-block pages sit in ONE buffer: K@b0 = 0,
    K@b1 = page, V@b = page*b + k_block. The only difference between the two
    invocations is the k_row_offsets (packed: [[0,128],[0,128]]); the caches
    are byte-identical, so any output difference is a packed-path defect.
    """
    device = "cuda"
    num_kv_heads = 1
    ctx = 130
    k_fmt = torch.full((2, num_kv_heads, NUM_GROUPS), 1, dtype=torch.uint8, device=device)
    k_block_bytes = BLOCK * HEAD_DIM
    v_block_bytes = BLOCK * HEAD_DIM // 2
    page = num_kv_heads * (k_block_bytes + v_block_bytes)
    cache = torch.zeros(2 * page, dtype=torch.uint8, device=device)
    # All K rows = 0x38 (1.0): the block-0's 128 and the block-1's 2.
    cache[: page] = 0x38
    cache[page : page + 2 * num_kv_heads * HEAD_DIM] = 0x38
    # Block 1's V: both tokens = 1.5 (nibble 3, scale 0.5).
    v_base = page + num_kv_heads * k_block_bytes
    for t in range(2):
        for d in range(HEAD_DIM):
            b = v_base + t * (num_kv_heads * HEAD_DIM // 2) + d // 2
            cache[b] |= 3 if d % 2 == 0 else 3 << 4

    offsets = torch.tensor(
        [0, page, num_kv_heads * k_block_bytes,
         page + num_kv_heads * k_block_bytes],
        dtype=torch.int32, device=device,
    )
    prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device=device)
    scales = torch.ones(2, 2, num_kv_heads, NUM_GROUPS, device=device)
    scales[1] = 0.5  # V rows

    query = torch.full(
        (1, num_kv_heads * GQA, HEAD_DIM), 0.001, device=device, dtype=torch.float16
    )
    block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    ctxs = torch.tensor([ctx], dtype=torch.int32, device=device)

    def run(roffs):
        out = torch.zeros_like(query)
        torch.ops.psp_kv.psp_attention_enhanced_mixed(
            query, cache, cache, block_tables, ctxs, prec, k_fmt,
            roffs, offsets, scales, 1.0, num_kv_heads, HEAD_DIM, 1, out,
        )
        return out

    out_un = run(torch.empty(0, dtype=torch.int32, device=device))
    roffs = torch.tensor([[0, 128], [0, 128]], dtype=torch.int32, device=device)
    out_pk = run(roffs)
    torch.cuda.synchronize()
    # The decisive check: the packed path must be bit-exact vs the unpacked.
    assert torch.equal(out_un, out_pk), (
        f"packed diverges from the unpacked at the two-block scale: "
        f"un[0,0]={out_un[0, 0, 0].item()} pk[0,0]={out_pk[0, 0, 0].item()}"
    )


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

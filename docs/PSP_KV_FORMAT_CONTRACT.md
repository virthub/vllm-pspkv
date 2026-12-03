# PSP-KV format contract

Single source of truth for the three PSP-KV physical storage formats and how the
vLLM wrapper (`csrc/attention/psp_kv_wrapper.cu`) maps onto the CUDA kernels
(`csrc/attention/psp_kv/{basic,enhanced,btkv}/*.cu`).

## Formats

| | Basic (`format=0`) | Enhanced (`format=1`) | BT-KV (`format=2`) |
|---|---|---|---|
| KV container | `uint8` (FP8 bits) | `uint8` (FP8 bits) | `uint8` (FP8 bits) |
| K layout | token-major `[B_t, D]` | token-major `[B_t, D]` | 2D tile `[16,64]` |
| V layout | token-major `[B_t, D]` | **transposed** `[D, B_t]` | **transposed** `[D, B_t]` |
| Dequant | `dequantize_fp8(q, fmt) · scale` | `dequantize_fp8(q, fmt) · scale` | `dequantize_fp8(q, fmt) · scale` |
| FP8 format | `precision_table[block]` (1=e4m3, 2=e5m2) | same | same |
| Scale metadata | unit scale (no `scale_table`) | `scale_table` fp32 `[B, H]` | `scale_table` fp32 `[B, H]` |
| Hardware gate | any CUDA | any CUDA | SM90+ (TMA descriptors) |

Compile-time constants shared by the reference kernels: `BLOCK_SIZE=16`,
`HEAD_DIM=128`, `MAX_KV_HEADS=8`.

## Precision model (two axes)

**Target precision** — the query/output dtype. The kernels are templated on it
and support **fp16, bf16, and fp8 e4m3/e5m2** (`half` / `__nv_bfloat16` /
`__nv_fp8_e4m3` / `__nv_fp8_e5m2`).

**Inner precision** — the per-block KV storage precision, selected by the
`precision_table` (uint8 `[num_blocks]`) and chosen on-demand by the PSP-KV
precision predictor. Each target precision has **three** inner precision levels:

| `precision_table` value | Inner precision | Bits/elem | Status |
|---|---|---|---|
| `0` | **lossless** (fp16 for fp16 target, bf16 for bf16 target) | 16 | implemented |
| `1` | **fp8** e4m3 | 8 | implemented |
| `2` | **fp8** e5m2 | 8 | implemented |
| `3` | **fp4** e2m1 | 4 | implemented |

## Wrapper → kernel bridge

- `precision_table` (uint8 `[num_blocks]`) selects the per-block inner precision:
  `0` = lossless (reserved), `1` = fp8 e4m3 (default), `2` = fp8 e5m2,
  `3` = fp4 (reserved).
- `scale_table` (fp32 `[num_blocks, num_kv_heads]`):
  - **basic**: no out-of-band scale → unit scale (1.0).
  - **enhanced / btkv**: passed through directly as fp32 (no E8M0 conversion).

The KV cache is a **16-bit container** (fp16/bf16, matching the target
precision). Dequant per element is driven by `precision_table[block]`:

- lossless (`0`): read the 16-bit value directly (no scale).
- fp8 (`1`/`2`): `dequantize_fp8(low_byte, fmt) · scale` (the fp8 byte sits in the
  low byte of the 16-bit container). `dequantize_fp8` is `quantization_utils.cuh`'s
  bit-exact e4m3/e5m2 decoder.
- fp4 (`3`): `dequantize_fp4_e2m1(low_nibble) · scale` (the fp4 nibble sits in the
  low nibble of the 16-bit container).

Quantize (prefill write path) is the inverse: lossless stores the 16-bit value;
fp8 stores `quantize_fp8(x / scale, fmt)` in the low byte; fp4 stores
`quantize_fp4_e2m1(x / scale)` in the low nibble.

## Known gaps (reference vs. intended spec)

1. **Unit-scale prefill.** `quantize_and_scatter_kv` quantizes with a unit scale;
   per-block/head scale estimation (max-abs) is a follow-up.
2. **Fixed 16-bit container (no memory savings).** The cache is a fixed 16-bit
   container, so fp8 blocks waste the unused high byte and fp4 blocks waste the
   unused high 12 bits. Variable-stride/pooled storage (the compression benefit)
   is Virthub's storage-management role.
3. **Extension placement.** The kernels were compiled into `_C_stable_libtorch`
   while the wrapper lives in `_C`; the kernels are now compiled into `_C`
   (they are torch-agnostic raw CUDA) so the wrapper can call `launch_*`
   directly.

## Packed-fp4 variable-stride K layout (PSPKV_PACK_FP4)

Gated by `PSPKV_PACK_FP4=1` and only active with `PSPKV_ADAPTIVE_PRECISION=1`.
The mixed-mode K cache packs fp4 groups at 2 elems/byte (low nibble = even
elem); fp8 groups keep 1 byte/elem.

- `k_row_offsets` (int32 `[layers, blocks, num_kv_heads + 1]`): the per-(block,
  head) row byte offsets plus the per-token stride. Rows **and** the stride are
  padded to 16-byte multiples (SM120's cp.async only accepts 16-byte copies).
  Computed in pure tensor ops from the `k_fmt_table` widths (8 for fp4, 16
  otherwise) inside `_refresh_packed_row_offsets`; refreshed in-place after the
  prefill derive so the metadata/backend references stay live.
- `block_offsets` (int32 `[layers, 2, blocks]`): the engine's cache is
  **interleaved per-block pages** — block b's K starts at `b * page_bytes` and
  its V at `b * page_bytes + K_size(b)` (K_size shrinks with the packed rows;
  the page geometry is fixed). **Every consumer must slice the per-layer
  `[2, blocks]` row.** `_layer_slice` does this in the prefill/verify paths and
  `PSPKVAttentionImpl.forward` slices the table once, before both the decode
  write-back and the mixed decode kernel. Passing the whole 3-D table is a
  silent correctness bug: the kernels index `block_offsets[physical_block]` for
  K (layer-independent, so it still works) but `block_offsets[num_blocks +
  physical_block]` for V, and that flat index lands inside **layer 0's** slice —
  layer 0 stays correct and every other layer addresses V at layer 0's K size.
- Writers (`quantize_and_scatter_kv_groups`, `quantize_single_token_groups`)
  and readers (the fp8pv mixed decode with a separate packed staging buffer,
  and both prefix-dequant kernels) address groups through the running packed
  prefix: `goff += 8` for fp4 groups, `+= 16` otherwise; a dequant reads the
  nibble via `(byte >> (4 * (dim & 1))) & 0xF`.

### Verification status (eco4, RTX 5090 D)

**Root causes of the packed-vs-unpacked divergence.** All three were real
defects, and all are fixed:

1. *Wrapper (`vllm/v1/attention/backends/psp_kv_attn.py`).* The decode path
   resolved `meta.block_offsets` **without** the per-layer slice that the
   prefill/verify paths apply, so the decode write-back
   (`quantize_single_token_groups`) and the mixed decode kernel
   (`psp_attention_enhanced_mixed`) both received the `[layers, 2, blocks]`
   table. K still worked (its offsets are layer-independent), but V resolved to
   layer 0's offsets for every layer. Fixed by slicing the row whenever the
   table is 3-D, before the write-back and the decode kernel.
2. *Kernel (`paged_attention_enhanced.cu`).* Mixed fixed-mode K staging wrote
   the packed bytes into `sk` and then converted them in place; row 0's fp8
   writes (halves 48..55 = bytes 96..111) clobbered the fp4 group's staged bytes
   at dims 96..111. Fixed by staging mixed rows into the separate `skp` buffer.
3. *Kernel (`paged_attention_enhanced.cu`).* The per-group K scale fold was
   skipped for rows whose groups were all fp8, so those rows used group 0's
   scale although the writer stores one scale per group (and the scalar
   fallback always used it). Fixed by folding every mixed row and setting
   `qk_scale = scale` for mixed rows.

**Evidence.**

- Pre-fix, `PSPKV_ADAPTIVE_E=0.01`, 205-token prompt, greedy, 8 tokens:
  unpacked `[576, 3840, 315, 279, 18484, 3493, 12033, 304]`, packed
  `[576, 2503, 315, 2503, 315, 2503, 315, 2503]`.
- Post-fix **both engines emit the identical**
  `[576, 3840, 315, 279, 18484, 3493, 12033, 304]`.
- Row-level check at `ctx=206` with `max_tokens=2` (both engines are forced to
  process the same first decode token, so the comparison is not confounded by
  token divergence): pre-fix the dequantized decode-token row 205 was
  bit-identical for layer 0 and differed for **all** of layers 1..27 (V up to
  40.5, K up to 44.4) while prompt rows 0..204 matched everywhere; post-fix
  every row the decode writes (prompt rows 0..204 plus the first decode slot
  205) is bit-identical in every layer (max |Δ| = 0.0). The reference dump keeps
  one extra trailing slot that `max_tokens=2` never writes, so comparisons must
  stop at `ctx`; that slot still holds warm-up garbage and differs across runs
  by construction.
- Token equality also holds at higher adaptive ratios, where far more groups go
  fp4: at `PSPKV_ADAPTIVE_E=0.05` and `0.1` both engines again emit the same
  eight tokens.
- Tests: `tests/kernels/attention/test_psp_kv_kernels.py` 30 passed (including
  the two new kernel regressions, which fail on the unfixed kernel);
  `tests/v1/attention/test_psp_kv_backend_cpu.py` 63 passed (including
  `test_decode_passes_per_layer_block_offsets`, which fails when the per-layer
  slice is removed); `run.sh --test-unit` 165 passed; PSP-KV state tests 55
  passed; reference tests 6 passed.

The earlier note in this section ("marginal greedy flips driven by ~0.4% fp16
noise, not a cache-corruption defect") was **wrong** and is superseded: it was
based on a Python reference that dequantized physical blocks 0/1 instead of the
block table's `[1, 2, 0, 0]`, decoded fp4 as unsigned half-scale, and compared a
warm-up attention dump. The divergence came from the three defects above and is
now bit-exact, not marginal.

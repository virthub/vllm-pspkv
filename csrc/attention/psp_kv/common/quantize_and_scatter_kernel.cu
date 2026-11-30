// virthub/kernels/common/quantize_and_scatter_kernel.cu
//
// Quantize-and-scatter kernel for the PSP-KV prefill write path.
//
// Each fp16/bf16/fp8 value is quantized to the per-block inner precision
// selected by the precision_table (lossless / fp8 e4m3 / fp8 e5m2 / fp4 e2m1)
// as  q = quantize(x / scale, fmt), with a per-(block, head) scale estimated
// from the block's max-abs value:
//
//   scale = max_abs(block, head) / fp_max(fmt)
//
// This is the inverse of the attention kernels' dequant
// (x = dequantize(q, fmt) * scale), so a quantize -> attention round-trip is
// internally consistent and the fp8/fp4 value range is adapted per block.
//
// The scale is written to scale_table[num_blocks, num_kv_heads], which the
// decode kernels read as k_scales/v_scales.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <stdint.h>

#include "psp_kv_config.cuh"
#include "quantization_utils.cuh"

// Largest finite value representable for each precision (matches the
// dequantize_* helpers in quantization_utils.cuh).
__device__ inline float psp_kv_fp_max(int fmt) {
    if (fmt == 3) return 7.0f;      // fp4 (linear int4, magnitude 0..7)
    if (fmt == 4) return 127.0f;    // block-scaled int8 (clamped [-127, 127])
    if (fmt == 2) return 57344.0f;  // fp8 e5m2
    return 240.0f;                  // fp8 e4m3 (default)
}

// ---------------------------------------------------------------------------
// Pass 1: per-(block, head) max-abs via atomic-max reduction.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void estimate_block_scales_kernel(
    const scalar_t* __restrict__ prefill_scratch,  // [num_tokens, 2, num_kv_heads, head_dim]
    const int64_t* __restrict__ slot_mapping,      // [num_tokens]
    const uint8_t* __restrict__ precision_table,   // [num_blocks]
    float* __restrict__ max_abs,                   // [2 * num_blocks, num_kv_heads, num_groups] (K | V)
    int num_tokens, int num_kv_heads, int block_size, int head_dim, int num_blocks)
{
    // One thread per (token, head, scale-group). Each thread reduces one
    // PSP_KV_SCALE_GROUP-wide slice; per-group partials are combined by the
    // atomicMax below so low-precision formats get a per-channel-magnitude
    // scale (a single max-abs scale cannot cover the K cache's dynamic range).
    const int num_groups = psp_kv_num_groups(head_dim);
    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = global_tid / (num_kv_heads * num_groups);
    const int h = (global_tid / num_groups) % num_kv_heads;
    const int group = global_tid % num_groups;
    if (token >= num_tokens) return;

    const int64_t slot = slot_mapping[token];
    const int block_id = static_cast<int>(slot / block_size);
    const int fp8_fmt = static_cast<int>(precision_table[block_id]);
    if (fp8_fmt == 0) return;  // lossless: scale stays 1.0

    const scalar_t* k_row = prefill_scratch +
        ((static_cast<int64_t>(token) * 2 + 0) * num_kv_heads + h) * head_dim
        + group * PSP_KV_SCALE_GROUP;
    const scalar_t* v_row = prefill_scratch +
        ((static_cast<int64_t>(token) * 2 + 1) * num_kv_heads + h) * head_dim
        + group * PSP_KV_SCALE_GROUP;

    // Separate K and V magnitudes so the derive can pick the precision for
    // each (K ~ fp8 range, V ~ much smaller -> fp4).
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int d = 0; d < PSP_KV_SCALE_GROUP; ++d) {
        mk = fmaxf(mk, fabsf(psp_to_float(k_row[d])));
        mv = fmaxf(mv, fabsf(psp_to_float(v_row[d])));
    }

    // max_abs is >= 0, so its IEEE-754 bit pattern is monotonically ordered
    // and a signed int atomicMax yields the float max. Layout: [K | V], each
    // with (block, head, group) innermost.
    const int k_idx = (block_id * num_kv_heads + h) * num_groups + group;
    const int v_base = num_blocks * num_kv_heads * num_groups;
    atomicMax(reinterpret_cast<int*>(&max_abs[k_idx]), __float_as_int(mk));
    atomicMax(reinterpret_cast<int*>(&max_abs[v_base + k_idx]), __float_as_int(mv));
}

// ---------------------------------------------------------------------------
// Pass 1b: decode-token max-abs for the derive. Reads K/V separately (no
// host-side stack) and only fires for the FIRST token of a block (the block's
// precision is fixed once its first token is written; later tokens reuse it).
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void estimate_decode_block_scales_kernel(
    const scalar_t* __restrict__ key,       // [num_tokens, num_kv_heads, head_dim]
    const scalar_t* __restrict__ value,     // [num_tokens, num_kv_heads, head_dim]
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    float* __restrict__ max_abs,            // [2 * num_blocks, num_kv_heads, num_groups]
    int num_tokens, int num_kv_heads, int block_size, int head_dim, int num_blocks)
{
    const int num_groups = psp_kv_num_groups(head_dim);
    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = global_tid / (num_kv_heads * num_groups);
    const int h = (global_tid / num_groups) % num_kv_heads;
    const int group = global_tid % num_groups;
    if (token >= num_tokens) return;

    const int64_t slot = slot_mapping[token];
    const int block_id = static_cast<int>(slot / block_size);
    // Only the first token of a block triggers a (re)derive; subsequent tokens
    // in the same block are quantized with that block's already-derived format.
    if ((slot % block_size) != 0) return;

    const scalar_t* k_row = key + ((int64_t)token * num_kv_heads + h) * head_dim + group * PSP_KV_SCALE_GROUP;
    const scalar_t* v_row = value + ((int64_t)token * num_kv_heads + h) * head_dim + group * PSP_KV_SCALE_GROUP;

    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int d = 0; d < PSP_KV_SCALE_GROUP; ++d) {
        mk = fmaxf(mk, fabsf(psp_to_float(k_row[d])));
        mv = fmaxf(mv, fabsf(psp_to_float(v_row[d])));
    }
    const int k_idx = (block_id * num_kv_heads + h) * num_groups + group;
    const int v_base = num_blocks * num_kv_heads * num_groups;
    atomicMax(reinterpret_cast<int*>(&max_abs[k_idx]), __float_as_int(mk));
    atomicMax(reinterpret_cast<int*>(&max_abs[v_base + k_idx]), __float_as_int(mv));
}

// ---------------------------------------------------------------------------
// Pass 2: convert max-abs -> scale and store into scale_table.
// ---------------------------------------------------------------------------
__global__ void finalize_block_scales_kernel(
    const float* __restrict__ max_abs,             // [2, num_blocks, num_kv_heads, num_groups] (K | V)
    const uint8_t* __restrict__ precision_table,   // [num_blocks] packed
    const uint8_t* __restrict__ k_fmt_table,       // [num_blocks, kv_heads, groups] or nullptr
    float* __restrict__ scale_table,               // [2, num_blocks, num_kv_heads, num_groups] (K | V)
    int num_blocks, int num_kv_heads, int head_dim, int per_group_fp8)
{
    const int num_groups = psp_kv_num_groups(head_dim);
    const int stride = num_kv_heads * num_groups;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks * stride) return;

    int block_id = idx / stride;
    int packed = static_cast<int>(precision_table[block_id]);

    auto finalize = [&](int fmt, int m_base, int s_base) {
        float scale;
        if (fmt == 0) {
            scale = 1.0f;  // lossless: no quantization
        } else if (fmt == 3 || fmt == 4 || per_group_fp8 || k_fmt_table != nullptr) {
            // fp4/int8: per-scale-group (16-dim) scale. int8 must track the K
            // cache's per-channel dynamic range (a single head-level max is ~8x
            // coarser than fp8's per-group scale and loses accuracy).
            // PSPKV_SCALE_PER_GROUP_FP8 opts fp8 into the same layout; the
            // tensor-core kernels then have to apply the scale per group.
            // Mixed per-group tables always use per-group scales (the mixed
            // decode path reads one scale per group).
            scale = max_abs[m_base + idx] / psp_kv_fp_max(fmt);
        } else {
            // fp8: broadcast the head's max-abs across its groups so the
            // tensor-core kernels (which apply one scale per block+head) read a
            // consistent scale from group 0.
            const int group = idx % num_groups;
            const int head_base = idx - group;
            float m = 0.0f;
            for (int g = 0; g < num_groups; ++g)
                m = fmaxf(m, max_abs[m_base + head_base + g]);
            scale = m / psp_kv_fp_max(fmt);
        }
        if (scale < 1e-8f) scale = 1.0f;  // all-zero block: avoid zero scale
        scale_table[s_base + idx] = scale;
    };

    const int vb = num_blocks * stride;
    const int k_fmt = (k_fmt_table != nullptr) ? (int)k_fmt_table[idx]
                                               : psp_kv_fmt_k(packed);
    finalize(k_fmt, 0, 0);                         // K
    finalize(psp_kv_fmt_v(packed), vb, vb);        // V
}

// Decode finalize: only refreshes a scale when that operand's max-abs was
// estimated this step (non-zero); already-derived blocks keep their scale.
__global__ void finalize_block_scales_decode_kernel(
    const float* __restrict__ max_abs,             // [2, num_blocks, num_kv_heads, num_groups] (K | V)
    const uint8_t* __restrict__ precision_table,   // [num_blocks] packed
    const uint8_t* __restrict__ k_fmt_table,       // [num_blocks, kv_heads, groups] or nullptr
    float* __restrict__ scale_table,               // [2, num_blocks, num_kv_heads, num_groups] (K | V)
    int num_blocks, int num_kv_heads, int head_dim, int per_group_fp8)
{
    const int num_groups = psp_kv_num_groups(head_dim);
    const int stride = num_kv_heads * num_groups;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks * stride) return;

    int block_id = idx / stride;
    int packed = static_cast<int>(precision_table[block_id]);

    auto finalize_one = [&](int fmt, int m_base, int s_base) {
        float scale;
        if (fmt == 0) {
            float m = max_abs[m_base + idx];
            if (m == 0.0f) return;  // not estimated this step: keep existing scale
            scale = 1.0f;
        } else if (fmt == 3 || fmt == 4 || per_group_fp8 || k_fmt_table != nullptr) {
            // fp4/int8: per-scale-group (16-dim) scale.
            float m = max_abs[m_base + idx];
            if (m == 0.0f) return;
            scale = m / psp_kv_fp_max(fmt);
        } else {
            const int group = idx % num_groups;
            const int head_base = idx - group;
            float m = 0.0f;
            for (int g = 0; g < num_groups; ++g)
                m = fmaxf(m, max_abs[m_base + head_base + g]);
            if (m == 0.0f) return;  // not estimated this step
            scale = m / psp_kv_fp_max(fmt);
        }
        if (scale < 1e-8f) scale = 1.0f;
        scale_table[s_base + idx] = scale;
    };

    const int vb = num_blocks * stride;
    const int k_fmt = (k_fmt_table != nullptr) ? (int)k_fmt_table[idx]
                                               : psp_kv_fmt_k(packed);
    finalize_one(k_fmt, 0, 0);
    finalize_one(psp_kv_fmt_v(packed), vb, vb);
}

// ---------------------------------------------------------------------------
// Pass 2b (optional): derive per-block precision from the max-abs magnitude.
// Reuses the Pass-1 max_abs (no separate Torch reduction): maps the worst-head
// max-abs to lossless/fp8/fp4 via a logarithmic threshold, writing
// precision_table. Mirrors _derive_precision_from_scratch in the model runner.
// ---------------------------------------------------------------------------
__global__ void derive_precision_kernel(
    const float* __restrict__ max_abs,        // [2, num_blocks, num_kv_heads, num_groups] (K | V)
    uint8_t* __restrict__ precision_table,    // [num_blocks] packed k_fmt | (v_fmt << 2)
    int num_blocks, int num_kv_heads, int head_dim, int k_default, int v_default,
    int k_cap_fmt, float E)
{
    int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= num_blocks) return;

    const int num_groups = psp_kv_num_groups(head_dim);
    const float fp_max = 240.0f; // fp8 e4m3 max finite

    auto derive = [&](int base, int default_kv) -> uint8_t {
        float m = 0.0f;
        for (int h = 0; h < num_kv_heads; ++h) {
            for (int g = 0; g < num_groups; ++g) {
                m = fmaxf(m, max_abs[base + (block_id * num_kv_heads + h) * num_groups + g]);
            }
        }
        float required_bits = log2f(fmaxf(m, 1e-12f) / (E * fp_max));
        if (m == 0.0f) {
            return static_cast<uint8_t>(default_kv);
        } else if (required_bits > 1.0f) {
            return 1;  // fp8 e4m3
        } else {
            return 3;  // fp4 e2m1
        }
    };

    const int vb = num_blocks * num_kv_heads * num_groups;
    const uint8_t k_derived = derive(0, k_default);
    // k_cap_fmt is the widest K format the page geometry reserved room for; a
    // wider assignment would overrun the block's K region into V.
    const uint8_t k_prec = (k_cap_fmt == 3) ? 3 : k_derived;
    // V stays fp4. Upgrading V to fp8 would double its bytes per element, but
    // the page geometry (block_offsets) reserves only 0.5 B/elem for V, so a
    // wider V block would overrun into the next block's K region.
    (void)vb;
    const uint8_t v_prec = 3;
    precision_table[block_id] = k_prec | (v_prec << 2);
}

// ---------------------------------------------------------------------------
// Decode derive: like derive_precision_kernel but only OVERWRITES a block when
// its max-abs was actually estimated (non-zero). Blocks the estimate skipped
// (already-derived blocks, or non-first-token decode steps) keep their format.
// ---------------------------------------------------------------------------
__global__ void derive_precision_decode_kernel(
    const float* __restrict__ max_abs,     // [2, num_blocks, num_kv_heads, num_groups] (K | V)
    uint8_t* __restrict__ precision_table, // [num_blocks] packed k_fmt | (v_fmt << 2)
    int num_blocks, int num_kv_heads, int head_dim, int k_default, int v_default,
    int k_cap_fmt, float E)
{
    int block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id >= num_blocks) return;

    const int num_groups = psp_kv_num_groups(head_dim);
    const float fp_max = 240.0f;

    auto worst = [&](int base) {
        float m = 0.0f;
        for (int h = 0; h < num_kv_heads; ++h)
            for (int g = 0; g < num_groups; ++g)
                m = fmaxf(m, max_abs[base + (block_id * num_kv_heads + h) * num_groups + g]);
        return m;
    };
    // k_cap_fmt is the widest K format the page geometry reserved; V's budget is
    // always 0.5 B/elem, so V stays fp4 (a wider V would overrun into the next
    // block's K region).
    auto derive_k = [&](float m) -> uint8_t {
        if (k_cap_fmt == 3) return 3;
        float required_bits = log2f(fmaxf(m, 1e-12f) / (E * fp_max));
        return (required_bits > 1.0f) ? 1 : 3;  // fp8 e4m3 : fp4 e2m1
    };

    const int vb = num_blocks * num_kv_heads * num_groups;
    const float mk = worst(0);
    const float mv = worst(vb);
    // Skip blocks whose max-abs was not estimated this step (keep existing).
    if (mk == 0.0f && mv == 0.0f) return;
    // Decode blocks keep their K precision: changing a block's K byte size
    // would shift its V region and misalign the tokens already written.
    const uint8_t k_prec = psp_kv_fmt_k(precision_table[block_id]);
    (void)derive_k;  // V stays fp4: the page reserves only 0.5 B/elem for it
    const uint8_t v_prec = (mv == 0.0f) ? psp_kv_fmt_v(precision_table[block_id]) : 3;
    precision_table[block_id] = k_prec | (v_prec << 2);
}

// ---------------------------------------------------------------------------
// Pass 3: quantize each token's K/V with the per-block scale and scatter.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void quantize_and_scatter_kernel(
    const scalar_t* __restrict__ prefill_scratch,  // [num_tokens, 2, num_kv_heads, head_dim]
    uint8_t* __restrict__ key_cache,           // byte buffer
    uint8_t* __restrict__ value_cache,         // byte buffer
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const uint8_t* __restrict__ precision_table,  // [num_blocks] (0=lossless, 1=e4m3, 2=e5m2, 3=fp4)
    const uint8_t* __restrict__ k_fmt_table,      // [num_blocks, kv_heads, groups] or nullptr
    const int32_t* __restrict__ k_row_offsets,    // [num_blocks, kv_heads + 1] or nullptr
    const uint32_t* __restrict__ block_offsets,   // [2 * num_blocks] byte offsets (K | V)
    const float* __restrict__ scale_table,     // [2 * num_blocks, num_kv_heads] (K | V)
    int num_tokens, int num_kv_heads, int block_size, int head_dim,
    int num_blocks, int format_generation)
{
    // One thread per (token, head, scale-group): each thread quantizes one
    // PSP_KV_SCALE_GROUP-wide slice of a row pair with that group's scale.
    const int num_groups = psp_kv_num_groups(head_dim);
    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = global_tid / (num_kv_heads * num_groups);
    const int h = (global_tid / num_groups) % num_kv_heads;
    const int group = global_tid % num_groups;
    if (token >= num_tokens) return;

    const int64_t slot = slot_mapping[token];
    // Padded batch entries (dummy runs, CUDA-graph capture) carry
    // PAD_SLOT_ID=-1 and must not be written into a block.
    if (slot < 0) return;
    const int block_id = static_cast<int>(slot / block_size);
    const int block_offset = static_cast<int>(slot % block_size);
    const int packed = static_cast<int>(precision_table[block_id]);
    const int64_t gidx = ((int64_t)block_id * num_kv_heads + h) * num_groups + group;
    const int k_fmt = (k_fmt_table != nullptr) ? (int)k_fmt_table[gidx]
                                               : psp_kv_fmt_k(packed);
    const int v_fmt = psp_kv_fmt_v(packed);

    auto bytes_per_head = [&](int fmt) -> int {
        if (fmt == 0)      return block_size * head_dim * (int)sizeof(scalar_t);
        else if (fmt == 3) return block_size * head_dim / 2;
        else               return block_size * head_dim;
    };
    auto bytes_per_row = [&](int fmt) -> int {
        if (fmt == 0)      return head_dim * (int)sizeof(scalar_t);
        else if (fmt == 3) return head_dim / 2;
        else               return head_dim;
    };

    const int k_block_bytes = bytes_per_head(k_fmt);
    const int v_block_bytes = bytes_per_head(v_fmt);
    // Mixed per-group tables keep fp8-width slots in fixed mode (fp4 groups
    // use the low nibble of each byte), so the row stride never changes.
    const int k_row_bytes = (k_fmt_table != nullptr) ? head_dim : bytes_per_row(k_fmt);

    const int64_t hh = (int64_t)num_blocks * num_kv_heads * num_groups;

    const int elem_base = group * PSP_KV_SCALE_GROUP;
    const scalar_t* k_row = prefill_scratch +
        ((static_cast<int64_t>(token) * 2 + 0) * num_kv_heads + h) * head_dim + elem_base;
    const scalar_t* v_row = prefill_scratch +
        ((static_cast<int64_t>(token) * 2 + 1) * num_kv_heads + h) * head_dim + elem_base;

    // Use the stored per-group scale; for a fresh block (scale 0) fall back to
    // an on-the-fly scale from this group's magnitude so decode-like steps
    // (speculative verify) don't quantize with scale 0.
    auto compute_scale = [&](const scalar_t* row, int fmt) -> float {
        if (fmt == 0) return 1.0f;
        float m = 0.0f;
        for (int i = 0; i < PSP_KV_SCALE_GROUP; ++i) m = fmaxf(m, fabsf(psp_to_float(row[i])));
        float s = m / psp_kv_fp_max(fmt);
        return (s < 1e-8f) ? 1.0f : s;
    };
    const float k_scale_stored = scale_table[gidx];
    const float v_scale_stored = scale_table[hh + gidx];
    const float k_scale = (k_scale_stored > 1e-8f) ? k_scale_stored : compute_scale(k_row, k_fmt);
    const float v_scale = (v_scale_stored > 1e-8f) ? v_scale_stored : compute_scale(v_row, v_fmt);

#if PSP_KV_TOKEN_MAJOR
    const int v_row_idx = block_offset * num_kv_heads + h;
    uint8_t* k_out;
    if (k_row_offsets != nullptr) {
        const int32_t* ro = k_row_offsets + (size_t)block_id * (num_kv_heads + 1);
        k_out = key_cache + block_offsets[block_id]
              + (size_t)block_offset * ro[num_kv_heads] + ro[h];
    } else {
        k_out = key_cache + block_offsets[block_id]
              + (size_t)v_row_idx * k_row_bytes;
    }
    uint8_t* v_out = value_cache + block_offsets[num_blocks + block_id];
#else
    const int v_row_idx = block_offset;
    uint8_t* k_out;
    if (k_row_offsets != nullptr) {
        const int32_t* ro = k_row_offsets + (size_t)block_id * (num_kv_heads + 1);
        k_out = key_cache + block_offsets[block_id]
              + (size_t)block_offset * ro[num_kv_heads] + ro[h];
    } else {
        k_out = key_cache + block_offsets[block_id]
              + (size_t)h * k_block_bytes
              + block_offset * k_row_bytes;
    }
    uint8_t* v_out = value_cache + block_offsets[num_blocks + block_id]
                   + (size_t)h * v_block_bytes;
#endif

    // Packed layout: the group's byte offset is the running sum of the
    // preceding groups' packed widths (fp4 = 8 bytes, others = 16).
    int group_off = elem_base;
    if (k_row_offsets != nullptr) {
        group_off = 0;
        const uint8_t* row_fmts = k_fmt_table
            + ((int64_t)block_id * num_kv_heads + h) * num_groups;
        for (int g2 = 0; g2 < group; ++g2) {
            group_off += (row_fmts[g2] == 3) ? (PSP_KV_SCALE_GROUP / 2)
                                             : PSP_KV_SCALE_GROUP;
        }
    }
    if (k_fmt == 3 && k_fmt_table != nullptr) {
        if (k_row_offsets != nullptr) {
            // Packed fp4: two elems per byte (low nibble = even elem).
            for (int i = 0; i < PSP_KV_SCALE_GROUP / 2; ++i) {
                const uint8_t c0 = quantize_fp4_e2m1(
                    psp_to_float(k_row[2 * i]) / k_scale);
                const uint8_t c1 = quantize_fp4_e2m1(
                    psp_to_float(k_row[2 * i + 1]) / k_scale);
                k_out[group_off + i] = (uint8_t)((c1 << 4) | c0);
            }
        } else {
            // Fixed-mode 1-byte slot: store the low nibble.
            for (int i = 0; i < PSP_KV_SCALE_GROUP; ++i)
                k_out[elem_base + i] = quantize_fp4_e2m1(
                    psp_to_float(k_row[i]) / k_scale);
        }
    } else {
        switch (k_fmt) {
            case 0: psp_quantize_row_k<scalar_t, 0>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            case 1: psp_quantize_row_k<scalar_t, 1>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            case 2: psp_quantize_row_k<scalar_t, 2>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            case 4: psp_quantize_row_k<scalar_t, 4>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            default: psp_quantize_row_k<scalar_t, 3>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
        }
    }
    switch (v_fmt) {
        case 0: psp_quantize_row_v<scalar_t, 0>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        case 1: psp_quantize_row_v<scalar_t, 1>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        case 2: psp_quantize_row_v<scalar_t, 2>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        case 4: psp_quantize_row_v<scalar_t, 4>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        default: psp_quantize_row_v<scalar_t, 3>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
    }
}

// ---------------------------------------------------------------------------
// Launch
// ---------------------------------------------------------------------------
template <typename scalar_t>
void launch_quantize_and_scatter(
    const scalar_t* prefill_scratch,
    uint8_t* key_cache,
    uint8_t* value_cache,
    const int64_t* slot_mapping,
    const uint8_t* precision_table,
    const uint8_t* k_fmt_table,   // [num_blocks, kv_heads, groups] or nullptr
    const int32_t* k_row_offsets, // [num_blocks, kv_heads + 1] or nullptr
    const uint32_t* block_offsets,
    float* scale_table,
    float* max_abs,   // temp [num_blocks, num_kv_heads] workspace (zeroed)
    int num_tokens, int num_blocks, int num_kv_heads, int block_size, int head_dim,
    int format_generation, cudaStream_t stream)
{
    const int threads = 256;
    // The estimate and the quantize use one thread per (token, head, group).
    const int num_groups = psp_kv_num_groups(head_dim);
    const int pair_blocks =
        ((int64_t)num_tokens * num_kv_heads * num_groups + threads - 1) / threads;
    const int scale_blocks =
        (num_blocks * num_kv_heads * num_groups + threads - 1) / threads;

    // ---- temporary per-kernel timing (env PSPKV_TIME_QUANT=1) ----
    static int quant_calls = 0;
    static float acc_estimate = 0.f, acc_finalize = 0.f, acc_quant = 0.f;
    const bool do_time = (getenv("PSPKV_TIME_QUANT") != nullptr);
    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    if (do_time) {
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0, stream);
    }

    estimate_block_scales_kernel<scalar_t><<<pair_blocks, threads, 0, stream>>>(
        prefill_scratch, slot_mapping, precision_table, max_abs,
        num_tokens, num_kv_heads, block_size, head_dim, num_blocks);

    if (do_time) {
        cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); acc_estimate += ms;
        cudaEventRecord(e0, stream);
    }

    const int per_group_fp8 = (getenv("PSPKV_SCALE_PER_GROUP_FP8") != nullptr) ? 1 : 0;
    finalize_block_scales_kernel<<<scale_blocks, threads, 0, stream>>>(
        max_abs, precision_table, k_fmt_table, scale_table, num_blocks,
        num_kv_heads, head_dim, per_group_fp8);

    if (do_time) {
        cudaEventRecord(e2, stream); cudaEventSynchronize(e2);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e2); acc_finalize += ms;
        cudaEventRecord(e0, stream);
    }

    quantize_and_scatter_kernel<scalar_t><<<pair_blocks, threads, 0, stream>>>(
        prefill_scratch, key_cache, value_cache, slot_mapping, precision_table,
        k_fmt_table, k_row_offsets, block_offsets, scale_table, num_tokens,
        num_kv_heads, block_size, head_dim, num_blocks, format_generation);

    if (do_time) {
        cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); acc_quant += ms;
        quant_calls++;
        if (quant_calls % 36 == 0) {
            fprintf(stderr, "[quant-time] estimate=%.3fms finalize=%.3fms quant=%.3fms over %d layers\n",
                    acc_estimate, acc_finalize, acc_quant, quant_calls);
            acc_estimate = acc_finalize = acc_quant = 0.f;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("[quantize-scatter] CUDA error: %s (num_tokens=%d num_blocks=%d block_size=%d head_dim=%d)\n",
               cudaGetErrorString(err), num_tokens, num_blocks, block_size, head_dim);
    }
}

// Scatter-only variant: quantize the scratch with the EXISTING precision/scale
// (on-the-fly scale for fresh blocks) and scatter. No estimate/finalize pass,
// so decode-like multi-token steps (speculative verify) don't clobber the
// accepted blocks' already-finalized scale.
template <typename scalar_t>
void launch_quantize_scatter_multi(
    const scalar_t* prefill_scratch,
    uint8_t* key_cache,
    uint8_t* value_cache,
    const int64_t* slot_mapping,
    const uint8_t* precision_table,
    const uint32_t* block_offsets,
    const float* scale_table,
    int num_tokens, int num_blocks, int num_kv_heads, int block_size, int head_dim,
    int format_generation, cudaStream_t stream)
{
    const int threads = 256;
    const int num_groups = psp_kv_num_groups(head_dim);
    const int pair_blocks =
        ((int64_t)num_tokens * num_kv_heads * num_groups + threads - 1) / threads;
    quantize_and_scatter_kernel<scalar_t><<<pair_blocks, threads, 0, stream>>>(
        prefill_scratch, key_cache, value_cache, slot_mapping, precision_table,
        nullptr, nullptr, block_offsets, scale_table, num_tokens, num_kv_heads,
        block_size, head_dim, num_blocks, format_generation);
}

template void launch_quantize_scatter_multi<half>(
    const half*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint32_t*,
    const float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_scatter_multi<__nv_bfloat16>(
    const __nv_bfloat16*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint32_t*,
    const float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_scatter_multi<float>(
    const float*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint32_t*,
    const float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_scatter_multi<__nv_fp8_e4m3>(
    const __nv_fp8_e4m3*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint32_t*,
    const float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_scatter_multi<__nv_fp8_e5m2>(
    const __nv_fp8_e5m2*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint32_t*,
    const float*, int, int, int, int, int, int, cudaStream_t);

template void launch_quantize_and_scatter<half>(
    const half*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint8_t*,
    const int32_t*, const uint32_t*, float*, float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_and_scatter<__nv_bfloat16>(
    const __nv_bfloat16*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint8_t*,
    const int32_t*, const uint32_t*, float*, float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_and_scatter<float>(
    const float*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint8_t*,
    const int32_t*, const uint32_t*, float*, float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_and_scatter<__nv_fp8_e4m3>(
    const __nv_fp8_e4m3*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint8_t*,
    const int32_t*, const uint32_t*, float*, float*, int, int, int, int, int, int, cudaStream_t);
template void launch_quantize_and_scatter<__nv_fp8_e5m2>(
    const __nv_fp8_e5m2*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*, const uint8_t*,
    const int32_t*, const uint32_t*, float*, float*, int, int, int, int, int, int, cudaStream_t);

// Fused precision derivation: Pass-1 max-abs + the derive kernel. Writes the
// per-block precision_table (no separate Torch pass in the model runner).
template <typename scalar_t>
void launch_derive_precision(
    const scalar_t* prefill_scratch,
    const int64_t* slot_mapping,
    uint8_t* precision_table,
    float* max_abs,
    int num_tokens, int num_blocks, int num_kv_heads, int block_size, int head_dim,
    int k_default, int v_default, int k_cap_fmt, float E, cudaStream_t stream)
{
    const int threads = 256;
    const int num_groups = psp_kv_num_groups(head_dim);
    const int pair_blocks = ((int64_t)num_tokens * num_kv_heads * num_groups + threads - 1) / threads;
    const int block_blocks = (num_blocks + threads - 1) / threads;

    estimate_block_scales_kernel<scalar_t><<<pair_blocks, threads, 0, stream>>>(
        prefill_scratch, slot_mapping, precision_table, max_abs,
        num_tokens, num_kv_heads, block_size, head_dim, num_blocks);
    derive_precision_kernel<<<block_blocks, threads, 0, stream>>>(
        max_abs, precision_table, num_blocks, num_kv_heads, head_dim, k_default,
        v_default, k_cap_fmt, E);
}

template void launch_derive_precision<half>(
    const half*, const int64_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision<__nv_bfloat16>(
    const __nv_bfloat16*, const int64_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision<float>(
    const float*, const int64_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision<__nv_fp8_e4m3>(
    const __nv_fp8_e4m3*, const int64_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision<__nv_fp8_e5m2>(
    const __nv_fp8_e5m2*, const int64_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);

// Per-group precision derivation: one thread per (block, head, group) writes
// k_fmt_table from the per-group K maxima the estimate kernel already computes
// (Pass-1 unchanged). The block-level table keeps the uniform default; the
// mixed flag comes from the k_fmt_table itself.
__global__ void derive_precision_groups_kernel(
    const float* __restrict__ max_abs,         // [2, blocks, kv, groups] (K | V)
    uint8_t* __restrict__ precision_table,     // [num_blocks] (uniform default kept)
    uint8_t* __restrict__ k_fmt_table,         // [blocks, kv, groups] (in/out)
    int num_blocks, int num_kv_heads, int head_dim,
    int k_default, int v_default, int k_cap_fmt, float E)
{
    const int num_groups = psp_kv_num_groups(head_dim);
    const int stride = num_kv_heads * num_groups;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks * stride) return;
    const int block_id = idx / stride;
    const int h = (idx / num_groups) % num_kv_heads;
    const int g = idx % num_groups;
    const float m = max_abs[idx];  // K region is the first half
    uint8_t k_derived;
    if (m == 0.0f) {
        k_derived = static_cast<uint8_t>(k_default);
    } else {
        const float required_bits = log2f(fmaxf(m, 1e-12f) / (E * 240.0f));
        k_derived = (required_bits > 1.0f) ? 1 : 3;  // fp8 e4m3 : fp4 e2m1
    }
    k_fmt_table[idx] = (k_cap_fmt == 3) ? 3 : k_derived;
    // Keep the block table on the uniform default (K=1, V=fp4); the mixed
    // flag comes from the k_fmt_table itself.
    if (h == 0 && g == 0) {
        precision_table[block_id] =
            static_cast<uint8_t>((k_default & 3) | ((v_default & 3) << 2));
    }
}

template <typename scalar_t>
void launch_derive_precision_groups(
    const scalar_t* prefill_scratch,
    const int64_t* slot_mapping,
    uint8_t* precision_table,
    uint8_t* k_fmt_table,
    float* max_abs,
    int num_tokens, int num_blocks, int num_kv_heads, int block_size, int head_dim,
    int k_default, int v_default, int k_cap_fmt, float E, cudaStream_t stream)
{
    const int threads = 256;
    const int num_groups = psp_kv_num_groups(head_dim);
    const int pair_blocks = ((int64_t)num_tokens * num_kv_heads * num_groups + threads - 1) / threads;
    const int group_blocks = (num_blocks * num_kv_heads * num_groups + threads - 1) / threads;

    estimate_block_scales_kernel<scalar_t><<<pair_blocks, threads, 0, stream>>>(
        prefill_scratch, slot_mapping, precision_table, max_abs,
        num_tokens, num_kv_heads, block_size, head_dim, num_blocks);
    derive_precision_groups_kernel<<<group_blocks, threads, 0, stream>>>(
        max_abs, precision_table, k_fmt_table, num_blocks, num_kv_heads,
        head_dim, k_default, v_default, k_cap_fmt, E);
}

template void launch_derive_precision_groups<half>(
    const half*, const int64_t*, uint8_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_groups<__nv_bfloat16>(
    const __nv_bfloat16*, const int64_t*, uint8_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_groups<float>(
    const float*, const int64_t*, uint8_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_groups<__nv_fp8_e4m3>(
    const __nv_fp8_e4m3*, const int64_t*, uint8_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_groups<__nv_fp8_e5m2>(
    const __nv_fp8_e5m2*, const int64_t*, uint8_t*, uint8_t*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);

// Packed-fp4 K layout: compute the per-(block, head) K row byte offsets from
// the per-group formats. fp4 groups occupy PSP_KV_SCALE_GROUP/2 packed bytes
// (2 elems/byte); every other format keeps PSP_KV_SCALE_GROUP bytes. Entry
// (b, h) is the byte offset of head h's row inside the block's K section;
// entry (b, num_kv_heads) is the per-token row stride.
__global__ void compute_k_row_offsets_kernel(
    const uint8_t* __restrict__ k_fmt_table,   // [blocks, kv, groups]
    int32_t* __restrict__ k_row_offsets,       // [blocks, kv + 1]
    int num_blocks, int num_kv_heads, int head_dim)
{
    const int num_groups = psp_kv_num_groups(head_dim);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks * num_kv_heads) return;
    const int b = idx / num_kv_heads;
    const int h = idx % num_kv_heads;
    auto row_bytes = [&](int hh) -> int {
        int total = 0;
        for (int g = 0; g < num_groups; ++g) {
            const int fmt = (int)k_fmt_table[(b * num_kv_heads + hh) * num_groups + g];
            total += (fmt == 3) ? (PSP_KV_SCALE_GROUP / 2) : PSP_KV_SCALE_GROUP;
        }
        return total;
    };
    int offset = 0;
    for (int hh = 0; hh < h; ++hh) offset += row_bytes(hh);
    k_row_offsets[b * (num_kv_heads + 1) + h] = offset;
    if (h == 0) {
        int total = 0;
        for (int hh = 0; hh < num_kv_heads; ++hh) total += row_bytes(hh);
        k_row_offsets[b * (num_kv_heads + 1) + num_kv_heads] = total;
    }
}

void launch_compute_k_row_offsets(
    const uint8_t* k_fmt_table, int32_t* k_row_offsets,
    int num_blocks, int num_kv_heads, int head_dim, cudaStream_t stream)
{
    const int threads = 256;
    const int blocks = (num_blocks * num_kv_heads + threads - 1) / threads;
    compute_k_row_offsets_kernel<<<blocks, threads, 0, stream>>>(
        k_fmt_table, k_row_offsets, num_blocks, num_kv_heads, head_dim);
}

// Decode derive: estimate the first-token max-abs, derive the block precision,
// and finalize the block's scale so the following quantize_single_token sees a
// consistent (precision, scale) pair. Reuses the prefill derive + finalize.
template <typename scalar_t>
void launch_derive_precision_decode(
    const scalar_t* key, const scalar_t* value,
    const int64_t* slot_mapping,
    uint8_t* precision_table, float* scale_table, float* max_abs,
    int num_tokens, int num_blocks, int num_kv_heads, int block_size, int head_dim,
    int k_default, int v_default, int k_cap_fmt, float E, cudaStream_t stream)
{
    const int threads = 256;
    const int num_groups = psp_kv_num_groups(head_dim);
    const int pair_blocks = ((int64_t)num_tokens * num_kv_heads * num_groups + threads - 1) / threads;
    const int block_blocks = (num_blocks + threads - 1) / threads;
    const int scale_blocks = (num_blocks * num_kv_heads * num_groups + threads - 1) / threads;

    estimate_decode_block_scales_kernel<scalar_t><<<pair_blocks, threads, 0, stream>>>(
        key, value, slot_mapping, max_abs,
        num_tokens, num_kv_heads, block_size, head_dim, num_blocks);
    derive_precision_decode_kernel<<<block_blocks, threads, 0, stream>>>(
        max_abs, precision_table, num_blocks, num_kv_heads, head_dim, k_default,
        v_default, k_cap_fmt, E);
    const int per_group_fp8_d = (getenv("PSPKV_SCALE_PER_GROUP_FP8") != nullptr) ? 1 : 0;
    finalize_block_scales_decode_kernel<<<scale_blocks, threads, 0, stream>>>(
        max_abs, precision_table, nullptr, scale_table, num_blocks, num_kv_heads,
        head_dim, per_group_fp8_d);
}

template void launch_derive_precision_decode<half>(
    const half*, const half*, const int64_t*, uint8_t*, float*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_decode<__nv_bfloat16>(
    const __nv_bfloat16*, const __nv_bfloat16*, const int64_t*, uint8_t*, float*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_decode<float>(
    const float*, const float*, const int64_t*, uint8_t*, float*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_decode<__nv_fp8_e4m3>(
    const __nv_fp8_e4m3*, const __nv_fp8_e4m3*, const int64_t*, uint8_t*, float*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);
template void launch_derive_precision_decode<__nv_fp8_e5m2>(
    const __nv_fp8_e5m2*, const __nv_fp8_e5m2*, const int64_t*, uint8_t*, float*, float*, int, int, int, int, int, int, int, int, float, cudaStream_t);

// Quantize + scatter a single decode token using the block's EXISTING scale
// (no scale estimation: the prefill already populated scale_table). The key and
// value are passed separately (no host-side stack) so the hot decode write-back
// path avoids a tensor allocation.
template <typename scalar_t>
__global__ void quantize_single_token_kernel(
    const scalar_t* __restrict__ key,       // [num_tokens, num_kv_heads, head_dim]
    const scalar_t* __restrict__ value,     // [num_tokens, num_kv_heads, head_dim]
    uint8_t* __restrict__ key_cache, uint8_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,   // [num_tokens]
    const uint8_t* __restrict__ precision_table,
    const uint8_t* __restrict__ k_fmt_table,    // [num_blocks, kv_heads, groups] or nullptr
    const int32_t* __restrict__ k_row_offsets,  // [num_blocks, kv_heads + 1] or nullptr
    const uint32_t* __restrict__ block_offsets,
    float* __restrict__ scale_table,
    int num_tokens, int num_kv_heads, int block_size, int head_dim, int num_blocks)
{
    const int num_groups = psp_kv_num_groups(head_dim);
    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = global_tid / (num_kv_heads * num_groups);
    const int h = (global_tid / num_groups) % num_kv_heads;
    const int group = global_tid % num_groups;
    if (token >= num_tokens) return;

    const int64_t slot = slot_mapping[token];
    // Padded batch entries (dummy runs, CUDA-graph capture) carry
    // PAD_SLOT_ID=-1 and must not be written into a block.
    if (slot < 0) return;
    const int block_id = static_cast<int>(slot / block_size);
    const int block_offset = static_cast<int>(slot % block_size);
    const int packed = static_cast<int>(precision_table[block_id]);
    const int64_t gidx = ((int64_t)block_id * num_kv_heads + h) * num_groups + group;
    const int k_fmt = (k_fmt_table != nullptr) ? (int)k_fmt_table[gidx]
                                               : psp_kv_fmt_k(packed);
    const int v_fmt = psp_kv_fmt_v(packed);

    auto bytes_per_head = [&](int fmt) -> int {
        if (fmt == 0)      return block_size * head_dim * (int)sizeof(scalar_t);
        else if (fmt == 3) return block_size * head_dim / 2;
        else               return block_size * head_dim;
    };
    auto bytes_per_row = [&](int fmt) -> int {
        if (fmt == 0)      return head_dim * (int)sizeof(scalar_t);
        else if (fmt == 3) return head_dim / 2;
        else               return head_dim;
    };

    const int k_block_bytes = bytes_per_head(k_fmt);
    const int v_block_bytes = bytes_per_head(v_fmt);
    // Mixed per-group tables keep fp8-width slots in fixed mode.
    const int k_row_bytes = (k_fmt_table != nullptr) ? head_dim : bytes_per_row(k_fmt);

    const int64_t hh = (int64_t)num_blocks * num_kv_heads * num_groups;
    const int elem_base = group * PSP_KV_SCALE_GROUP;
    const scalar_t* k_row = key + ((size_t)token * num_kv_heads + h) * head_dim + elem_base;
    const scalar_t* v_row = value + ((size_t)token * num_kv_heads + h) * head_dim + elem_base;

    // A freshly-allocated decode block has a sentinel scale in scale_table: 0.0
    // (never derived), or 1.0 (the prefill finalize's fp8-safe "unscaled"
    // default, which is wrong for the integer formats). Fall back to an
    // on-the-fly scale so the first token of a new block isn't quantized with a
    // wrong scale, and WRITE it back so the attention kernel (which reads the
    // scale_table) sees it. This removes the Python-side _write_int_decode_scales
    // torch-op pass for the integer formats. int8 (FMT=4) and int4 (FMT=3) both
    // use a per-scale-group (16-dim) scale so the K cache's per-channel dynamic
    // range is tracked (int8 is otherwise ~8x coarser than fp8's per-group scale
    // and loses accuracy).
    auto compute_scale_group = [&](const scalar_t* row, int fmt) -> float {
        if (fmt == 0) return 1.0f;  // lossless: no scaling
        float m = 0.0f;
        for (int i = 0; i < PSP_KV_SCALE_GROUP; ++i) m = fmaxf(m, fabsf(psp_to_float(row[i])));
        float s = m / psp_kv_fp_max(fmt);
        return (s < 1e-8f) ? 1.0f : s;
    };
    const float k_scale_stored = scale_table[gidx];
    const float v_scale_stored = scale_table[hh + gidx];
    const bool k_int = (k_fmt == 3 || k_fmt == 4);
    const bool v_int = (v_fmt == 3 || v_fmt == 4);
    // A block's scale must stay fixed once it holds tokens: rewriting it would
    // re-scale everything already quantized into that block. Only the token at
    // offset 0 can be the block's first write, so it alone may compute and
    // persist a fresh scale. Inferring freshness from the stored value (0.0 or
    // a 1.0 sentinel) is unsound: a legitimate scale can be exactly 1.0, and a
    // mid-block token then rescaled the whole block from one token's magnitude.
    const bool first_in_block = (block_offset == 0);
    const bool k_fresh = first_in_block && (k_int || k_scale_stored < 1e-8f);
    const bool v_fresh = first_in_block && (v_int || v_scale_stored < 1e-8f);
    const float k_scale = k_fresh ? compute_scale_group(k_row, k_fmt) : k_scale_stored;
    const float v_scale = v_fresh ? compute_scale_group(v_row, v_fmt) : v_scale_stored;
    // Persist the freshly-computed integer scale. int8 and int4 both write the
    // per-scale-group value for this group.
    if (k_fresh && k_int) scale_table[gidx] = k_scale;
    if (v_fresh && v_int) scale_table[hh + gidx] = v_scale;
#if PSP_KV_TOKEN_MAJOR
    const int v_row_idx = block_offset * num_kv_heads + h;
    uint8_t* k_out;
    if (k_row_offsets != nullptr) {
        const int32_t* ro = k_row_offsets + (size_t)block_id * (num_kv_heads + 1);
        k_out = key_cache + block_offsets[block_id]
              + (size_t)block_offset * ro[num_kv_heads] + ro[h];
    } else {
        k_out = key_cache + block_offsets[block_id]
              + (size_t)v_row_idx * k_row_bytes;
    }
    uint8_t* v_out = value_cache + block_offsets[num_blocks + block_id];
#else
    const int v_row_idx = block_offset;
    uint8_t* k_out;
    if (k_row_offsets != nullptr) {
        const int32_t* ro = k_row_offsets + (size_t)block_id * (num_kv_heads + 1);
        k_out = key_cache + block_offsets[block_id]
              + (size_t)block_offset * ro[num_kv_heads] + ro[h];
    } else {
        k_out = key_cache + block_offsets[block_id]
              + (size_t)h * k_block_bytes
              + block_offset * k_row_bytes;
    }
    uint8_t* v_out = value_cache + block_offsets[num_blocks + block_id]
                   + (size_t)h * v_block_bytes;
#endif

    int group_off = elem_base;
    if (k_row_offsets != nullptr) {
        group_off = 0;
        const uint8_t* row_fmts = k_fmt_table
            + ((int64_t)block_id * num_kv_heads + h) * num_groups;
        for (int g2 = 0; g2 < group; ++g2) {
            group_off += (row_fmts[g2] == 3) ? (PSP_KV_SCALE_GROUP / 2)
                                             : PSP_KV_SCALE_GROUP;
        }
    }
    if (k_fmt == 3 && k_fmt_table != nullptr) {
        if (k_row_offsets != nullptr) {
            // Packed fp4: two elems per byte (low nibble = even elem).
            for (int i = 0; i < PSP_KV_SCALE_GROUP / 2; ++i) {
                const uint8_t c0 = quantize_fp4_e2m1(
                    psp_to_float(k_row[2 * i]) / k_scale);
                const uint8_t c1 = quantize_fp4_e2m1(
                    psp_to_float(k_row[2 * i + 1]) / k_scale);
                k_out[group_off + i] = (uint8_t)((c1 << 4) | c0);
            }
        } else {
            for (int i = 0; i < PSP_KV_SCALE_GROUP; ++i)
                k_out[elem_base + i] = quantize_fp4_e2m1(
                    psp_to_float(k_row[i]) / k_scale);
        }
    } else {
        switch (k_fmt) {
            case 0: psp_quantize_row_k<scalar_t, 0>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            case 1: psp_quantize_row_k<scalar_t, 1>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            case 2: psp_quantize_row_k<scalar_t, 2>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            case 4: psp_quantize_row_k<scalar_t, 4>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
            default: psp_quantize_row_k<scalar_t, 3>(k_row, k_out, PSP_KV_SCALE_GROUP, group_off, k_scale); break;
        }
    }
    switch (v_fmt) {
        case 0: psp_quantize_row_v<scalar_t, 0>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        case 1: psp_quantize_row_v<scalar_t, 1>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        case 2: psp_quantize_row_v<scalar_t, 2>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        case 4: psp_quantize_row_v<scalar_t, 4>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
        default: psp_quantize_row_v<scalar_t, 3>(v_row, v_out, head_dim, PSP_KV_SCALE_GROUP, elem_base, v_scale, v_row_idx); break;
    }
}

template <typename scalar_t>
void launch_quantize_single_token(
    const scalar_t* key, const scalar_t* value,
    uint8_t* key_cache, uint8_t* value_cache,
    const int64_t* slot_mapping,
    const uint8_t* precision_table, const uint8_t* k_fmt_table,
    const int32_t* k_row_offsets, const uint32_t* block_offsets,
    float* scale_table,
    int num_tokens, int num_kv_heads, int block_size, int head_dim, int num_blocks,
    cudaStream_t stream)
{
    const int threads = 256;
    const int num_groups = psp_kv_num_groups(head_dim);
    const int total = num_tokens * num_kv_heads * num_groups;
    const int pair_blocks = (total + threads - 1) / threads;
    quantize_single_token_kernel<scalar_t><<<pair_blocks, threads, 0, stream>>>(
        key, value, key_cache, value_cache, slot_mapping, precision_table,
        k_fmt_table, k_row_offsets, block_offsets, scale_table, num_tokens,
        num_kv_heads, block_size, head_dim, num_blocks);
}

template void launch_quantize_single_token<half>(
    const half*, const half*, uint8_t*, uint8_t*, const int64_t*, const uint8_t*,
    const uint8_t*, const int32_t*, const uint32_t*, float*, int, int, int, int, int, cudaStream_t);
template void launch_quantize_single_token<__nv_bfloat16>(
    const __nv_bfloat16*, const __nv_bfloat16*, uint8_t*, uint8_t*, const int64_t*,
    const uint8_t*, const uint8_t*, const int32_t*, const uint32_t*, float*, int, int, int, int, int, cudaStream_t);
template void launch_quantize_single_token<float>(
    const float*, const float*, uint8_t*, uint8_t*, const int64_t*,
    const uint8_t*, const uint8_t*, const int32_t*, const uint32_t*, float*, int, int, int, int, int, cudaStream_t);
template void launch_quantize_single_token<__nv_fp8_e4m3>(
    const __nv_fp8_e4m3*, const __nv_fp8_e4m3*, uint8_t*, uint8_t*, const int64_t*,
    const uint8_t*, const uint8_t*, const int32_t*, const uint32_t*, float*, int, int, int, int, int, cudaStream_t);
template void launch_quantize_single_token<__nv_fp8_e5m2>(
    const __nv_fp8_e5m2*, const __nv_fp8_e5m2*, uint8_t*, uint8_t*, const int64_t*,
    const uint8_t*, const uint8_t*, const int32_t*, const uint32_t*, float*, int, int, int, int, int, cudaStream_t);

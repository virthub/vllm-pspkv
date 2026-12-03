// virthub/kernels/enhanced_format/paged_attention_enhanced.cu
//
// Enhanced Format Paged Attention Kernel (split-K + split-H)
//
// Paged attention for the Enhanced PSP-KV format. KV cache blocks are stored in
// quantized (FP8/FP4/lossless) representation with per-(block, head) float32
// scales. Layout: K token-major [B_t, D_head], V token-major [B_t, D_head].
//
// Decode-only 2D split: the context is split across `num_splits` blocks (split-K)
// and the head dimension across 2 blocks (split-H). Each block computes the full
// score (dot product) but only its half of the V weighted sum, so the per-thread
// accumulator is HALF the head dim (less register pressure -> higher occupancy).
// A second tiny kernel merges the split-K partials.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/quantization_utils.cuh"
#include "common/head_dim_dispatch.cuh"

using namespace nvcuda;
using namespace nvcuda::wmma;

#include "common/psp_kv_config.cuh"
#define THREADS 128
#define NUM_SPLITS 2
#define NUM_SPLITS_H 2

__device__ inline uint32_t psp_f2u_mono(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ inline float psp_u2f_mono(uint32_t u) {
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}

template <typename scalar_t, int HEAD_DIM>
__global__ void paged_attention_enhanced_split_kernel(
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint8_t* __restrict__ precision_table,
    const uint8_t* __restrict__ k_fmt_table,   // [blocks, kv, groups] or nullptr
    const uint32_t* __restrict__ block_offsets,
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int num_splits,
    int sliding_window,
    int num_total_blocks)
{
    constexpr int HALF = HEAD_DIM / 2;

    const int head_idx = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_idx = blockIdx.z / NUM_SPLITS_H;  // split-K
    const int split_h = blockIdx.z % NUM_SPLITS_H;    // split-H (0 or 1)
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;

    const int context_len = context_lens[seq_idx];
    const int kv_head = head_idx / (num_heads / num_kv_heads);

    __shared__ float s_query[HEAD_DIM];
    __shared__ uint32_t s_max;
    __shared__ float s_sum;
    __shared__ float s_acc[HALF];

    const scalar_t* q_ptr = q + ((int64_t)seq_idx * num_heads + head_idx) * head_dim;
    for (int i = tid; i < HEAD_DIM; i += nthreads) s_query[i] = psp_to_float(q_ptr[i]);
    if (tid == 0) {
        s_max = psp_f2u_mono(-INFINITY);
        s_sum = 0.0f;
        for (int d = 0; d < HALF; ++d) s_acc[d] = 0.0f;
    }
    __syncthreads();

    // Sliding window: only the trailing `sliding_window` tokens attend.
    // The first window block may be partial (window_start not block-aligned).
    const int window_start = (sliding_window > 0 && sliding_window < context_len)
        ? context_len - sliding_window : 0;
    const int start_block = window_start / BLOCK_SIZE;
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int win_blocks = num_blocks - start_block;
    const int blocks_per_split = (win_blocks + num_splits - 1) / num_splits;
    const int split_start = start_block + split_idx * blocks_per_split;
    const int split_end = min(split_start + blocks_per_split, num_blocks);

    float local_max = -INFINITY;
    float local_sum = 0.0f;
    float acc[HALF];
    for (int d = 0; d < HALF; ++d) acc[d] = 0.0f;

    const int dim_offset = split_h * HALF;

    for (int b = split_start + tid; b < split_end; b += nthreads) {
        const int physical_block = block_tables[seq_idx * max_blocks_per_seq + b];
        const int packed = (int)precision_table[physical_block];
        const int k_fmt = psp_kv_fmt_k(packed);
        const int v_fmt = psp_kv_fmt_v(packed);
        constexpr int NG = HEAD_DIM / PSP_KV_SCALE_GROUP;
        float k_sc[NG], v_sc[NG];
        const int gbase = (physical_block * num_kv_heads + kv_head) * NG;
        if (k_fmt == 0) {
            #pragma unroll
            for (int g = 0; g < NG; ++g) k_sc[g] = scale;
        } else {
            #pragma unroll
            for (int g = 0; g < NG; ++g) k_sc[g] = k_scales[gbase + g] * scale;
        }
        if (v_fmt == 0) {
            #pragma unroll
            for (int g = 0; g < NG; ++g) v_sc[g] = 1.0f;
        } else {
            #pragma unroll
            for (int g = 0; g < NG; ++g) v_sc[g] = v_scales[gbase + g];
        }
        int k_block_bytes;
        if (k_fmt_table != nullptr) k_block_bytes = BLOCK_SIZE * HEAD_DIM;  // fp8-width slots
        else if (k_fmt == 0)      k_block_bytes = BLOCK_SIZE * HEAD_DIM * (int)sizeof(scalar_t);
        else if (k_fmt == 3) k_block_bytes = BLOCK_SIZE * HEAD_DIM / 2;
        else                 k_block_bytes = BLOCK_SIZE * HEAD_DIM;
        int v_block_bytes;
        if (v_fmt == 0)      v_block_bytes = BLOCK_SIZE * HEAD_DIM * (int)sizeof(scalar_t);
        else if (v_fmt == 3) v_block_bytes = BLOCK_SIZE * HEAD_DIM / 2;
        else                 v_block_bytes = BLOCK_SIZE * HEAD_DIM;
#if PSP_KV_TOKEN_MAJOR
        // Token-major pages: one page holds [token][kv_head][dim] for K and for
        // V, so the head offset is a single row and tokens are strided by all
        // heads' rows.
        const uint8_t* k_base = k_cache + block_offsets[physical_block];
        const uint8_t* v_base = v_cache + block_offsets[num_total_blocks + physical_block];
        const int head_elem_offset = kv_head * HEAD_DIM;
        const int token_elem_stride = num_kv_heads * HEAD_DIM;
#else
        const uint8_t* k_base = k_cache + block_offsets[physical_block]
                              + (size_t)kv_head * k_block_bytes;
        const uint8_t* v_base = v_cache + block_offsets[num_total_blocks + physical_block]
                              + (size_t)kv_head * v_block_bytes;
        const int head_elem_offset = 0;
        const int token_elem_stride = HEAD_DIM;
#endif
        const int start_token = b * BLOCK_SIZE;
        const int token_offset = (b == start_block) ? (window_start - start_token) : 0;
        const int tokens_in_block = min(BLOCK_SIZE, context_len - start_token) - token_offset;
        const int combo = k_fmt * 4 + v_fmt;
        if (k_fmt_table != nullptr) {
            // Mixed per-group K table: each 16-dim K group decodes with its
            // own format (fp8 slot or fp4 low nibble); V stays per-block.
            const uint8_t* k_fmt_row =
                k_fmt_table + (physical_block * num_kv_heads + kv_head) * NG;
            switch (v_fmt) {
                case 0: psp_decode_block_mixed_k<scalar_t, HEAD_DIM, 0, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, k_fmt_row, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 1: psp_decode_block_mixed_k<scalar_t, HEAD_DIM, 1, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, k_fmt_row, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 2: psp_decode_block_mixed_k<scalar_t, HEAD_DIM, 2, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, k_fmt_row, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                default: psp_decode_block_mixed_k<scalar_t, HEAD_DIM, 3, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, k_fmt_row, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
            }
        } else {
            switch (combo) {
                case 0:  psp_decode_block<scalar_t, HEAD_DIM, 0, 0, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 1:  psp_decode_block<scalar_t, HEAD_DIM, 0, 1, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 2:  psp_decode_block<scalar_t, HEAD_DIM, 0, 2, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 3:  psp_decode_block<scalar_t, HEAD_DIM, 0, 3, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 4:  psp_decode_block<scalar_t, HEAD_DIM, 1, 0, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 5:  psp_decode_block<scalar_t, HEAD_DIM, 1, 1, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 6:  psp_decode_block<scalar_t, HEAD_DIM, 1, 2, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 7:  psp_decode_block<scalar_t, HEAD_DIM, 1, 3, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 8:  psp_decode_block<scalar_t, HEAD_DIM, 2, 0, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 9:  psp_decode_block<scalar_t, HEAD_DIM, 2, 1, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 10: psp_decode_block<scalar_t, HEAD_DIM, 2, 2, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 11: psp_decode_block<scalar_t, HEAD_DIM, 2, 3, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 12: psp_decode_block<scalar_t, HEAD_DIM, 3, 0, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 13: psp_decode_block<scalar_t, HEAD_DIM, 3, 1, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                case 14: psp_decode_block<scalar_t, HEAD_DIM, 3, 2, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
                default: psp_decode_block<scalar_t, HEAD_DIM, 3, 3, HEAD_DIM/2>(s_query, local_max, local_sum, acc, k_base, v_base, tokens_in_block, k_sc, v_sc, dim_offset, token_offset, head_elem_offset, token_elem_stride); break;
            }
        }
    }

    atomicMax(&s_max, psp_f2u_mono(local_max));
    __syncthreads();
    const float gmax = psp_u2f_mono(s_max);
    if (local_max > -INFINITY) {
        const float g_rescale = __expf(local_max - gmax);
        local_sum *= g_rescale;
        for (int d = 0; d < HALF; ++d) acc[d] *= g_rescale;
    }
    atomicAdd(&s_sum, local_sum);
    for (int d = 0; d < HALF; ++d) atomicAdd(&s_acc[d], acc[d]);
    __syncthreads();

    if (tid == 0) {
        const int64_t p_idx =
            (((int64_t)seq_idx * num_heads + head_idx) * NUM_SPLITS_H + split_h)
            * num_splits + split_idx;
        float* p = partials + p_idx * (2 + HALF);
        p[0] = gmax;
        p[1] = s_sum;
        for (int d = 0; d < HALF; ++d) p[2 + d] = s_acc[d];
    }
}

template <typename scalar_t, int HEAD_DIM>
__global__ void paged_attention_enhanced_merge_kernel(
    scalar_t* __restrict__ out,
    const float* __restrict__ partials,
    int num_heads,
    int num_seqs,
    int num_splits)
{
    constexpr int HALF = HEAD_DIM / 2;
    const int head_idx = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_h = blockIdx.z;
    const int tid = threadIdx.x;

    const int64_t base =
        (((int64_t)seq_idx * num_heads + head_idx) * NUM_SPLITS_H + split_h) * num_splits;
    float global_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        global_max = fmaxf(global_max, partials[(base + s) * (2 + HALF) + 0]);
    }
    float global_sum = 0.0f;
    float o = 0.0f;
    if (tid < HALF) {
        for (int s = 0; s < num_splits; ++s) {
            const float* p = partials + (base + s) * (2 + HALF);
            const float rescale = __expf(p[0] - global_max);
            global_sum += p[1] * rescale;
            o += p[2 + tid] * rescale;
        }
    }
    if (tid < HALF) {
        const float inv_sum = 1.0f / global_sum;
        out[((int64_t)seq_idx * num_heads + head_idx) * HEAD_DIM + split_h * HALF + tid] =
            psp_from_float<scalar_t>(o * inv_sum);
    }
}

// ============================================================================
// Tensor-core decode path (bf16 lossless inner precision).
//
// One warp per (kv_head, split-K chunk). The m16 tile holds the `gqa` query
// heads (padded with zeros); K/V are the per-kv_head bf16 byte buffer loaded
// via cp.async + wmma. The per-warp online softmax keeps a register-resident
// accumulator; partials (max, sum, acc) are merged by a second kernel.
// ============================================================================

#define TC_NUM_SPLITS 8
#define TC_THREADS 32

// Stage `rows` strided rows into a contiguous tile and commit them as a single
// cp.async group. Committing per row would exceed the hardware's limit of eight
// pending commit groups, silently dropping every row past the first few.
__device__ __forceinline__ void cp_async_rows(uint8_t* smem, const uint8_t* gmem,
                                              int tid, int rows, int row_bytes,
                                              int64_t row_stride, int dst_stride) {
    const int chunks = row_bytes / 16;
    for (int r = 0; r < rows; ++r) {
        #pragma unroll
        for (int i = tid; i < chunks; i += 32) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                (unsigned)__cvta_generic_to_shared(smem + r * dst_stride + i * 16)),
                "l"(gmem + (int64_t)r * row_stride + i * 16));
        }
    }
    asm volatile("cp.async.commit_group;");
}

// Contiguous-range copier for the packed-fp4 rows: the token-major rows are
// contiguous inside the block's K section, and SM120's cp.async accepts only
// 16-byte copies. The padded stride keeps every tile's byte total a multiple
// of 16, so the range needs no rounding (which would over-read the last
// block's tail past the allocation).
__device__ __forceinline__ void cp_async_contig(uint8_t* smem,
                                                const uint8_t* gmem,
                                                int tid, int total_bytes) {
    const int chunks = total_bytes / 16;
    for (int i = tid; i < chunks; i += 32) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
            (unsigned)__cvta_generic_to_shared(smem + i * 16)),
            "l"(gmem + i * 16));
    }
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ void cp_async_tc(uint8_t* smem, const uint8_t* gmem,
                                            int tid, int bytes) {
    const int chunks = bytes / 16;
    #pragma unroll
    for (int i = tid; i < chunks; i += 32) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
            (unsigned)__cvta_generic_to_shared(smem + i * 16)), "l"(gmem + i * 16));
    }
    asm volatile("cp.async.commit_group;");
}

// Token-major strided load: copies `tokens` rows of `head_dim` bytes from gmem
// into contiguous smem, where each row is strided by `num_heads * head_dim`
// (the [token][head][dim] layout). One commit group for the whole tile.
__device__ __forceinline__ void cp_async_tc_strided(uint8_t* smem, const uint8_t* gmem,
                                                    int tid, int tokens, int head_dim,
                                                    int num_heads) {
    const int chunks_per_row = head_dim / 16;
    const int total_chunks = tokens * chunks_per_row;
    #pragma unroll
    for (int i = tid; i < total_chunks; i += 32) {
        const int t = i / chunks_per_row;
        const int c = i % chunks_per_row;
        const uint8_t* src = gmem + (size_t)t * num_heads * head_dim + c * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
            (unsigned)__cvta_generic_to_shared(smem + i * 16)), "l"(src));
    }
    asm volatile("cp.async.commit_group;");
}

// Token-major strided load into a PADDED smem tile: same gmem source as
// cp_async_tc_strided ([token][head][dim], row stride num_heads * head_dim), but
// each smem row is written with a `smem_stride` byte stride instead of the tight
// head_dim. Padding the int8 smem rows (128 -> 144 bytes) breaks the bank
// alignment that makes every 16-byte wmma row hit the same 32 banks
// (128 % 32 == 0). smem_stride must be a multiple of 16 (cp.async + wmma ldm).
__device__ __forceinline__ void cp_async_tc_strided_pad(uint8_t* smem,
                                                        const uint8_t* gmem,
                                                        int tid, int tokens,
                                                        int head_dim,
                                                        int num_heads,
                                                        int smem_stride) {
    const int chunks_per_row = head_dim / 16;
    const int total_chunks = tokens * chunks_per_row;
    #pragma unroll
    for (int i = tid; i < total_chunks; i += 32) {
        const int t = i / chunks_per_row;
        const int c = i % chunks_per_row;
        const uint8_t* src = gmem + (size_t)t * num_heads * head_dim + c * 16;
        const uint8_t* dst = smem + (size_t)t * smem_stride + c * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
            (unsigned)__cvta_generic_to_shared(dst)), "l"(src));
    }
    asm volatile("cp.async.commit_group;");
}

// Head-major contiguous load into a PADDED smem tile: copies `bytes` contiguous
// gmem bytes (rows of `head_dim` bytes) into smem rows of `smem_stride` bytes.
// Same padding rationale as cp_async_tc_strided_pad, for PSP_KV_TOKEN_MAJOR=0.
__device__ __forceinline__ void cp_async_tc_pad(uint8_t* smem,
                                                const uint8_t* gmem,
                                                int tid, int bytes,
                                                int head_dim, int smem_stride) {
    const int chunks_per_row = head_dim / 16;
    const int total_chunks = bytes / 16;
    #pragma unroll
    for (int i = tid; i < total_chunks; i += 32) {
        const int t = i / chunks_per_row;
        const int c = i % chunks_per_row;
        const uint8_t* src = gmem + i * 16;
        const uint8_t* dst = smem + (size_t)t * smem_stride + c * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
            (unsigned)__cvta_generic_to_shared(dst)), "l"(src));
    }
    asm volatile("cp.async.commit_group;");
}

template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_tc_kernel(
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int sliding_window,
    int num_total_blocks)
{
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    // Same TILE=32 sub-tiling as the fp8 path: amortizes the softmax/PV passes
    // and keeps the K/V double-buffers within the 48KB static smem limit.
    constexpr int TILE = (BLOCK_SIZE >= 32 && HEAD_DIM <= 128) ? 32 : 16;
    constexpr int NT = TILE / 16;
    constexpr int SUB_TILES = BLOCK_SIZE / TILE;
    constexpr int BLOCK_BYTES = BLOCK_SIZE * HEAD_DIM * 2;  // bf16/fp16 lossless

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int gqa = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    __shared__ scalar_t s_q[16 * HEAD_DIM];
    __shared__ scalar_t sk[2][TILE * HEAD_DIM];
    __shared__ scalar_t sv[2][TILE * HEAD_DIM];
    __shared__ float s_score[16 * TILE];
    __shared__ scalar_t s_prob[16 * TILE];

    fragment<matrix_a, 16, 16, 16, scalar_t, row_major> a[NT8];
    fragment<matrix_b, 16, 16, 16, scalar_t, col_major> b_frag;
    fragment<matrix_b, 16, 16, 16, scalar_t, row_major> vb;
    fragment<matrix_a, 16, 16, 16, scalar_t, row_major> pa;
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<accumulator, 16, 16, 16, float> acc[NT8];

    // Padded Q: rows [0, gqa) = the query heads, rest zero.
    for (int i = tid; i < 16 * HEAD_DIM; i += 32) s_q[i] = psp_from_float<scalar_t>(0.0f);
    __syncthreads();
    const int head_base = kv_head * gqa;
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int h = head_base + i / HEAD_DIM;
        int d = i % HEAD_DIM;
        s_q[i] = q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d];
    }
    #pragma unroll
    for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a[kt], s_q + kt * 16, HEAD_DIM);
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[nt8], 0.0f);

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
    const int split_start = split_idx * blocks_per_split;
    const int split_end = min(split_start + blocks_per_split, num_blocks);
    const int chunk_blocks = split_end - split_start;

    // Sliding-window mask: the decode query (position context_len) attends
    // only to tokens >= window_start; <= 0 means no window.
    const int window_start = (sliding_window > 0)
        ? max(0, context_len - sliding_window + 1) : 0;

    const int block_bytes_per_head = BLOCK_BYTES;

    // Prologue: prefetch tile 0 into the first buffer. Guarded so empty
    // splits (num_splits > num_blocks) never dereference an out-of-range block.
    const int num_tiles = chunk_blocks * SUB_TILES;
    if (num_tiles > 0) {
        const int pb0 = block_tables[seq_idx * max_blocks_per_seq + split_start];
#if PSP_KV_TOKEN_MAJOR
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * HEAD_DIM * 2;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * HEAD_DIM * 2;
        cp_async_tc_strided(reinterpret_cast<uint8_t*>(sk[0]), k0, tid, TILE, HEAD_DIM * 2, num_kv_heads);
        cp_async_tc_strided(reinterpret_cast<uint8_t*>(sv[0]), v0, tid, TILE, HEAD_DIM * 2, num_kv_heads);
#else
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * block_bytes_per_head;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * block_bytes_per_head;
        cp_async_tc(reinterpret_cast<uint8_t*>(sk[0]), k0, tid, TILE * HEAD_DIM * 2);
        cp_async_tc(reinterpret_cast<uint8_t*>(sv[0]), v0, tid, TILE * HEAD_DIM * 2);
#endif
    }

    for (int n = 0; n < num_tiles; n++) {
        const int b = split_start + n / SUB_TILES;
        const int sub = n % SUB_TILES;
        const int cur = n & 1;
        const int nxt = cur ^ 1;

        // Prefetch tile n+1 (2 async groups) so it overlaps the current
        // compute.
        if (n + 1 < num_tiles) {
            const int b1 = split_start + (n + 1) / SUB_TILES;
            const int sub1 = (n + 1) % SUB_TILES;
            const int pb1 = block_tables[seq_idx * max_blocks_per_seq + b1];
#if PSP_KV_TOKEN_MAJOR
            const uint8_t* k1 = k_cache + block_offsets[pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM * 2) + (size_t)kv_head * HEAD_DIM * 2;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM * 2) + (size_t)kv_head * HEAD_DIM * 2;
            cp_async_tc_strided(reinterpret_cast<uint8_t*>(sk[nxt]), k1, tid, TILE, HEAD_DIM * 2, num_kv_heads);
            cp_async_tc_strided(reinterpret_cast<uint8_t*>(sv[nxt]), v1, tid, TILE, HEAD_DIM * 2, num_kv_heads);
#else
            const uint8_t* k1 = k_cache + block_offsets[pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM * 2;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM * 2;
            cp_async_tc(reinterpret_cast<uint8_t*>(sk[nxt]), k1, tid, TILE * HEAD_DIM * 2);
            cp_async_tc(reinterpret_cast<uint8_t*>(sv[nxt]), v1, tid, TILE * HEAD_DIM * 2);
#endif
        }

        // Wait for the current tile's copy, keeping the 2 prefetch groups
        // outstanding so they overlap the compute below.
        if (n + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 2;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        const int start_token = b * BLOCK_SIZE + sub * TILE;
        const int tokens_in_block = min(TILE, context_len - start_token);

        // QK -> scores [16, TILE]
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_frag, sk[cur] + nt * 16 * HEAD_DIM + kt * 16, HEAD_DIM);
                mma_sync(c, a[kt], b_frag, c);
            }
            for (int i = 0; i < c.num_elements; i++) c.x[i] *= scale;
            store_matrix_sync(s_score + nt * 16, c, TILE, mem_row_major);
        }
        __syncthreads();

        // per-row online softmax (2 rows per thread), masked to valid tokens
        for (int r = group; r < 16; r += 8) {
            // Padding rows (r >= gqa) hold zero Q and never reach the output;
            // their softmax is pure overhead.
            if (r >= gqa) continue;
            float mx = -1e30f;
            for (int cc = 0; cc < tokens_in_block; cc++)
                if (start_token + cc >= window_start) mx = fmaxf(mx, s_score[r * TILE + cc]);
            float& rmax = (r == group) ? rmax0 : rmax1;
            float& rsum = (r == group) ? rsum0 : rsum1;
            float m_new = fmaxf(rmax, mx);
            float rescale_old = exp2f((rmax - m_new) * log2e);
            float rescale_new = exp2f((mx - m_new) * log2e);
            rsum *= rescale_old;
            float tsum = 0.0f;
            for (int cc = 0; cc < TILE; cc++) {
                float e = (cc < tokens_in_block && start_token + cc >= window_start)
                    ? exp2f((s_score[r * TILE + cc] - mx) * log2e) : 0.0f;
                s_prob[r * TILE + cc] = psp_from_float<scalar_t>(e * rescale_new);
                tsum += e;
            }
            rsum += tsum * rescale_new;
            rmax = m_new;
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                if (r == group) {
                    acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                    acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                } else {
                    acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                    acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                }
            }
        }
        __syncthreads();

        // PV: acc += prob @ V_tile
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            load_matrix_sync(pa, s_prob + nt * 16, TILE);
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                load_matrix_sync(vb, sv[cur] + nt * 16 * HEAD_DIM + nt8 * 16, HEAD_DIM);
                mma_sync(acc[nt8], pa, vb, acc[nt8]);
            }
        }
        __syncthreads();
    }

    // Output partials: per (kv_head, seq, split, head, dim).
    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

// ---------------------------------------------------------------------------
// tf32 tensor-core decode for the fp32 target: fp32 query + fp32 lossless cache
// (4 B/elem) through the tf32 m16n16k8 mma (10-bit mantissa). The contraction K
// is 8, so the QK dims and the PV tokens each split into 8-wide chunks.
// ---------------------------------------------------------------------------
template <int HEAD_DIM>
__global__ void paged_attention_enhanced_tf32_tc_kernel(
    float* __restrict__ partials,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int sliding_window,
    int num_total_blocks)
{
    constexpr int NT8_Q = HEAD_DIM / 8;    // QK contraction (dims) in k=8
    constexpr int NT8_PV = HEAD_DIM / 16;  // PV N (dims) in n=16
    constexpr int BLOCK_BYTES = BLOCK_SIZE * HEAD_DIM * (int)sizeof(float);

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int gqa = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    __shared__ float s_q[16 * HEAD_DIM];
    __shared__ float sk[2][16 * HEAD_DIM];
    __shared__ float sv[2][16 * HEAD_DIM];
    __shared__ float s_score[16 * 16];
    __shared__ float s_prob[16 * 16];

    fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> a[NT8_Q];
    fragment<matrix_b, 16, 16, 8, precision::tf32, col_major> b_frag;
    fragment<matrix_b, 16, 16, 8, precision::tf32, row_major> vb;
    fragment<matrix_a, 16, 16, 8, precision::tf32, row_major> pa;
    fragment<accumulator, 16, 16, 8, float> c;
    fragment<accumulator, 16, 16, 8, float> acc[NT8_PV];

    // Padded Q: rows [0, gqa) = the query heads, rest zero.
    for (int i = tid; i < 16 * HEAD_DIM; i += 32) s_q[i] = 0.0f;
    __syncthreads();
    const int head_base = kv_head * gqa;
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int h = head_base + i / HEAD_DIM;
        int d = i % HEAD_DIM;
        s_q[i] = q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d];
    }
    #pragma unroll
    for (int kt = 0; kt < NT8_Q; kt++) load_matrix_sync(a[kt], s_q + kt * 8, HEAD_DIM);
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8_PV; nt8++) fill_fragment(acc[nt8], 0.0f);

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
    const int split_start = split_idx * blocks_per_split;
    const int split_end = min(split_start + blocks_per_split, num_blocks);
    const int chunk_blocks = split_end - split_start;

    const int window_start = (sliding_window > 0)
        ? max(0, context_len - sliding_window + 1) : 0;

    const int block_bytes_per_head = BLOCK_BYTES;

    // Prologue: prefetch block 0.
    {
        const int pb0 = block_tables[seq_idx * max_blocks_per_seq + split_start];
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * block_bytes_per_head;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * block_bytes_per_head;
        cp_async_tc(reinterpret_cast<uint8_t*>(sk[0]), k0, tid, BLOCK_BYTES);
        cp_async_tc(reinterpret_cast<uint8_t*>(sv[0]), v0, tid, BLOCK_BYTES);
    }

    for (int n = 0; n < chunk_blocks; n++) {
        const int b = split_start + n;
        const int cur = n & 1;
        const int nxt = cur ^ 1;

        if (n + 1 < chunk_blocks) {
            const int pb1 = block_tables[seq_idx * max_blocks_per_seq + b + 1];
            const uint8_t* k1 = k_cache + block_offsets[pb1] + (size_t)kv_head * block_bytes_per_head;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1] + (size_t)kv_head * block_bytes_per_head;
            cp_async_tc(reinterpret_cast<uint8_t*>(sk[nxt]), k1, tid, BLOCK_BYTES);
            cp_async_tc(reinterpret_cast<uint8_t*>(sv[nxt]), v1, tid, BLOCK_BYTES);
        }

        if (n + 1 < chunk_blocks) {
            asm volatile("cp.async.wait_group 2;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        const int start_token = b * BLOCK_SIZE;
        const int tokens_in_block = min(BLOCK_SIZE, context_len - start_token);

        // QK -> scores [16, 16]
        fill_fragment(c, 0.0f);
        #pragma unroll
        for (int kt = 0; kt < NT8_Q; kt++) {
            load_matrix_sync(b_frag, sk[cur] + kt * 8, HEAD_DIM);
            mma_sync(c, a[kt], b_frag, c);
        }
        for (int i = 0; i < c.num_elements; i++) c.x[i] *= scale;
        store_matrix_sync(s_score, c, 16, mem_row_major);
        __syncthreads();

        // per-row online softmax (2 rows per thread), masked to valid tokens
        for (int r = group; r < 16; r += 8) {
            // Padding rows (r >= gqa) hold zero Q and never reach the output;
            // their softmax is pure overhead.
            if (r >= gqa) continue;
            float mx = -1e30f;
            for (int cc = 0; cc < tokens_in_block; cc++)
                if (start_token + cc >= window_start) mx = fmaxf(mx, s_score[r * 16 + cc]);
            float& rmax = (r == group) ? rmax0 : rmax1;
            float& rsum = (r == group) ? rsum0 : rsum1;
            float m_new = fmaxf(rmax, mx);
            float rescale_old = exp2f((rmax - m_new) * log2e);
            float rescale_new = exp2f((mx - m_new) * log2e);
            rsum *= rescale_old;
            float tsum = 0.0f;
            for (int cc = 0; cc < 16; cc++) {
                float e = (cc < tokens_in_block && start_token + cc >= window_start)
                    ? exp2f((s_score[r * 16 + cc] - mx) * log2e) : 0.0f;
                s_prob[r * 16 + cc] = e * rescale_new;
                tsum += e;
            }
            rsum += tsum * rescale_new;
            rmax = m_new;
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8_PV; nt8++) {
                if (r == group) {
                    acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                    acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                } else {
                    acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                    acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                }
            }
        }
        __syncthreads();

        // PV: acc += prob @ V_tile (two 8-token chunks per tf32 k=8)
        #pragma unroll
        for (int nt8 = 0; nt8 < NT8_PV; nt8++) {
            #pragma unroll
            for (int tt = 0; tt < 2; tt++) {
                load_matrix_sync(pa, s_prob + tt * 8, 16);
                load_matrix_sync(vb, sv[cur] + tt * 8 * HEAD_DIM + nt8 * 16, HEAD_DIM);
                mma_sync(acc[nt8], pa, vb, acc[nt8]);
            }
        }
        __syncthreads();
    }

    // Output partials: per (kv_head, seq, split, head, dim).
    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8_PV; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_tc_merge_kernel(
    scalar_t* __restrict__ out,
    const float* __restrict__ partials,
    int num_kv_heads,
    int num_seqs,
    int num_heads,
    int num_splits)
{
    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int gqa = num_heads / num_kv_heads;

    for (int h = 0; h < gqa; ++h) {
        const float* base = partials
            + (((int64_t)kv_head * num_seqs + seq_idx) * num_splits) * gqa * (2 + HEAD_DIM)
            + h * (2 + HEAD_DIM);
        float global_max = -1e30f;
        for (int s = 0; s < num_splits; ++s) {
            global_max = fmaxf(global_max, base[s * gqa * (2 + HEAD_DIM) + 0]);
        }
        float global_sum = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float rescale = __expf(base[s * gqa * (2 + HEAD_DIM) + 0] - global_max);
            global_sum += base[s * gqa * (2 + HEAD_DIM) + 1] * rescale;
        }
        float inv_sum = 1.0f / global_sum;
        const int head = kv_head * gqa + h;
        for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
            float o = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                o += base[s * gqa * (2 + HEAD_DIM) + 2 + d]
                     * __expf(base[s * gqa * (2 + HEAD_DIM) + 0] - global_max);
            }
            out[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)head * HEAD_DIM + d] =
                psp_from_float<scalar_t>(o * inv_sum);
        }
    }
}

// Fused merge + decode write-back. Each (kv_head, seq) block merges the split-K
// partials into the output and then writes the current token's K/V for this
// kv_head into the byte cache (num_tokens == num_seqs for decode), removing the
// separate quantize_single_token launch per layer.
template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_tc_merge_writeback_kernel(
    scalar_t* __restrict__ out,
    const float* __restrict__ partials,
    const scalar_t* __restrict__ key,       // [num_tokens, num_kv_heads, head_dim]
    const scalar_t* __restrict__ value,
    uint8_t* __restrict__ key_cache, uint8_t* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,  // [num_tokens]
    const uint8_t* __restrict__ precision_table,
    const uint32_t* __restrict__ block_offsets,
    const float* __restrict__ scale_table,
    int num_kv_heads, int num_seqs, int num_heads, int num_splits,
    int num_blocks)
{
    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int gqa = num_heads / num_kv_heads;

    for (int h = 0; h < gqa; ++h) {
        const float* base = partials
            + (((int64_t)kv_head * num_seqs + seq_idx) * num_splits) * gqa * (2 + HEAD_DIM)
            + h * (2 + HEAD_DIM);
        float global_max = -1e30f;
        for (int s = 0; s < num_splits; ++s) {
            global_max = fmaxf(global_max, base[s * gqa * (2 + HEAD_DIM) + 0]);
        }
        float global_sum = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float rescale = __expf(base[s * gqa * (2 + HEAD_DIM) + 0] - global_max);
            global_sum += base[s * gqa * (2 + HEAD_DIM) + 1] * rescale;
        }
        float inv_sum = 1.0f / global_sum;
        const int head = kv_head * gqa + h;
        for (int d = tid; d < HEAD_DIM; d += blockDim.x) {
            float o = 0.0f;
            for (int s = 0; s < num_splits; ++s) {
                o += base[s * gqa * (2 + HEAD_DIM) + 2 + d]
                     * __expf(base[s * gqa * (2 + HEAD_DIM) + 0] - global_max);
            }
            out[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)head * HEAD_DIM + d] =
                psp_from_float<scalar_t>(o * inv_sum);
        }
    }

    // Decode write-back (one thread per (seq, kv_head) block): quantize this
    // token's K/V row with the block's existing scale (or on-the-fly for a
    // freshly-allocated block) and scatter into the byte cache.
    if (tid == 0) {
        const int block_size = 16;
        const int64_t slot = slot_mapping[seq_idx];
        const int block_id = static_cast<int>(slot / block_size);
        const int block_offset = static_cast<int>(slot % block_size);
        const int packed = static_cast<int>(precision_table[block_id]);
        const int k_fmt = psp_kv_fmt_k(packed);
        const int v_fmt = psp_kv_fmt_v(packed);

        auto bytes_per_head = [&](int fmt) -> int {
            if (fmt == 0)      return block_size * HEAD_DIM * (int)sizeof(scalar_t);
            else if (fmt == 3) return block_size * HEAD_DIM / 2;
            else               return block_size * HEAD_DIM;
        };
        auto bytes_per_row = [&](int fmt) -> int {
            if (fmt == 0)      return HEAD_DIM * (int)sizeof(scalar_t);
            else if (fmt == 3) return HEAD_DIM / 2;
            else               return HEAD_DIM;
        };
        auto fp_max = [&](int fmt) -> float {
            if (fmt == 3) return 3.0f;
            if (fmt == 2) return 57344.0f;
            return 240.0f;
        };
        auto compute_scale = [&](const scalar_t* row, int fmt) -> float {
            if (fmt == 0) return 1.0f;
            float m = 0.0f;
            for (int i = 0; i < HEAD_DIM; ++i) m = fmaxf(m, fabsf(psp_to_float(row[i])));
            float s = m / fp_max(fmt);
            return (s < 1e-8f) ? 1.0f : s;
        };

        const int k_block_bytes = bytes_per_head(k_fmt);
        const int v_block_bytes = bytes_per_head(v_fmt);
        const int k_row_bytes = bytes_per_row(k_fmt);

        const int64_t hh = (int64_t)num_blocks * num_kv_heads * psp_kv_num_groups(HEAD_DIM);
        const scalar_t* k_row = key + ((size_t)seq_idx * num_kv_heads + kv_head) * HEAD_DIM;
        const scalar_t* v_row = value + ((size_t)seq_idx * num_kv_heads + kv_head) * HEAD_DIM;
        const float k_scale_stored = scale_table[((int64_t)block_id * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];
        const float v_scale_stored = scale_table[hh + ((int64_t)block_id * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];
        const float k_scale = (k_scale_stored > 1e-8f) ? k_scale_stored : compute_scale(k_row, k_fmt);
        const float v_scale = (v_scale_stored > 1e-8f) ? v_scale_stored : compute_scale(v_row, v_fmt);
        uint8_t* k_out = key_cache + block_offsets[block_id]
                       + (size_t)kv_head * k_block_bytes + block_offset * k_row_bytes;
        uint8_t* v_out = value_cache + block_offsets[num_blocks + block_id]
                       + (size_t)kv_head * v_block_bytes;

        switch (k_fmt) {
            case 0: psp_quantize_row_k<scalar_t, 0>(k_row, k_out, HEAD_DIM, 0, k_scale); break;
            case 1: psp_quantize_row_k<scalar_t, 1>(k_row, k_out, HEAD_DIM, 0, k_scale); break;
            case 2: psp_quantize_row_k<scalar_t, 2>(k_row, k_out, HEAD_DIM, 0, k_scale); break;
            default: psp_quantize_row_k<scalar_t, 3>(k_row, k_out, HEAD_DIM, 0, k_scale); break;
        }
        switch (v_fmt) {
            case 0: psp_quantize_row_v<scalar_t, 0>(v_row, v_out, HEAD_DIM, HEAD_DIM, 0, v_scale, block_offset); break;
            case 1: psp_quantize_row_v<scalar_t, 1>(v_row, v_out, HEAD_DIM, HEAD_DIM, 0, v_scale, block_offset); break;
            case 2: psp_quantize_row_v<scalar_t, 2>(v_row, v_out, HEAD_DIM, HEAD_DIM, 0, v_scale, block_offset); break;
            default: psp_quantize_row_v<scalar_t, 3>(v_row, v_out, HEAD_DIM, HEAD_DIM, 0, v_scale, block_offset); break;
        }
    }
}

// ============================================================================
// fp8 (e4m3/e5m2) tensor-core decode path.
//
// The KV byte buffer stores fp8 (1 byte/elem); this kernel converts each block
// to fp16 in shared memory via the vectorized __nv_cvt_fp8x2_to_halfraw2
// (1 cvt per 2 elements, exact: fp8's 3 mantissa bits fit in fp16's 10) and
// runs the fp16 WMMA m16n16k16 tiles. The per-(block, kv_head) scale is folded
// into the fp32 mma accumulator to preserve the fp32-scalar reference.
// ============================================================================

template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_fp8_tc_kernel(
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    const float* __restrict__ scale_table,  // [2, num_blocks, num_kv_heads]
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int fp8_fmt,         // 1=e4m3, 2=e5m2
    int num_total_blocks)
{
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    // TILE=32 (2x m16n16k16 N-tiles) for head_dim<=128 to amortize sub-tile
    // overhead; head_dim>128 would exceed the 48KB static smem limit.
    constexpr int TILE = (BLOCK_SIZE >= 32 && HEAD_DIM <= 128) ? 32 : 16;
    constexpr int NT = TILE / 16;                 // N-tiles per sub-tile
    constexpr int SUB_TILES = BLOCK_SIZE / TILE;  // sub-tiles per block
    constexpr int BLOCK_BYTES = BLOCK_SIZE * HEAD_DIM;  // fp8 = 1 byte/elem

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int gqa = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    __shared__ __half s_q[16 * HEAD_DIM];
    __shared__ __half sk[2][TILE * HEAD_DIM];
    __shared__ __half sv[2][TILE * HEAD_DIM];
    __shared__ float s_score[16 * TILE];
    __shared__ __half s_prob[16 * TILE];
    __shared__ __half fp4_lut[16];

    fragment<matrix_a, 16, 16, 16, __half, row_major> a[NT8];
    fragment<matrix_b, 16, 16, 16, __half, col_major> b_frag;
    fragment<matrix_b, 16, 16, 16, __half, row_major> vb;
    fragment<matrix_a, 16, 16, 16, __half, row_major> pa;
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<accumulator, 16, 16, 16, float> acc[NT8];

    // Padded Q: rows [0, gqa) = the query heads, rest zero.
    for (int i = tid; i < 16 * HEAD_DIM; i += 32) s_q[i] = __float2half(0.0f);
    __syncthreads();
    const int head_base = kv_head * gqa;
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int h = head_base + i / HEAD_DIM;
        int d = i % HEAD_DIM;
        s_q[i] = __float2half(psp_to_float<scalar_t>(
            q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d]));
    }
    #pragma unroll
    for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a[kt], s_q + kt * 16, HEAD_DIM);
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[nt8], 0.0f);

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    // fp4 nibble LUT (16 half values): replaces the scalar dequantize_fp4_e2m1
    // arithmetic with a shared-memory lookup in the K/V dequant loop.
    if (tid < 16) fp4_lut[tid] = __float2half(dequantize_fp4_e2m1((uint8_t)tid));
    __syncthreads();

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int num_tiles_total = num_blocks * SUB_TILES;
    const int tiles_per_split = (num_tiles_total + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, num_tiles_total);
    const int num_tiles = tile_end - tile_start;

    const int block_bytes_per_head = BLOCK_BYTES;

    const __nv_fp8_interpretation_t interp = (fp8_fmt == 2) ? __NV_E5M2 : __NV_E4M3;

    // Prologue: prefetch tile 0 into the first buffer. Guarded so empty splits
    // (num_splits > num_tiles_total) never dereference out-of-range.
    if (num_tiles > 0) {
        const int b0 = tile_start / SUB_TILES;
        const int sub0 = tile_start % SUB_TILES;
        const int pb0 = block_tables[seq_idx * max_blocks_per_seq + b0];
#if PSP_KV_TOKEN_MAJOR
        const uint8_t* k0 = k_cache + block_offsets[pb0]
                          + (size_t)sub0 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0]
                          + (size_t)sub0 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
        cp_async_tc_strided(reinterpret_cast<uint8_t*>(sk[0]), k0, tid, TILE, HEAD_DIM, num_kv_heads);
        cp_async_tc_strided(reinterpret_cast<uint8_t*>(sv[0]), v0, tid, TILE, HEAD_DIM, num_kv_heads);
#else
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * block_bytes_per_head
                          + (size_t)sub0 * TILE * HEAD_DIM;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * block_bytes_per_head
                          + (size_t)sub0 * TILE * HEAD_DIM;
        cp_async_tc(reinterpret_cast<uint8_t*>(sk[0]), k0, tid, TILE * HEAD_DIM);
        cp_async_tc(reinterpret_cast<uint8_t*>(sv[0]), v0, tid, TILE * HEAD_DIM);
#endif
    }

    for (int n = 0; n < num_tiles; n++) {
        const int b = (tile_start + n) / SUB_TILES;
        const int sub = (tile_start + n) % SUB_TILES;
        const int cur = n & 1;
        const int nxt = cur ^ 1;

        // Prefetch tile n+1 (2 async groups) so it overlaps the current
        // compute.
        if (n + 1 < num_tiles) {
            const int b1 = (tile_start + n + 1) / SUB_TILES;
            const int sub1 = (tile_start + n + 1) % SUB_TILES;
            const int pb1 = block_tables[seq_idx * max_blocks_per_seq + b1];
#if PSP_KV_TOKEN_MAJOR
            const uint8_t* k1 = k_cache + block_offsets[pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
            cp_async_tc_strided(reinterpret_cast<uint8_t*>(sk[nxt]), k1, tid, TILE, HEAD_DIM, num_kv_heads);
            cp_async_tc_strided(reinterpret_cast<uint8_t*>(sv[nxt]), v1, tid, TILE, HEAD_DIM, num_kv_heads);
#else
            const uint8_t* k1 = k_cache + block_offsets[pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM;
            cp_async_tc(reinterpret_cast<uint8_t*>(sk[nxt]), k1, tid, TILE * HEAD_DIM);
            cp_async_tc(reinterpret_cast<uint8_t*>(sv[nxt]), v1, tid, TILE * HEAD_DIM);
#endif
        }

        // Wait for the current tile's copy, keeping the 2 prefetch groups
        // outstanding so they overlap the compute below.
        if (n + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 2;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        const int start_token = b * BLOCK_SIZE + sub * TILE;
        const int tokens_in_block = min(TILE, context_len - start_token);
        const int physical_block = block_tables[seq_idx * max_blocks_per_seq + b];
        const float k_scale = scale_table[((int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];
        const float v_scale = scale_table[((int64_t)num_total_blocks * num_kv_heads
                                          + (int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];

        // fp8 -> fp16 dequant in place (reverse order so the 2x fp16 write
        // never clobbers a not-yet-read fp8).
        uint8_t* skv = reinterpret_cast<uint8_t*>(sk[cur]);
        uint8_t* svv = reinterpret_cast<uint8_t*>(sv[cur]);
        for (int p = (TILE * HEAD_DIM / 2) - 1 - tid; p >= 0; p -= 32) {
            __nv_fp8x2_storage_t kb = *reinterpret_cast<const __nv_fp8x2_storage_t*>(skv + p * 2);
            __nv_fp8x2_storage_t vb = *reinterpret_cast<const __nv_fp8x2_storage_t*>(svv + p * 2);
            __half2 kh = __half2(__nv_cvt_fp8x2_to_halfraw2(kb, interp));
            __half2 vh = __half2(__nv_cvt_fp8x2_to_halfraw2(vb, interp));
            sk[cur][p * 2 + 0] = kh.x;
            sk[cur][p * 2 + 1] = kh.y;
            sv[cur][p * 2 + 0] = vh.x;
            sv[cur][p * 2 + 1] = vh.y;
        }
        __syncthreads();

        // QK -> scores [16, TILE], then fold the fp32 softmax + K scales.
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_frag, sk[cur] + nt * 16 * HEAD_DIM + kt * 16, HEAD_DIM);
                mma_sync(c, a[kt], b_frag, c);
            }
            const float qk_scale = scale * k_scale;
            for (int i = 0; i < c.num_elements; i++) c.x[i] *= qk_scale;
            store_matrix_sync(s_score + nt * 16, c, TILE, mem_row_major);
        }
        __syncthreads();

        // per-row online softmax (2 rows per thread), masked to valid tokens
        for (int r = group; r < 16; r += 8) {
            // Padding rows (r >= gqa) hold zero Q and never reach the output;
            // their softmax is pure overhead.
            if (r >= gqa) continue;
            float mx = -1e30f;
            for (int cc = 0; cc < tokens_in_block; cc++) mx = fmaxf(mx, s_score[r * TILE + cc]);
            float& rmax = (r == group) ? rmax0 : rmax1;
            float& rsum = (r == group) ? rsum0 : rsum1;
            float m_new = fmaxf(rmax, mx);
            float rescale_old = exp2f((rmax - m_new) * log2e);
            float rescale_new = exp2f((mx - m_new) * log2e);
            rsum *= rescale_old;
            float tsum = 0.0f;
            for (int cc = 0; cc < TILE; cc++) {
                float e = (cc < tokens_in_block)
                    ? exp2f((s_score[r * TILE + cc] - mx) * log2e) : 0.0f;
                s_prob[r * TILE + cc] = __float2half(e * rescale_new);
                tsum += e;
            }
            rsum += tsum * rescale_new;
            rmax = m_new;
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                if (r == group) {
                    acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                    acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                } else {
                    acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                    acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                }
            }
        }
        __syncthreads();

        // PV: acc += (prob @ V_tile) * v_scale (fp32 V scale applied after the
        // mma to preserve the reference precision).
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            load_matrix_sync(pa, s_prob + nt * 16, TILE);
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                fill_fragment(c, 0.0f);
                load_matrix_sync(vb, sv[cur] + nt * 16 * HEAD_DIM + nt8 * 16, HEAD_DIM);
                mma_sync(c, pa, vb, c);
                for (int i = 0; i < c.num_elements; i++) acc[nt8].x[i] += c.x[i] * v_scale;
            }
        }
        __syncthreads();
    }

    // Output partials: per (kv_head, seq, split, head, dim).
    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

// ============================================================================
// 4-warp fp8 tensor-core decode: each CTA processes 4 consecutive split-K
// splits, one per warp (128 threads total). This raises occupancy from ~5
// warps/SM (1 warp/CTA) to 4 warps/CTA while sharing the query. TILE=16 with a
// per-warp cp.async double-buffer makes the 4x per-warp K/V exceed the 48KB
// static-smem limit (~74KB for HEAD_DIM=128), so all smem is allocated
// dynamically (extern __shared__) and sized at launch. (TILE=32 + double-buffer
// would need ~144KB, above this GPU's 99KB opt-in per-block cap.) The partials
// layout and the merge kernel are unchanged: each warp writes its own split_idx
// into the same global layout.
// ============================================================================
template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_fp8_tc_4warp_kernel(
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    const float* __restrict__ scale_table,  // [2, num_blocks, num_kv_heads]
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int fp8_fmt,         // 1=e4m3, 2=e5m2
    int num_total_blocks)
{
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    // TILE=16 with per-warp double-buffered K/V. The 4x per-warp K/V no longer
    // fit in the 48KB static-smem limit (~74KB total for HEAD_DIM=128), so all
    // smem is allocated dynamically (extern __shared__) and sized at launch.
    constexpr int TILE = 16;
    constexpr int NT = TILE / 16;                 // N-tiles per sub-tile (=1)
    constexpr int SUB_TILES = BLOCK_SIZE / TILE;  // sub-tiles per block
    constexpr int BLOCK_BYTES = BLOCK_SIZE * HEAD_DIM;  // fp8 = 1 byte/elem

    // Dynamic shared memory layout (byte offsets):
    //   sk[4][2][TILE*HEAD_DIM] __half  (per-warp K double buffer)
    //   sv[4][2][TILE*HEAD_DIM] __half  (per-warp V double buffer)
    //   s_score[4][16*TILE]      float   (per-warp)
    //   s_prob[4][16*TILE]       __half  (per-warp)
    //   s_q[16*HEAD_DIM]         __half  (shared across all 4 warps)
    //   fp4_lut[16]              __half
    extern __shared__ char smem[];
    constexpr int SK_BYTES    = 4 * 2 * TILE * HEAD_DIM * (int)sizeof(__half);
    constexpr int SV_BYTES    = 4 * 2 * TILE * HEAD_DIM * (int)sizeof(__half);
    constexpr int SCORE_BYTES = 4 * 16 * TILE * (int)sizeof(float);
    constexpr int PROB_BYTES  = 4 * 16 * TILE * (int)sizeof(__half);
    constexpr int Q_BYTES     = 16 * HEAD_DIM * (int)sizeof(__half);
    constexpr int LUT_BYTES   = 16 * (int)sizeof(__half);
    constexpr int OFF_SK    = 0;
    constexpr int OFF_SV    = OFF_SK + SK_BYTES;
    constexpr int OFF_SCORE = OFF_SV + SV_BYTES;
    constexpr int OFF_PROB  = OFF_SCORE + SCORE_BYTES;
    constexpr int OFF_Q     = OFF_PROB + PROB_BYTES;
    constexpr int OFF_LUT   = OFF_Q + Q_BYTES;

    __half (*sk)[2][TILE * HEAD_DIM] = reinterpret_cast<__half (*)[2][TILE * HEAD_DIM]>(smem + OFF_SK);
    __half (*sv)[2][TILE * HEAD_DIM] = reinterpret_cast<__half (*)[2][TILE * HEAD_DIM]>(smem + OFF_SV);
    float  (*s_score)[16 * TILE]     = reinterpret_cast<float (*)[16 * TILE]>(smem + OFF_SCORE);
    __half (*s_prob)[16 * TILE]      = reinterpret_cast<__half (*)[16 * TILE]>(smem + OFF_PROB);
    __half* s_q     = reinterpret_cast<__half*>(smem + OFF_Q);
    __half* fp4_lut = reinterpret_cast<__half*>(smem + OFF_LUT);

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int split_idx = blockIdx.z * 4 + warp_id;
    const int gqa = num_heads / num_kv_heads;
    const int group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    fragment<matrix_a, 16, 16, 16, __half, row_major> a[NT8];
    fragment<matrix_b, 16, 16, 16, __half, col_major> b_frag;
    fragment<matrix_b, 16, 16, 16, __half, row_major> vb;
    fragment<matrix_a, 16, 16, 16, __half, row_major> pa;
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<accumulator, 16, 16, 16, float> acc[NT8];

    // Padded Q: rows [0, gqa) = the query heads, rest zero. All 4 warps
    // redundantly write the same shared s_q (simpler and safe).
    for (int i = lane; i < 16 * HEAD_DIM; i += 32) s_q[i] = __float2half(0.0f);
    __syncthreads();
    const int head_base = kv_head * gqa;
    for (int i = lane; i < gqa * HEAD_DIM; i += 32) {
        int h = head_base + i / HEAD_DIM;
        int d = i % HEAD_DIM;
        s_q[i] = __float2half(psp_to_float<scalar_t>(
            q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d]));
    }
    #pragma unroll
    for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a[kt], s_q + kt * 16, HEAD_DIM);
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[nt8], 0.0f);

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int num_tiles_total = num_blocks * SUB_TILES;
    const int tiles_per_split = (num_tiles_total + num_splits - 1) / num_splits;
    const int tile_start = split_idx * tiles_per_split;
    const int tile_end = min(tile_start + tiles_per_split, num_tiles_total);
    const int num_tiles = tile_end - tile_start;

    const int block_bytes_per_head = BLOCK_BYTES;
    const __nv_fp8_interpretation_t interp = (fp8_fmt == 2) ? __NV_E5M2 : __NV_E4M3;

    __half (*skw)[TILE * HEAD_DIM] = sk[warp_id];
    __half (*svw)[TILE * HEAD_DIM] = sv[warp_id];
    float* s_score_w = s_score[warp_id];
    __half* s_prob_w = s_prob[warp_id];

    // Prologue: prefetch tile 0 into buffer 0. Guarded so empty splits
    // (num_splits > num_tiles_total) never dereference out-of-range.
    if (num_tiles > 0) {
        const int b0 = tile_start / SUB_TILES;
        const int sub0 = tile_start % SUB_TILES;
        const int pb0 = block_tables[seq_idx * max_blocks_per_seq + b0];
#if PSP_KV_TOKEN_MAJOR
        const uint8_t* k0 = k_cache + block_offsets[pb0]
                          + (size_t)sub0 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0]
                          + (size_t)sub0 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
        cp_async_tc_strided(reinterpret_cast<uint8_t*>(skw[0]), k0, lane, TILE, HEAD_DIM, num_kv_heads);
        cp_async_tc_strided(reinterpret_cast<uint8_t*>(svw[0]), v0, lane, TILE, HEAD_DIM, num_kv_heads);
#else
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * block_bytes_per_head
                          + (size_t)sub0 * TILE * HEAD_DIM;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * block_bytes_per_head
                          + (size_t)sub0 * TILE * HEAD_DIM;
        cp_async_tc(reinterpret_cast<uint8_t*>(skw[0]), k0, lane, TILE * HEAD_DIM);
        cp_async_tc(reinterpret_cast<uint8_t*>(svw[0]), v0, lane, TILE * HEAD_DIM);
#endif
    }

    // Each warp independently streams its own split through its own
    // double-buffered K/V pair: prefetch tile n+1 into `nxt` while computing
    // tile n from `cur`. Only __syncwarp() is used so warps with differing
    // tile counts (empty trailing splits) can never deadlock on a barrier.
    for (int n = 0; n < num_tiles; n++) {
        const int b = (tile_start + n) / SUB_TILES;
        const int sub = (tile_start + n) % SUB_TILES;
        const int cur = n & 1;
        const int nxt = cur ^ 1;

        // Prefetch tile n+1 (2 async groups: K then V) into the other buffer.
        if (n + 1 < num_tiles) {
            const int b1 = (tile_start + n + 1) / SUB_TILES;
            const int sub1 = (tile_start + n + 1) % SUB_TILES;
            const int pb1 = block_tables[seq_idx * max_blocks_per_seq + b1];
#if PSP_KV_TOKEN_MAJOR
            const uint8_t* k1 = k_cache + block_offsets[pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
            cp_async_tc_strided(reinterpret_cast<uint8_t*>(skw[nxt]), k1, lane, TILE, HEAD_DIM, num_kv_heads);
            cp_async_tc_strided(reinterpret_cast<uint8_t*>(svw[nxt]), v1, lane, TILE, HEAD_DIM, num_kv_heads);
#else
            const uint8_t* k1 = k_cache + block_offsets[pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM;
            cp_async_tc(reinterpret_cast<uint8_t*>(skw[nxt]), k1, lane, TILE * HEAD_DIM);
            cp_async_tc(reinterpret_cast<uint8_t*>(svw[nxt]), v1, lane, TILE * HEAD_DIM);
#endif
        }

        // Wait for the current tile's copy, keeping the 2 prefetch groups
        // outstanding so they overlap the compute below.
        if (n + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 2;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncwarp();

        const int start_token = b * BLOCK_SIZE + sub * TILE;
        const int tokens_in_block = min(TILE, context_len - start_token);
        const int physical_block = block_tables[seq_idx * max_blocks_per_seq + b];
        const float k_scale = scale_table[((int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];
        const float v_scale = scale_table[((int64_t)num_total_blocks * num_kv_heads
                                          + (int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];

        // fp8 -> fp16 dequant in place (reverse order so the 2x fp16 write
        // never clobbers a not-yet-read fp8).
        uint8_t* skv = reinterpret_cast<uint8_t*>(skw[cur]);
        uint8_t* svv = reinterpret_cast<uint8_t*>(svw[cur]);
        for (int p = (TILE * HEAD_DIM / 2) - 1 - lane; p >= 0; p -= 32) {
            __nv_fp8x2_storage_t kb = *reinterpret_cast<const __nv_fp8x2_storage_t*>(skv + p * 2);
            __nv_fp8x2_storage_t vb = *reinterpret_cast<const __nv_fp8x2_storage_t*>(svv + p * 2);
            __half2 kh = __half2(__nv_cvt_fp8x2_to_halfraw2(kb, interp));
            __half2 vh = __half2(__nv_cvt_fp8x2_to_halfraw2(vb, interp));
            skw[cur][p * 2 + 0] = kh.x;
            skw[cur][p * 2 + 1] = kh.y;
            svw[cur][p * 2 + 0] = vh.x;
            svw[cur][p * 2 + 1] = vh.y;
        }
        __syncwarp();

        // QK -> scores [16, TILE], then fold the fp32 softmax + K scales.
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_frag, skw[cur] + nt * 16 * HEAD_DIM + kt * 16, HEAD_DIM);
                mma_sync(c, a[kt], b_frag, c);
            }
            const float qk_scale = scale * k_scale;
            for (int i = 0; i < c.num_elements; i++) c.x[i] *= qk_scale;
            store_matrix_sync(s_score_w + nt * 16, c, TILE, mem_row_major);
        }
        __syncwarp();

        // per-row online softmax (2 rows per thread), masked to valid tokens
        for (int r = group; r < 16; r += 8) {
            // Padding rows (r >= gqa) hold zero Q and never reach the output;
            // their softmax is pure overhead.
            if (r >= gqa) continue;
            float mx = -1e30f;
            for (int cc = 0; cc < tokens_in_block; cc++) mx = fmaxf(mx, s_score_w[r * TILE + cc]);
            float& rmax = (r == group) ? rmax0 : rmax1;
            float& rsum = (r == group) ? rsum0 : rsum1;
            float m_new = fmaxf(rmax, mx);
            float rescale_old = exp2f((rmax - m_new) * log2e);
            float rescale_new = exp2f((mx - m_new) * log2e);
            rsum *= rescale_old;
            float tsum = 0.0f;
            for (int cc = 0; cc < TILE; cc++) {
                float e = (cc < tokens_in_block)
                    ? exp2f((s_score_w[r * TILE + cc] - mx) * log2e) : 0.0f;
                s_prob_w[r * TILE + cc] = __float2half(e * rescale_new);
                tsum += e;
            }
            rsum += tsum * rescale_new;
            rmax = m_new;
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                if (r == group) {
                    acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                    acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                } else {
                    acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                    acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                }
            }
        }
        __syncwarp();

        // PV: acc += (prob @ V_tile) * v_scale (fp32 V scale applied after the
        // mma to preserve the reference precision).
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            load_matrix_sync(pa, s_prob_w + nt * 16, TILE);
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                fill_fragment(c, 0.0f);
                load_matrix_sync(vb, svw[cur] + nt * 16 * HEAD_DIM + nt8 * 16, HEAD_DIM);
                mma_sync(c, pa, vb, c);
                for (int i = 0; i < c.num_elements; i++) acc[nt8].x[i] += c.x[i] * v_scale;
            }
        }
        __syncwarp();
    }

    // Output partials: per (kv_head, seq, split, head, dim). Same layout as the
    // single-warp kernel so the existing merge kernel works unchanged.
    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

// ============================================================================
// block-scaled int8 (W8A8) tensor-core decode path.
//
// K and V are stored as int8 (1 byte/elem, block-scaled). K is fed directly to
// the int8 mma.sync.aligned.m16n16k16.s8 (2x the fp16 MMA throughput); Q is
// quantized to int8 in-kernel with per-16-dim-group scales
// q_scale[group] = max_abs(q)/127. The QK accumulator is int32 per 16-dim
// K-chunk and is rescaled by
// q_scale[group] * k_sc[group] to recover the true scores, then the SAME online
// softmax + fp16-WMMA PV as the fp8 path runs (V is dequantized int8->fp16; the
// fp16 V scale is applied per 16-dim group after the MMA).
// TILE=16, one warp, grid (num_kv_heads, num_seqs, num_splits); the partials
// layout matches the fp8-TC kernel so the existing merge kernel is unchanged.
// ============================================================================
template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_int8_tc_kernel(
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    const float* __restrict__ scale_table,  // [2, num_blocks, num_kv_heads, num_groups]
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int num_total_blocks)
{
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    constexpr int TILE = 16;                     // tokens per sub-tile
    constexpr int NT = TILE / 16;                // N-tiles per sub-tile (=1)
    constexpr int SUB_TILES = BLOCK_SIZE / TILE; // sub-tiles per block
    constexpr int BLOCK_BYTES = BLOCK_SIZE * HEAD_DIM;  // int8 = 1 byte/elem
    // Padded int8 smem row stride (bytes): 128 -> 144 so each 16-byte wmma row
    // lands on a shifted bank phase instead of the same 32 banks (128 % 32 == 0).
    // 144 = HEAD_DIM + 16 is still a multiple of 16 for the wmma ldm.
    constexpr int SMEM_STRIDE = HEAD_DIM + 16;

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int gqa = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    __shared__ signed char s_q_int8[16 * SMEM_STRIDE];
    __shared__ signed char sk[2][TILE * SMEM_STRIDE];
    __shared__ signed char sv_int8[2][TILE * SMEM_STRIDE];
    __shared__ __half sv[2][TILE * HEAD_DIM];
    __shared__ float s_score[16 * TILE];
    __shared__ __half s_prob[16 * TILE];

    fragment<matrix_a, 16, 16, 16, signed char, row_major> a_i[NT8];
    fragment<matrix_b, 16, 16, 16, signed char, col_major> b_i;
    // A single reused int32 accumulator per K-chunk: per-group K scales require
    // the fp32 conversion + scale + sum per 16-dim chunk (the int8 MMA cannot
    // scale an int32 accumulator mid-accumulation), so each chunk zero-fills
    // and MMA's into the same c_i, then accumulates into c_f in kt order.
    fragment<accumulator, 16, 16, 16, int> c_i;
    fragment<accumulator, 16, 16, 16, float> c_f;
    fragment<matrix_b, 16, 16, 16, __half, row_major> vb;
    fragment<matrix_a, 16, 16, 16, __half, row_major> pa;
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<accumulator, 16, 16, 16, float> acc[NT8];

    // Padded Q: rows [0, gqa) = the query heads, rest zero. Quantize Q to int8
    // with a per-16-dim-group max-abs scale (q_scale[g] = max_abs(q)/127, one
    // max per group over the gqa query heads via a register scan + warp reduce),
    // matching the per-group K scales. A FIXED 1/127 scale flips greedy tokens
    // (|q|>1 outliers clip to 127), so the max-based scale is required.
    for (int i = tid; i < 16 * SMEM_STRIDE; i += 32) s_q_int8[i] = 0;
    const int head_base = kv_head * gqa;
    float q_scale[NT8];
    #pragma unroll
    for (int g = 0; g < NT8; g++) q_scale[g] = 0.0f;
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int h = head_base + i / HEAD_DIM;
        int d = i % HEAD_DIM;
        int g = d / 16;
        float qv = psp_to_float<scalar_t>(
            q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d]);
        q_scale[g] = fmaxf(q_scale[g], fabsf(qv));
    }
    #pragma unroll
    for (int g = 0; g < NT8; g++) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            q_scale[g] = fmaxf(q_scale[g], __shfl_xor_sync(0xffffffffu, q_scale[g], o));
        q_scale[g] /= 127.0f;
        if (q_scale[g] < 1e-8f) q_scale[g] = 1.0f;
    }
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int row = i / HEAD_DIM;
        int h = head_base + row;
        int d = i % HEAD_DIM;
        int g = d / 16;
        float qv = psp_to_float<scalar_t>(
            q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d]);
        s_q_int8[row * SMEM_STRIDE + d] = quantize_int8(qv / q_scale[g]);
    }
    __syncthreads();
    #pragma unroll
    for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a_i[kt], s_q_int8 + kt * 16, SMEM_STRIDE);
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[nt8], 0.0f);

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
    const int split_start = split_idx * blocks_per_split;
    const int split_end = min(split_start + blocks_per_split, num_blocks);
    const int chunk_blocks = split_end - split_start;

    const int block_bytes_per_head = BLOCK_BYTES;

    // Prologue: prefetch tile 0 (16 tokens) into the first buffer. Guarded so
    // empty splits (num_splits > num_blocks) never dereference out-of-range.
    const int num_tiles = chunk_blocks * SUB_TILES;
    if (num_tiles > 0) {
        const int pb0 = block_tables[seq_idx * max_blocks_per_seq + split_start];
#if PSP_KV_TOKEN_MAJOR
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * HEAD_DIM;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * HEAD_DIM;
        cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(sk[0]), k0, tid, TILE, HEAD_DIM, num_kv_heads, SMEM_STRIDE);
        cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(sv_int8[0]), v0, tid, TILE, HEAD_DIM, num_kv_heads, SMEM_STRIDE);
#else
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * block_bytes_per_head;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * block_bytes_per_head;
        cp_async_tc_pad(reinterpret_cast<uint8_t*>(sk[0]), k0, tid, TILE * HEAD_DIM, HEAD_DIM, SMEM_STRIDE);
        cp_async_tc_pad(reinterpret_cast<uint8_t*>(sv_int8[0]), v0, tid, TILE * HEAD_DIM, HEAD_DIM, SMEM_STRIDE);
#endif
    }

    for (int n = 0; n < num_tiles; n++) {
        const int b = split_start + n / SUB_TILES;
        const int sub = n % SUB_TILES;
        const int cur = n & 1;
        const int nxt = cur ^ 1;

        // Prefetch tile n+1 (2 async groups) so it overlaps the compute.
        if (n + 1 < num_tiles) {
            const int b1 = split_start + (n + 1) / SUB_TILES;
            const int sub1 = (n + 1) % SUB_TILES;
            const int pb1 = block_tables[seq_idx * max_blocks_per_seq + b1];
#if PSP_KV_TOKEN_MAJOR
            const uint8_t* k1 = k_cache + block_offsets[pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_DIM) + (size_t)kv_head * HEAD_DIM;
            cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(sk[nxt]), k1, tid, TILE, HEAD_DIM, num_kv_heads, SMEM_STRIDE);
            cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(sv_int8[nxt]), v1, tid, TILE, HEAD_DIM, num_kv_heads, SMEM_STRIDE);
#else
            const uint8_t* k1 = k_cache + block_offsets[pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_DIM;
            cp_async_tc_pad(reinterpret_cast<uint8_t*>(sk[nxt]), k1, tid, TILE * HEAD_DIM, HEAD_DIM, SMEM_STRIDE);
            cp_async_tc_pad(reinterpret_cast<uint8_t*>(sv_int8[nxt]), v1, tid, TILE * HEAD_DIM, HEAD_DIM, SMEM_STRIDE);
#endif
        }

        // Wait for the current tile's copy, keeping the 2 prefetch groups
        // outstanding so they overlap the compute below.
        if (n + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 2;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncthreads();

        const int start_token = b * BLOCK_SIZE + sub * TILE;
        const int tokens_in_block = min(TILE, context_len - start_token);
        const int physical_block = block_tables[seq_idx * max_blocks_per_seq + b];
        const int num_groups = psp_kv_num_groups(HEAD_DIM);
        float k_sc[NT8], v_sc[NT8];
        #pragma unroll
        for (int g = 0; g < NT8; g++) {
            const int sg = g / CHUNKS_PER_GROUP;
            k_sc[g] = scale_table[((int64_t)physical_block * num_kv_heads + kv_head) * num_groups + sg];
            v_sc[g] = scale_table[((int64_t)num_total_blocks * num_kv_heads
                                    + (int64_t)physical_block * num_kv_heads + kv_head) * num_groups + sg];
        }

        // Dequantize V int8 -> fp16 (separate buffers, so no in-place hazard).
        for (int i = tid; i < TILE * HEAD_DIM; i += 32) {
            const int t = i / HEAD_DIM;
            const int d = i - t * HEAD_DIM;
            sv[cur][i] = __float2half(dequantize_int8(sv_int8[cur][t * SMEM_STRIDE + d]));
        }
        __syncthreads();

        // QK^T via the int8 MMA: scores [16, TILE] in int32, then rescale by
        // q_scale[kt] * k_sc[kt] * softmax_scale per 16-dim K-chunk into the fp32
        // score tile (per-group K and Q scales, mirroring the int4 path). Each
        // chunk zero-fills and MMA's into the same c_i, then converts + scales +
        // sums into c_f in the same kt order (bit-identical to 8 accumulators).
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            fill_fragment(c_f, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_i, sk[cur] + nt * 16 * SMEM_STRIDE + kt * 16, SMEM_STRIDE);
                fill_fragment(c_i, 0);
                mma_sync(c_i, a_i[kt], b_i, c_i);
                const float gs = scale * k_sc[kt] * q_scale[kt];
                #pragma unroll
                for (int i = 0; i < c_i.num_elements; i++) c_f.x[i] += __int2float_rn(c_i.x[i]) * gs;
            }
            store_matrix_sync(s_score + nt * 16, c_f, TILE, mem_row_major);
        }
        __syncthreads();

        // per-row online softmax (2 rows per thread), masked to valid tokens.
        for (int r = group; r < 16; r += 8) {
            // Padding rows (r >= gqa) hold zero Q and never reach the output;
            // their softmax is pure overhead.
            if (r >= gqa) continue;
            float mx = -1e30f;
            for (int cc = 0; cc < tokens_in_block; cc++) mx = fmaxf(mx, s_score[r * TILE + cc]);
            float& rmax = (r == group) ? rmax0 : rmax1;
            float& rsum = (r == group) ? rsum0 : rsum1;
            float m_new = fmaxf(rmax, mx);
            float rescale_old = exp2f((rmax - m_new) * log2e);
            float rescale_new = exp2f((mx - m_new) * log2e);
            rsum *= rescale_old;
            float tsum = 0.0f;
            for (int cc = 0; cc < TILE; cc++) {
                float e = (cc < tokens_in_block)
                    ? exp2f((s_score[r * TILE + cc] - mx) * log2e) : 0.0f;
                s_prob[r * TILE + cc] = __float2half(e * rescale_new);
                tsum += e;
            }
            rsum += tsum * rescale_new;
            rmax = m_new;
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                if (r == group) {
                    acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                    acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                } else {
                    acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                    acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                }
            }
        }
        __syncthreads();

        // PV: acc += (prob @ V_tile) * v_sc[nt8] (fp16 WMMA, V dequantized,
        // per-group V scale applied per 16-dim chunk).
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            load_matrix_sync(pa, s_prob + nt * 16, TILE);
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                fill_fragment(c, 0.0f);
                load_matrix_sync(vb, sv[cur] + nt * 16 * HEAD_DIM + nt8 * 16, HEAD_DIM);
                mma_sync(c, pa, vb, c);
                for (int i = 0; i < c.num_elements; i++) acc[nt8].x[i] += c.x[i] * v_sc[nt8];
            }
        }
        __syncthreads();
    }

    // Output partials: per (kv_head, seq, split, head, dim). Same layout as the
    // fp8-TC kernel so the existing merge kernel works unchanged.
    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

// ============================================================================
// 4-warp integer tensor-core decode (INT8 and INT4 inner types): each CTA
// processes 4 consecutive split-K splits, one per warp (128 threads). K and V
// are kept in smem as int8 and fed directly to mma.m16n16k16.s8 (no fp dequant).
//   FMT=4 -> int8 (1 byte/elem, per-group scale).
//   FMT=3 -> int4 (2 elems/byte, sign-magnitude -7..7, dequantized to int8 in
//            smem, per-group scale).
// Q is quantized to int8 in-kernel (q_scale[group] = max_abs(q)/127, one per
// 16-dim group) and the softmax
// probabilities are quantized to int8 too, so both QK and PV use the int8 MMA
// (V never dequantizes to fp16). Dynamic smem ~39KB (HEAD_DIM=128). Partials
// layout and the merge kernel are unchanged.
// ============================================================================
template <int HEAD_DIM, typename scalar_t, int FMT>
__global__ void paged_attention_enhanced_int_tc_4warp_kernel(
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    const float* __restrict__ scale_table,  // [2, num_blocks, num_kv_heads, num_groups]
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int num_total_blocks)
{
    constexpr bool INT4 = (FMT == 3);
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    constexpr int TILE = 16;
    constexpr int NT = TILE / 16;                 // N-tiles per sub-tile (=1)
    constexpr int SUB_TILES = BLOCK_SIZE / TILE;  // sub-tiles per block
    // int8 = 1 byte/elem; int4 = 0.5 byte/elem (2 packed per byte).
    constexpr int HEAD_BYTES = HEAD_DIM / (INT4 ? 2 : 1);   // gmem bytes per (token, head) row
    constexpr int BLOCK_BYTES = BLOCK_SIZE * HEAD_BYTES;
    // Padded int8 smem row stride (bytes): 128 -> 144 so each 16-byte wmma row
    // lands on a shifted bank phase instead of the same 32 banks (128 % 32 == 0).
    // 144 = HEAD_DIM + 16 is still a multiple of 16 for the wmma ldm.
    constexpr int SMEM_STRIDE = HEAD_DIM + 16;

    // Dynamic shared memory layout (byte offsets). V stays int8 (no fp16 V
    // buffer): the probabilities are quantized to int8 too, so the PV uses the
    // int8 MMA and V never needs dequantizing to fp16. This halves the per-warp
    // V footprint, dropping total smem from ~72KB to ~39KB so 2 CTAs fit per SM.
    //   sk[4][2][TILE*STRIDE]   signed char  (per-warp int8 K double buffer)
    //   sv[4][2][TILE*STRIDE]   signed char  (per-warp int8 V double buffer)
    //   s_score[4][16*TILE]     float        (per-warp fp32 scores)
    //   s_prob[4][16*TILE]      signed char  (per-warp int8 probabilities)
    //   s_q_int8[16*STRIDE]     signed char  (shared across all 4 warps)
    extern __shared__ char smem[];
    constexpr int SK_BYTES    = 4 * 2 * TILE * SMEM_STRIDE * (int)sizeof(signed char);
    constexpr int SV_BYTES    = 4 * 2 * TILE * SMEM_STRIDE * (int)sizeof(signed char);
    constexpr int SCORE_BYTES = 4 * 16 * TILE * (int)sizeof(float);
    constexpr int PROB_BYTES  = 4 * 16 * TILE * (int)sizeof(signed char);
    constexpr int Q_BYTES     = 16 * SMEM_STRIDE * (int)sizeof(signed char);
    constexpr int OFF_SK    = 0;
    constexpr int OFF_SV    = OFF_SK + SK_BYTES;
    constexpr int OFF_SCORE = OFF_SV + SV_BYTES;
    constexpr int OFF_PROB  = OFF_SCORE + SCORE_BYTES;
    constexpr int OFF_Q     = OFF_PROB + PROB_BYTES;

    signed char (*sk)[2][TILE * SMEM_STRIDE] = reinterpret_cast<signed char (*)[2][TILE * SMEM_STRIDE]>(smem + OFF_SK);
    signed char (*sv)[2][TILE * SMEM_STRIDE] = reinterpret_cast<signed char (*)[2][TILE * SMEM_STRIDE]>(smem + OFF_SV);
    float  (*s_score)[16 * TILE]             = reinterpret_cast<float (*)[16 * TILE]>(smem + OFF_SCORE);
    signed char (*s_prob)[16 * TILE]         = reinterpret_cast<signed char (*)[16 * TILE]>(smem + OFF_PROB);
    signed char* s_q_int8                    = reinterpret_cast<signed char*>(smem + OFF_Q);

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int split_idx = blockIdx.z * 4 + warp_id;
    const int gqa = num_heads / num_kv_heads;
    const int group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    fragment<matrix_a, 16, 16, 16, signed char, row_major> a_i[NT8];
    fragment<matrix_b, 16, 16, 16, signed char, col_major> b_i;
    // QK reuses a SINGLE int32 accumulator (c_p) across its 8 K-chunks: each
    // chunk is still zero-filled and MMA'd separately, so the int32 products
    // are bit-identical, and the fp32 conversion + per-group scale + sum runs
    // in the same kt order. This cuts the QK accumulator register footprint
    // from 8*8=64 int32 regs to 8 (the 8 independent accumulators previously
    // raised register pressure on the latency-critical QK loop). The int8 MMA
    // can only accumulate int32, so a single running int32 accumulator cannot
    // defer the per-group scales.
    fragment<accumulator, 16, 16, 16, int> c_p;
    // PV keeps 8 independent int32 accumulators for MMA ILP (c_pv); it is
    // never live at the same time as c_p, so this adds no peak pressure.
    fragment<accumulator, 16, 16, 16, int> c_pv[NT8];
    fragment<accumulator, 16, 16, 16, float> c_f;
    fragment<matrix_a, 16, 16, 16, signed char, row_major> pa_i;
    fragment<matrix_b, 16, 16, 16, signed char, row_major> vb_i;
    fragment<accumulator, 16, 16, 16, float> acc[NT8];

    // Padded Q: rows [0, gqa) = the query heads, rest zero. A FIXED q_scale =
    // 1/127 flips greedy tokens (the post-RMSNorm query has |q|>1 outliers that
    // clip to 127), so we keep the max-abs scale, but make it per-16-dim-group
    // (one max per group over the gqa query heads, via a register scan + warp
    // reduce) to match the per-group K scales. All 4 warps redundantly compute
    // the same q_scale[] and write the same shared s_q_int8.
    for (int i = lane; i < 16 * SMEM_STRIDE; i += 32) s_q_int8[i] = 0;
    __syncthreads();
    const int head_base = kv_head * gqa;
    float q_scale[NT8];
    #pragma unroll
    for (int g = 0; g < NT8; g++) q_scale[g] = 0.0f;
    for (int i = lane; i < gqa * HEAD_DIM; i += 32) {
        int h = head_base + i / HEAD_DIM;
        int d = i % HEAD_DIM;
        int g = d / 16;
        float qv = psp_to_float<scalar_t>(
            q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d]);
        q_scale[g] = fmaxf(q_scale[g], fabsf(qv));
    }
    #pragma unroll
    for (int g = 0; g < NT8; g++) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            q_scale[g] = fmaxf(q_scale[g], __shfl_xor_sync(0xffffffffu, q_scale[g], o));
        q_scale[g] /= 127.0f;
        if (q_scale[g] < 1e-8f) q_scale[g] = 1.0f;
    }
    for (int i = lane; i < gqa * HEAD_DIM; i += 32) {
        int row = i / HEAD_DIM;
        int h = head_base + row;
        int d = i % HEAD_DIM;
        int g = d / 16;
        float qv = psp_to_float<scalar_t>(
            q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d]);
        s_q_int8[row * SMEM_STRIDE + d] = quantize_int8(qv / q_scale[g]);
    }
    __syncthreads();
    #pragma unroll
    for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a_i[kt], s_q_int8 + kt * 16, SMEM_STRIDE);
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[nt8], 0.0f);

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
    const int split_start = split_idx * blocks_per_split;
    const int split_end = min(split_start + blocks_per_split, num_blocks);
    const int chunk_blocks = split_end - split_start;
    const int num_tiles = chunk_blocks * SUB_TILES;

    const int block_bytes_per_head = BLOCK_BYTES;

    signed char (*skw)[TILE * SMEM_STRIDE] = sk[warp_id];
    signed char (*svw)[TILE * SMEM_STRIDE] = sv[warp_id];
    float* s_score_w = s_score[warp_id];
    signed char* s_prob_w = s_prob[warp_id];

    // Prologue: prefetch tile 0 into buffer 0. Guarded so empty splits
    // (num_splits > num_blocks) never dereference out-of-range.
    if (num_tiles > 0) {
        const int pb0 = block_tables[seq_idx * max_blocks_per_seq + split_start];
#if PSP_KV_TOKEN_MAJOR
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * HEAD_BYTES;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * HEAD_BYTES;
        cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(skw[0]), k0, lane, TILE, HEAD_BYTES, num_kv_heads, SMEM_STRIDE);
        cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(svw[0]), v0, lane, TILE, HEAD_BYTES, num_kv_heads, SMEM_STRIDE);
#else
        const uint8_t* k0 = k_cache + block_offsets[pb0] + (size_t)kv_head * block_bytes_per_head;
        const uint8_t* v0 = v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * block_bytes_per_head;
        cp_async_tc_pad(reinterpret_cast<uint8_t*>(skw[0]), k0, lane, TILE * HEAD_BYTES, HEAD_BYTES, SMEM_STRIDE);
        cp_async_tc_pad(reinterpret_cast<uint8_t*>(svw[0]), v0, lane, TILE * HEAD_BYTES, HEAD_BYTES, SMEM_STRIDE);
#endif
    }

    // Each warp independently streams its own split through its own
    // double-buffered K/V pair: prefetch tile n+1 into `nxt` while computing
    // tile n from `cur`. Only __syncwarp() is used so warps with differing
    // tile counts (empty trailing splits) can never deadlock on a barrier.
    for (int n = 0; n < num_tiles; n++) {
        const int b = split_start + n / SUB_TILES;
        const int sub = n % SUB_TILES;
        const int cur = n & 1;
        const int nxt = cur ^ 1;

        // Prefetch tile n+1 (2 async groups: K then V) into the other buffer.
        if (n + 1 < num_tiles) {
            const int b1 = split_start + (n + 1) / SUB_TILES;
            const int sub1 = (n + 1) % SUB_TILES;
            const int pb1 = block_tables[seq_idx * max_blocks_per_seq + b1];
#if PSP_KV_TOKEN_MAJOR
            const uint8_t* k1 = k_cache + block_offsets[pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_BYTES) + (size_t)kv_head * HEAD_BYTES;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1]
                              + (size_t)sub1 * TILE * (num_kv_heads * HEAD_BYTES) + (size_t)kv_head * HEAD_BYTES;
            cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(skw[nxt]), k1, lane, TILE, HEAD_BYTES, num_kv_heads, SMEM_STRIDE);
            cp_async_tc_strided_pad(reinterpret_cast<uint8_t*>(svw[nxt]), v1, lane, TILE, HEAD_BYTES, num_kv_heads, SMEM_STRIDE);
#else
            const uint8_t* k1 = k_cache + block_offsets[pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_BYTES;
            const uint8_t* v1 = v_cache + block_offsets[num_total_blocks + pb1] + (size_t)kv_head * block_bytes_per_head
                              + (size_t)sub1 * TILE * HEAD_BYTES;
            cp_async_tc_pad(reinterpret_cast<uint8_t*>(skw[nxt]), k1, lane, TILE * HEAD_BYTES, HEAD_BYTES, SMEM_STRIDE);
            cp_async_tc_pad(reinterpret_cast<uint8_t*>(svw[nxt]), v1, lane, TILE * HEAD_BYTES, HEAD_BYTES, SMEM_STRIDE);
#endif
        }

        // Wait for the current tile's copy, keeping the 2 prefetch groups
        // outstanding so they overlap the compute below.
        if (n + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 2;");
        } else {
            asm volatile("cp.async.wait_group 0;");
        }
        __syncwarp();

        // int4 -> int8 dequant in place (reverse order so the 2x int8 write
        // never clobbers a not-yet-read packed int4 byte). The packed int4 bytes
        // now live at row*SMEM_STRIDE (padded), so dequant each token row
        // independently; rows never overlap (SMEM_STRIDE >= HEAD_DIM).
        // int8 (FMT=4) needs no dequant.
        if constexpr (INT4) {
            const int npack_per_row = HEAD_DIM / 2;
            uint8_t* skv = reinterpret_cast<uint8_t*>(skw[cur]);
            uint8_t* svv = reinterpret_cast<uint8_t*>(svw[cur]);
            #pragma unroll
            for (int t = 0; t < TILE; t++) {
                for (int p = npack_per_row - 1 - lane; p >= 0; p -= 32) {
                    uint8_t kb = skv[t * SMEM_STRIDE + p], vb = svv[t * SMEM_STRIDE + p];
                    skw[cur][t * SMEM_STRIDE + 2 * p]     = dequantize_int4_to_int8(kb & 0x0Fu);
                    skw[cur][t * SMEM_STRIDE + 2 * p + 1] = dequantize_int4_to_int8(kb >> 4);
                    svw[cur][t * SMEM_STRIDE + 2 * p]     = dequantize_int4_to_int8(vb & 0x0Fu);
                    svw[cur][t * SMEM_STRIDE + 2 * p + 1] = dequantize_int4_to_int8(vb >> 4);
                }
            }
            __syncwarp();
        }

        const int start_token = b * BLOCK_SIZE + sub * TILE;
        const int tokens_in_block = min(TILE, context_len - start_token);
        const int physical_block = block_tables[seq_idx * max_blocks_per_seq + b];
        // Per-scale-group K/V scales. int8 (FMT=4) and int4 (FMT=3) both have a
        // distinct per-group scale per 16-dim chunk (int8 tracks the K cache's
        // per-channel magnitude; a single head-level scale is ~8x coarser).
        const int num_groups = psp_kv_num_groups(HEAD_DIM);
        float k_sc[NT8], v_sc[NT8];
        #pragma unroll
        for (int g = 0; g < NT8; g++) {
            const int sg = g / CHUNKS_PER_GROUP;
            k_sc[g] = scale_table[((int64_t)physical_block * num_kv_heads + kv_head) * num_groups + sg];
            v_sc[g] = scale_table[((int64_t)num_total_blocks * num_kv_heads
                                    + (int64_t)physical_block * num_kv_heads + kv_head) * num_groups + sg];
        }

        // QK^T via the int8 MMA: scores [16, TILE] in int32, then rescale by
        // softmax_scale * k_scale[kt] * q_scale[kt] into the fp32 score tile. Both
        // int8 and int4 apply per-scale-group (16-dim) K scales: a separate MMA
        // per K-chunk into its own int32 accumulator (c_p), converted to fp32
        // and scaled per group, then summed. Each chunk zero-fills and MMA's
        // into the same c_p, so the int32 products are bit-identical; the fp32
        // conversion + scale + sum runs in the same kt order.
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            fill_fragment(c_f, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_i, skw[cur] + nt * 16 * SMEM_STRIDE + kt * 16, SMEM_STRIDE);
                fill_fragment(c_p, 0);
                mma_sync(c_p, a_i[kt], b_i, c_p);
                const float gs = scale * k_sc[kt] * q_scale[kt];
                #pragma unroll
                for (int i = 0; i < c_p.num_elements; i++) c_f.x[i] += __int2float_rn(c_p.x[i]) * gs;
            }
            store_matrix_sync(s_score_w + nt * 16, c_f, TILE, mem_row_major);
        }
        __syncwarp();

        // per-row online softmax (2 rows per thread), masked to valid tokens.
        for (int r = group; r < 16; r += 8) {
            // Padding rows (r >= gqa) hold zero Q and never reach the output;
            // their softmax is pure overhead.
            if (r >= gqa) continue;
            float mx = -1e30f;
            for (int cc = 0; cc < tokens_in_block; cc++) mx = fmaxf(mx, s_score_w[r * TILE + cc]);
            float& rmax = (r == group) ? rmax0 : rmax1;
            float& rsum = (r == group) ? rsum0 : rsum1;
            float m_new = fmaxf(rmax, mx);
            float rescale_old = exp2f((rmax - m_new) * log2e);
            float rescale_new = exp2f((mx - m_new) * log2e);
            rsum *= rescale_old;
            float tsum = 0.0f;
            for (int cc = 0; cc < TILE; cc++) {
                float e = (cc < tokens_in_block)
                    ? exp2f((s_score_w[r * TILE + cc] - mx) * log2e) : 0.0f;
                // Quantize the (unnormalized) probability to int8: e and
                // rescale_new are both in (0, 1], so e*rescale_new*127 fits in
                // [0, 127]. The /127 is folded into the V scale after the PV MMA.
                s_prob_w[r * TILE + cc] = (signed char)__float2int_rn(e * rescale_new * 127.0f);
                tsum += e;
            }
            rsum += tsum * rescale_new;
            rmax = m_new;
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                if (r == group) {
                    acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                    acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                } else {
                    acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                    acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                }
            }
        }
        __syncwarp();

        // PV via the int8 MMA: acc += (prob_int8 @ V_int8) * (v_sc[nt8]/127).
        // The /127 recovers the int8 probability scale folded in the softmax.
        // v_sc is per-scale-group (16-dim) for both int8 and int4, so the /127
        // is applied per dim chunk after its own MMA.
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            load_matrix_sync(pa_i, s_prob_w + nt * 16, TILE);
            // Independent accumulators (c_pv[nt8]) so the 8 PV MMAs pipeline;
            // the conversion to float + scale runs after all MMAs are issued.
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                fill_fragment(c_pv[nt8], 0);
                load_matrix_sync(vb_i, svw[cur] + nt * 16 * SMEM_STRIDE + nt8 * 16, SMEM_STRIDE);
                mma_sync(c_pv[nt8], pa_i, vb_i, c_pv[nt8]);
            }
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                const float vs = v_sc[nt8] / 127.0f;
                for (int i = 0; i < c_pv[nt8].num_elements; i++) acc[nt8].x[i] += __int2float_rn(c_pv[nt8].x[i]) * vs;
            }
        }
        __syncwarp();
    }

    // Output partials: per (kv_head, seq, split, head, dim). Same layout as the
    // single-warp kernel so the existing merge kernel works unchanged.
    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

// ============================================================================
// Per-K/V tensor-core decode: K fp8 (e4m3/e5m2) + V fp4 (e2m1). Same fp16
// m16n16k16 tiles as the fp8 path, but the V is dequantized from fp4 (2 elems
// per byte) with its own byte stride and its own per-(block, head) scale.
// ============================================================================
template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_fp8pv_tc_kernel(
    scalar_t* __restrict__ out,
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,  // [K | V]
    const float* __restrict__ scale_table,       // [2, num_blocks, num_kv_heads]
    const uint8_t* __restrict__ precision_table, // per-block k_fmt | (v_fmt<<2)
    const uint8_t* __restrict__ k_fmt_table,     // [blocks, kv, groups] or nullptr
    const int32_t* __restrict__ k_row_offsets,   // [blocks, kv + 1] or nullptr
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int fp8_fmt,          // 1=e4m3, 2=e5m2 (used only for fp8 K)
    int num_total_blocks)
{
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    // K/V byte size per (block, kv_head): fp8 = 1 B/elem, fp4 = 0.5 B/elem.
    constexpr int BLOCK_BYTES_FP8 = BLOCK_SIZE * HEAD_DIM;
    constexpr int BLOCK_BYTES_FP4 = BLOCK_SIZE * HEAD_DIM / 2;

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int gqa = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    __shared__ __half s_q[16 * HEAD_DIM];
    // Single-buffered: this kernel stages one tile at a time, so the second
    // buffer only costs occupancy (8 KB per CTA, which is what limits how many
    // warps fit per SM). The packed-fp4 mode stages the packed bytes into a
    // separate buffer: the dequant expands them into the fixed-width half
    // grid, and the two layouts must not alias in shared memory.
    __shared__ __half sk[16 * HEAD_DIM];
    __shared__ __half sv[16 * HEAD_DIM];
    __shared__ uint8_t skp[16 * HEAD_DIM];
    __shared__ float s_score[16 * 16];
    __shared__ __half s_prob[16 * 16];
    // Byte-indexed LUT: one half2 per packed nibble pair, so the fp4 dequant is
    // one smem load + one half2 store per source byte instead of two LUT loads,
    // two nibble extractions and two stores.
    __shared__ __half2 fp4_lut2[256];

    fragment<matrix_a, 16, 16, 16, __half, row_major> a[NT8];
    fragment<matrix_b, 16, 16, 16, __half, col_major> b_frag;
    fragment<matrix_b, 16, 16, 16, __half, row_major> vb;
    fragment<matrix_a, 16, 16, 16, __half, row_major> pa;
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<accumulator, 16, 16, 16, float> acc[NT8];

    for (int i = tid; i < 16 * HEAD_DIM; i += 32) s_q[i] = __float2half(0.0f);
    __syncthreads();
    const int head_base = kv_head * gqa;
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int h = head_base + i / HEAD_DIM;
        int d = i % HEAD_DIM;
        s_q[i] = __float2half(psp_to_float<scalar_t>(
            q[(int64_t)seq_idx * num_heads * HEAD_DIM + (int64_t)h * HEAD_DIM + d]));
    }
    #pragma unroll
    for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a[kt], s_q + kt * 16, HEAD_DIM);
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[nt8], 0.0f);

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    // fp4 nibble LUT (16 half values): replaces the scalar dequantize_fp4_e2m1
    // arithmetic with a shared-memory lookup in the K/V dequant loop.
    for (int i = tid; i < 256; i += 32) {
        fp4_lut2[i] = __floats2half2_rn(dequantize_fp4_e2m1((uint8_t)(i & 0x0F)),
                                        dequantize_fp4_e2m1((uint8_t)(i >> 4)));
    }
    __syncthreads();

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
    const int split_start = split_idx * blocks_per_split;
    const int split_end = min(split_start + blocks_per_split, num_blocks);
    const int chunk_blocks = split_end - split_start;

    // The staging tiles are 16 tokens wide (sk/sv hold 16 x HEAD_DIM halves),
    // so a BLOCK_SIZE block is walked as BLOCK_SIZE / TILE consecutive tiles.
    constexpr int TILE = 16;
    const int64_t v_base_scale =
        (int64_t)num_total_blocks * num_kv_heads * psp_kv_num_groups(HEAD_DIM);

    for (int n = 0; n < chunk_blocks; n++) {
        const int b = split_start + n;
        const int pb = block_tables[seq_idx * max_blocks_per_seq + b];
        const int packed = (int)precision_table[pb];
        const int k_fmt = psp_kv_fmt_k(packed);
        const int v_fmt = psp_kv_fmt_v(packed);
        const int start_token = b * BLOCK_SIZE;
        const int tokens_in_block = min(BLOCK_SIZE, context_len - start_token);
        // K uses one scale for the whole head on the uniform path: the writer
        // broadcasts the head's max-abs across the K scale groups for fp8, so
        // group 0 carries the value the QK dot product needs. Mixed per-group
        // tables carry one scale per 16-dim group instead.
        const int k_gbase =
            ((int64_t)pb * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM);
        const float k_scale = scale_table[k_gbase];

        const uint8_t* k_fmt_row = (k_fmt_table != nullptr)
            ? k_fmt_table + (size_t)k_gbase : nullptr;
        float k_sc_mixed[NT8];
        #pragma unroll
        for (int nt8 = 0; nt8 < NT8; ++nt8)
            k_sc_mixed[nt8] = (k_fmt_row != nullptr) ? scale_table[k_gbase + nt8]
                                                     : 1.0f;
        // Per-group scales: the mixed-table writer stores one scale per
        // 16-dim group for EVERY row (fp4 and fp8 groups alike), so the fold
        // below must run for every row of a mixed block. The uniform engine
        // (no k_fmt_table) broadcasts one head scale to all groups, which
        // the qk_scale multiply below captures.

        // V keeps per-group scales (fp4 cannot tolerate the coarser head-wide
        // scale), and the PV loop consumes one 16-dim chunk per MMA, so read
        // one scale per chunk.
        float v_sc[NT8];
        #pragma unroll
        for (int nt8 = 0; nt8 < NT8; nt8++) {
            v_sc[nt8] = scale_table[
                v_base_scale
                + ((int64_t)pb * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)
                + nt8 / CHUNKS_PER_GROUP];
        }

        // Per-token and per-head byte strides of this block's K and V.
        const int k_row_bytes = (k_fmt == 3) ? HEAD_DIM / 2 : HEAD_DIM;
        const int v_row_bytes = (v_fmt == 3) ? HEAD_DIM / 2 : HEAD_DIM;
        // Packed-fp4 layout: this head's row length and its start offset come
        // from the per-block row-offset table; the token stride is the total
        // over all heads.
        const int32_t* k_ro = (k_row_offsets != nullptr)
            ? k_row_offsets + (size_t)pb * (num_kv_heads + 1) : nullptr;
        const int packed_row_bytes = (k_ro != nullptr)
            ? (int)(k_ro[kv_head + 1] - k_ro[kv_head]) : k_row_bytes;
        const int64_t packed_row_stride = (k_ro != nullptr)
            ? (int64_t)k_ro[num_kv_heads] : 0;
        // Token-major pages store (token, head) rows at
        // (token * num_kv_heads + head), so this head's rows start at
        // head * row_bytes and are strided by num_kv_heads * row_bytes.
#if PSP_KV_TOKEN_MAJOR
        const int64_t k_row_stride = (k_ro != nullptr)
            ? packed_row_stride : (int64_t)num_kv_heads * k_row_bytes;
        const int64_t v_row_stride = (int64_t)num_kv_heads * v_row_bytes;
        const uint8_t* k_blk = (k_ro != nullptr)
            ? k_cache + block_offsets[pb] + (size_t)k_ro[kv_head]
            : k_cache + block_offsets[pb] + (size_t)kv_head * k_row_bytes;
        const uint8_t* v_blk = v_cache + block_offsets[num_total_blocks + pb]
                             + (size_t)kv_head * v_row_bytes;
#else
        const int64_t k_row_stride = (k_ro != nullptr)
            ? packed_row_stride : k_row_bytes;
        const int64_t v_row_stride = v_row_bytes;
        const uint8_t* k_blk = (k_ro != nullptr)
            ? k_cache + block_offsets[pb] + (size_t)k_ro[kv_head]
            : k_cache + block_offsets[pb]
              + (size_t)kv_head * BLOCK_SIZE * k_row_bytes;
        const uint8_t* v_blk = v_cache + block_offsets[num_total_blocks + pb]
                             + (size_t)kv_head * BLOCK_SIZE * v_row_bytes;
#endif

        for (int sub = 0; sub * TILE < tokens_in_block; ++sub) {
            const int tok_off = sub * TILE;
            const int tokens_in_tile = min(TILE, tokens_in_block - tok_off);

            if (k_ro != nullptr) {
                // Packed: stage this head's rows into the separate packed
                // buffer, at the padded stride pitch (both the row length
                // and the token stride are 16-byte multiples).
                cp_async_rows(skp,
                              k_blk + (size_t)tok_off * k_row_stride, tid,
                              tokens_in_tile, packed_row_bytes,
                              k_row_stride, packed_row_bytes);
            } else if (k_fmt_row != nullptr) {
                // Mixed fixed-mode: stage into the separate byte buffer too.
                // The in-place byte->half conversion in sk would let row 0's
                // fp8 writes (halves 48..55 == bytes 96..111) clobber the
                // fp4 group's staged bytes before the fp4 lanes read them.
                cp_async_rows(skp,
                              k_blk + (size_t)tok_off * k_row_stride, tid,
                              tokens_in_tile, k_row_bytes,
                              k_row_stride, k_row_bytes);
            } else {
                cp_async_rows(reinterpret_cast<uint8_t*>(sk),
                              k_blk + (size_t)tok_off * k_row_stride, tid,
                              tokens_in_tile, k_row_bytes,
                              k_row_stride, HEAD_DIM);
            }
            cp_async_rows(reinterpret_cast<uint8_t*>(sv),
                          v_blk + (size_t)tok_off * v_row_stride, tid,
                          tokens_in_tile, v_row_bytes, v_row_stride,
                          (v_fmt == 3) ? HEAD_DIM / 2 : HEAD_DIM);
            asm volatile("cp.async.wait_group 0;");
            __syncthreads();

            // K/V -> fp16 in place for this tile. The packed and mixed
            // fixed-mode bytes come from the separate skp buffer; only the
            // uniform path converts sk in place.
            uint8_t* skv = (k_ro != nullptr || k_fmt_row != nullptr)
                ? skp : reinterpret_cast<uint8_t*>(sk);
            uint8_t* svv = reinterpret_cast<uint8_t*>(sv);
            const int lane_id = (int)threadIdx.x & 31;
            // fp4 tiles are unpacked byte-wise (one half2 per packed pair),
            // descending so the 4-byte write never clobbers an unread byte.
            if (k_fmt == 3) {
                for (int bb = (TILE * HEAD_DIM / 2) - 1 - lane_id; bb >= 0; bb -= 32)
                    reinterpret_cast<__half2*>(sk)[bb] = fp4_lut2[skv[bb]];
            }
            if (v_fmt == 3) {
                for (int bb = (TILE * HEAD_DIM / 2) - 1 - lane_id; bb >= 0; bb -= 32)
                    reinterpret_cast<__half2*>(sv)[bb] = fp4_lut2[svv[bb]];
            }
            for (int q = (TILE * HEAD_DIM / 4) - 1 - tid; q >= 0; q -= 32) {
                // Packed-fp4 rows: compute this quad's source byte offset from
                // the per-group packed widths.
                int pk_row_off = 0;
                if (k_ro != nullptr) {
                    const int dim0 = (q * 4) % HEAD_DIM;
                    const int pk_group = dim0 / PSP_KV_SCALE_GROUP;
                    int pk_goff = 0;
                    for (int g2 = 0; g2 < pk_group; ++g2) {
                        pk_goff += (k_fmt_row[g2] == 3) ? (PSP_KV_SCALE_GROUP / 2)
                                                        : PSP_KV_SCALE_GROUP;
                    }
                    pk_goff += (dim0 % PSP_KV_SCALE_GROUP)
                        / ((k_fmt_row[pk_group] == 3) ? 2 : 1);
                    pk_row_off = (q * 4 / HEAD_DIM) * packed_row_bytes + pk_goff;
                }
                if (k_fmt == 3 && k_ro == nullptr) {
                    // already unpacked above (whole-block fp4)
                } else if (k_fmt_row != nullptr
                           && k_fmt_row[((q * 4) % HEAD_DIM) / PSP_KV_SCALE_GROUP] == 3) {
                    if (k_ro != nullptr) {
                        // Packed per-group fp4: two elems per byte (low nibble
                        // = the even elem). All four elems read before any
                        // half is written.
                        const uint8_t pb0 = skv[pk_row_off + 0];
                        const uint8_t pb1 = skv[pk_row_off + 1];
                        sk[q * 4 + 0] = __float2half(dequantize_fp4_e2m1(pb0 & 0x0Fu));
                        sk[q * 4 + 1] = __float2half(dequantize_fp4_e2m1(pb0 >> 4));
                        sk[q * 4 + 2] = __float2half(dequantize_fp4_e2m1(pb1 & 0x0Fu));
                        sk[q * 4 + 3] = __float2half(dequantize_fp4_e2m1(pb1 >> 4));
                    } else {
                        // Fixed-mode per-group fp4: the low nibble of each
                        // 1-byte slot.
                        const uint8_t b0 = skv[q * 4 + 0] & 0x0Fu;
                        const uint8_t b1 = skv[q * 4 + 1] & 0x0Fu;
                        const uint8_t b2 = skv[q * 4 + 2] & 0x0Fu;
                        const uint8_t b3 = skv[q * 4 + 3] & 0x0Fu;
                        sk[q * 4 + 0] = __float2half(dequantize_fp4_e2m1(b0));
                        sk[q * 4 + 1] = __float2half(dequantize_fp4_e2m1(b1));
                        sk[q * 4 + 2] = __float2half(dequantize_fp4_e2m1(b2));
                        sk[q * 4 + 3] = __float2half(dequantize_fp4_e2m1(b3));
                    }
                } else {
                    const int k_src = (k_ro != nullptr) ? pk_row_off : q * 4;
                    float4 k4 = psp_packed_dequant4<scalar_t>(skv, k_src, k_fmt);
                    sk[q * 4 + 0] = __float2half(k4.x);
                    sk[q * 4 + 1] = __float2half(k4.y);
                    sk[q * 4 + 2] = __float2half(k4.z);
                    sk[q * 4 + 3] = __float2half(k4.w);
                }
                if (v_fmt == 3) {
                    // already unpacked above
                } else {
                    float4 v4 = psp_packed_dequant4<scalar_t>(svv, q * 4, v_fmt);
                    sv[q * 4 + 0] = __float2half(v4.x);
                    sv[q * 4 + 1] = __float2half(v4.y);
                    sv[q * 4 + 2] = __float2half(v4.z);
                    sv[q * 4 + 3] = __float2half(v4.w);
                }
            }
            // Mixed tables: fold each 16-dim chunk's K scale into the staged
            // halfs, so the QK MMA below only applies the softmax scale. The
            // barrier separates the fold from the dequant loop above: the
            // pair-wise fold reads elements other threads converted. Every
            // mixed-table row folds: the writer stores per-group scales for
            // fp8 groups too (only the uniform engine broadcasts one head
            // scale, captured by qk_scale below).
            if (k_fmt_row != nullptr) {
                __syncthreads();
                for (int q2 = (TILE * HEAD_DIM / 2) - 1 - tid; q2 >= 0; q2 -= 32) {
                    __half2 ks2 = __float2half2_rn(
                        k_sc_mixed[((2 * q2) % HEAD_DIM) / 16]);
                    reinterpret_cast<__half2*>(sk)[q2] =
                        __hmul2(reinterpret_cast<__half2*>(sk)[q2], ks2);
                }
            }
            __syncthreads();

            // QK -> scores [16, 16] for this tile, then fold the K scale in.
            // Mixed tables applied their per-group K scales during staging;
            // the uniform engine multiplies its head-broadcast scale here
            // together with the softmax scale.
            fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_frag, sk + kt * 16, HEAD_DIM);
                mma_sync(c, a[kt], b_frag, c);
            }
            const float qk_scale =
                (k_fmt_row != nullptr) ? scale : scale * k_scale;
            for (int e = 0; e < c.num_elements; e++) c.x[e] *= qk_scale;
            store_matrix_sync(s_score, c, 16, mem_row_major);
            __syncthreads();
            for (int r = group; r < 16; r += 8) {
                // Padding rows (r >= gqa) hold zero Q and never reach the output.
                if (r >= gqa) continue;
                float mx = -1e30f;
                for (int cc = 0; cc < tokens_in_tile; cc++) {
                    mx = fmaxf(mx, s_score[r * 16 + cc]);
                }
                float& rmax = (r == group) ? rmax0 : rmax1;
                float& rsum = (r == group) ? rsum0 : rsum1;
                float m_new = fmaxf(rmax, mx);
                float rescale_old = exp2f((rmax - m_new) * log2e);
                float rescale_new = exp2f((mx - m_new) * log2e);
                rsum *= rescale_old;
                float tsum = 0.0f;
                for (int cc = 0; cc < TILE; cc++) {
                    float e = (cc < tokens_in_tile)
                        ? exp2f((s_score[r * 16 + cc] - mx) * log2e) : 0.0f;
                    s_prob[r * 16 + cc] = __float2half(e * rescale_new);
                    tsum += e;
                }
                rsum += tsum * rescale_new;
                rmax = m_new;
                #pragma unroll
                for (int nt8 = 0; nt8 < NT8; nt8++) {
                    if (r == group) {
                        acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                        acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                    } else {
                        acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                        acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                    }
                }
            }
            __syncthreads();

            // PV: acc += (prob @ V_tile) * v_sc[chunk] for this tile.
            load_matrix_sync(pa, s_prob, 16);
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                fill_fragment(c, 0.0f);
                load_matrix_sync(vb, sv + nt8 * 16, HEAD_DIM);
                mma_sync(c, pa, vb, c);
                for (int e = 0; e < c.num_elements; e++) {
                    acc[nt8].x[e] += c.x[e] * v_sc[nt8];
                }
            }
            __syncthreads();
        }
    }

    // Output partials: per (kv_head, seq, split, head, dim).
    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

// ============================================================================
// Multi-token per-K/V tensor-core attention (batched-token path). Same fp8/fp4
// in-kernel dequant + fp16 m16n16k16 MMA as the decode kernel, but N query
// tokens per sequence share one K/V block read + dequant, amortizing the fp4
// dequant across tokens (the speculative-verify / mini-prefill shape).
// ============================================================================
template <int HEAD_DIM, int MAX_Q, typename scalar_t>
__global__ void paged_attention_enhanced_fp8pv_mt_kernel(
    scalar_t* __restrict__ out,               // [num_tokens, num_heads, HEAD_DIM]
    const scalar_t* __restrict__ q,           // [num_tokens, num_heads, HEAD_DIM]
    const scalar_t* __restrict__ key,         // [num_tokens, num_kv_heads, HEAD_DIM]
    const scalar_t* __restrict__ value,       // [num_tokens, num_kv_heads, HEAD_DIM]
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    const float* __restrict__ scale_table,
    const uint8_t* __restrict__ precision_table,
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int fp8_fmt,
    int num_total_blocks,
    int num_query_tokens)
{
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    constexpr int BLOCK_BYTES_FP8 = BLOCK_SIZE * HEAD_DIM;
    constexpr int BLOCK_BYTES_FP4 = BLOCK_SIZE * HEAD_DIM / 2;
    constexpr int BLOCK_BYTES_LOSSLESS = BLOCK_SIZE * HEAD_DIM * (int)sizeof(scalar_t);
    auto block_bytes = [&](int fmt) -> int {
        if (fmt == 0)      return BLOCK_BYTES_LOSSLESS;
        else if (fmt == 3) return BLOCK_BYTES_FP4;
        else               return BLOCK_BYTES_FP8;
    };

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int gqa = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;

    __shared__ __half s_q[16 * HEAD_DIM];
    __shared__ __half sk[2][16 * HEAD_DIM];
    __shared__ __half sv[2][16 * HEAD_DIM];
    __shared__ float s_score[16 * 16];
    __shared__ __half s_prob[16 * 16];
    __shared__ __half fp4_lut[16];

    fragment<matrix_a, 16, 16, 16, __half, row_major> a[NT8];
    fragment<matrix_b, 16, 16, 16, __half, col_major> b_frag;
    fragment<matrix_b, 16, 16, 16, __half, row_major> vb;
    fragment<matrix_a, 16, 16, 16, __half, row_major> pa;
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<accumulator, 16, 16, 16, float> acc[MAX_Q][NT8];

    float rmax[MAX_Q][2], rsum[MAX_Q][2];
    #pragma unroll
    for (int t = 0; t < MAX_Q; t++) {
        rmax[t][0] = rmax[t][1] = -1e30f;
        rsum[t][0] = rsum[t][1] = 0.0f;
        #pragma unroll
        for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[t][nt8], 0.0f);
    }

    if (tid < 16) fp4_lut[tid] = __float2half(dequantize_fp4_e2m1((uint8_t)tid));
    // Zero the padded Q rows (gqa..15) once; the per-token reload only fills
    // rows 0..gqa-1, and the m16n16k16 MMA reads all 16 rows.
    for (int i = tid; i < 16 * HEAD_DIM; i += 32) s_q[i] = __float2half(0.0f);
    __syncthreads();

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int head_base = kv_head * gqa;

    if (num_blocks > 0) {
        const int pb0 = block_tables[seq_idx * max_blocks_per_seq];
        const int p0_packed = (int)precision_table[pb0];
        const int kb0 = block_bytes(psp_kv_fmt_k(p0_packed));
        const int vb0 = block_bytes(psp_kv_fmt_v(p0_packed));
        cp_async_tc(reinterpret_cast<uint8_t*>(sk[0]),
                    k_cache + block_offsets[pb0] + (size_t)kv_head * kb0, tid, kb0);
        cp_async_tc(reinterpret_cast<uint8_t*>(sv[0]),
                    v_cache + block_offsets[num_total_blocks + pb0] + (size_t)kv_head * vb0, tid, vb0);
    }

    for (int n = 0; n < num_blocks; n++) {
        const int cur = n & 1;
        const int nxt = cur ^ 1;
        if (n + 1 < num_blocks) {
            const int pb1 = block_tables[seq_idx * max_blocks_per_seq + n + 1];
            const int p1_packed = (int)precision_table[pb1];
            const int kb1 = block_bytes(psp_kv_fmt_k(p1_packed));
            const int vb1 = block_bytes(psp_kv_fmt_v(p1_packed));
            cp_async_tc(reinterpret_cast<uint8_t*>(sk[nxt]),
                        k_cache + block_offsets[pb1] + (size_t)kv_head * kb1, tid, kb1);
            cp_async_tc(reinterpret_cast<uint8_t*>(sv[nxt]),
                        v_cache + block_offsets[num_total_blocks + pb1] + (size_t)kv_head * vb1, tid, vb1);
        }
        if (n + 1 < num_blocks) { asm volatile("cp.async.wait_group 2;"); }
        else { asm volatile("cp.async.wait_group 0;"); }
        __syncthreads();

        const int start_token = n * BLOCK_SIZE;
        const int tokens_in_block = min(BLOCK_SIZE, context_len - start_token);
        const int physical_block = block_tables[seq_idx * max_blocks_per_seq + n];
        const int packed = (int)precision_table[physical_block];
        const int k_fmt = psp_kv_fmt_k(packed);
        const int v_fmt = psp_kv_fmt_v(packed);
        const int64_t v_base_scale = (int64_t)num_total_blocks * num_kv_heads * psp_kv_num_groups(HEAD_DIM);
        const float k_scale = scale_table[((int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];
        const float v_scale = scale_table[v_base_scale + ((int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];

        uint8_t* skv = reinterpret_cast<uint8_t*>(sk[cur]);
        uint8_t* svv = reinterpret_cast<uint8_t*>(sv[cur]);
        for (int p = (BLOCK_SIZE * HEAD_DIM / 4) - 1 - tid; p >= 0; p -= 32) {
            if (k_fmt == 3) {
                uint16_t kb = *reinterpret_cast<const uint16_t*>(skv + p * 2);
                uint8_t b0 = (uint8_t)(kb & 0xFFu), b1 = (uint8_t)(kb >> 8);
                sk[cur][p * 4 + 0] = fp4_lut[b0 & 0x0F];
                sk[cur][p * 4 + 1] = fp4_lut[b0 >> 4];
                sk[cur][p * 4 + 2] = fp4_lut[b1 & 0x0F];
                sk[cur][p * 4 + 3] = fp4_lut[b1 >> 4];
            } else {
                float4 k4 = psp_packed_dequant4<scalar_t>(skv, p * 4, k_fmt);
                sk[cur][p * 4 + 0] = __float2half(k4.x);
                sk[cur][p * 4 + 1] = __float2half(k4.y);
                sk[cur][p * 4 + 2] = __float2half(k4.z);
                sk[cur][p * 4 + 3] = __float2half(k4.w);
            }
            if (v_fmt == 3) {
                uint16_t vb = *reinterpret_cast<const uint16_t*>(svv + p * 2);
                uint8_t b0 = (uint8_t)(vb & 0xFFu), b1 = (uint8_t)(vb >> 8);
                sv[cur][p * 4 + 0] = fp4_lut[b0 & 0x0F];
                sv[cur][p * 4 + 1] = fp4_lut[b0 >> 4];
                sv[cur][p * 4 + 2] = fp4_lut[b1 & 0x0F];
                sv[cur][p * 4 + 3] = fp4_lut[b1 >> 4];
            } else {
                float4 v4 = psp_packed_dequant4<scalar_t>(svv, p * 4, v_fmt);
                sv[cur][p * 4 + 0] = __float2half(v4.x);
                sv[cur][p * 4 + 1] = __float2half(v4.y);
                sv[cur][p * 4 + 2] = __float2half(v4.z);
                sv[cur][p * 4 + 3] = __float2half(v4.w);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < MAX_Q; t++) {
            if (t >= num_query_tokens) break;
            for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
                int h = head_base + i / HEAD_DIM;
                int d = i % HEAD_DIM;
                s_q[i] = __float2half(psp_to_float<scalar_t>(
                    q[((int64_t)seq_idx * num_query_tokens + t) * num_heads * HEAD_DIM
                      + (int64_t)h * HEAD_DIM + d]));
            }
            __syncthreads();
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a[kt], s_q + kt * 16, HEAD_DIM);

            fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_frag, sk[cur] + kt * 16, HEAD_DIM);
                mma_sync(c, a[kt], b_frag, c);
            }
            const float qk_scale = scale * k_scale;
            for (int i = 0; i < c.num_elements; i++) c.x[i] *= qk_scale;
            store_matrix_sync(s_score, c, 16, mem_row_major);
            __syncthreads();

            for (int r = group; r < 16; r += 8) {
                // Padding rows (r >= gqa) hold zero Q and never reach the output;
                // their softmax is pure overhead.
                if (r >= gqa) continue;
                float mx = -1e30f;
                for (int cc = 0; cc < tokens_in_block; cc++) mx = fmaxf(mx, s_score[r * 16 + cc]);
                float& rmaxv = (r == group) ? rmax[t][0] : rmax[t][1];
                float& rsumv = (r == group) ? rsum[t][0] : rsum[t][1];
                float m_new = fmaxf(rmaxv, mx);
                float rescale_old = exp2f((rmaxv - m_new) * log2e);
                float rescale_new = exp2f((mx - m_new) * log2e);
                rsumv *= rescale_old;
                float tsum = 0.0f;
                for (int cc = 0; cc < 16; cc++) {
                    float e = (cc < tokens_in_block)
                        ? exp2f((s_score[r * 16 + cc] - mx) * log2e) : 0.0f;
                    s_prob[r * 16 + cc] = __float2half(e * rescale_new);
                    tsum += e;
                }
                rsumv += tsum * rescale_new;
                rmaxv = m_new;
                #pragma unroll
                for (int nt8 = 0; nt8 < NT8; nt8++) {
                    if (r == group) {
                        acc[t][nt8].x[0] *= rescale_old; acc[t][nt8].x[1] *= rescale_old;
                        acc[t][nt8].x[4] *= rescale_old; acc[t][nt8].x[5] *= rescale_old;
                    } else {
                        acc[t][nt8].x[2] *= rescale_old; acc[t][nt8].x[3] *= rescale_old;
                        acc[t][nt8].x[6] *= rescale_old; acc[t][nt8].x[7] *= rescale_old;
                    }
                }
            }
            __syncthreads();

            load_matrix_sync(pa, s_prob, 16);
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                fill_fragment(c, 0.0f);
                load_matrix_sync(vb, sv[cur] + nt8 * 16, HEAD_DIM);
                mma_sync(c, pa, vb, c);
                for (int i = 0; i < c.num_elements; i++) acc[t][nt8].x[i] += c.x[i] * v_scale;
            }
            __syncthreads();
        }
    }

    // Causal draft-draft attention: query token t attends to draft tokens
    // 0..t-1 (the chunk-chunk block missing from the context-only path). Reuses
    // the sk/sv double buffers (free after the context loop); the fp16 draft
    // K/V are stored transposed (dim * 16 + token) to match the context `sk`
    // layout, with token slots [num_query_tokens, 16) zeroed.
    if (num_query_tokens > 1) {
        for (int i = tid; i < 16 * HEAD_DIM; i += 32) {
            sk[0][i] = __float2half(0.0f);
            sv[0][i] = __float2half(0.0f);
        }
        for (int j = 0; j < num_query_tokens; j++) {
            const int64_t db = ((int64_t)seq_idx * num_query_tokens + j) * num_kv_heads * HEAD_DIM
                             + (int64_t)kv_head * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += 32) {
                sk[0][j * HEAD_DIM + d] = __float2half(psp_to_float<scalar_t>(key[db + d]));
                sv[0][j * HEAD_DIM + d] = __float2half(psp_to_float<scalar_t>(value[db + d]));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < MAX_Q; t++) {
            if (t >= num_query_tokens) break;
            for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
                int h = head_base + i / HEAD_DIM;
                int d = i % HEAD_DIM;
                s_q[i] = __float2half(psp_to_float<scalar_t>(
                    q[((int64_t)seq_idx * num_query_tokens + t) * num_heads * HEAD_DIM
                      + (int64_t)h * HEAD_DIM + d]));
            }
            __syncthreads();
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) load_matrix_sync(a[kt], s_q + kt * 16, HEAD_DIM);

            fill_fragment(c, 0.0f);
            #pragma unroll
            for (int kt = 0; kt < NT8; kt++) {
                load_matrix_sync(b_frag, sk[0] + kt * 16, HEAD_DIM);
                mma_sync(c, a[kt], b_frag, c);
            }
            for (int i = 0; i < c.num_elements; i++) c.x[i] *= scale;
            store_matrix_sync(s_score, c, 16, mem_row_major);
            __syncthreads();

            for (int r = group; r < 16; r += 8) {
                // Padding rows (r >= gqa) hold zero Q and never reach the output;
                // their softmax is pure overhead.
                if (r >= gqa) continue;
                float mx = -1e30f;
                for (int cc = 0; cc <= t; cc++) mx = fmaxf(mx, s_score[r * 16 + cc]);
                float& rmaxv = (r == group) ? rmax[t][0] : rmax[t][1];
                float& rsumv = (r == group) ? rsum[t][0] : rsum[t][1];
                float m_new = fmaxf(rmaxv, mx);
                float rescale_old = exp2f((rmaxv - m_new) * log2e);
                float rescale_new = exp2f((mx - m_new) * log2e);
                rsumv *= rescale_old;
                float tsum = 0.0f;
                for (int cc = 0; cc < 16; cc++) {
                    float e = (cc <= t) ? exp2f((s_score[r * 16 + cc] - mx) * log2e) : 0.0f;
                    s_prob[r * 16 + cc] = __float2half(e * rescale_new);
                    tsum += e;
                }
                rsumv += tsum * rescale_new;
                rmaxv = m_new;
                #pragma unroll
                for (int nt8 = 0; nt8 < NT8; nt8++) {
                    if (r == group) {
                        acc[t][nt8].x[0] *= rescale_old; acc[t][nt8].x[1] *= rescale_old;
                        acc[t][nt8].x[4] *= rescale_old; acc[t][nt8].x[5] *= rescale_old;
                    } else {
                        acc[t][nt8].x[2] *= rescale_old; acc[t][nt8].x[3] *= rescale_old;
                        acc[t][nt8].x[6] *= rescale_old; acc[t][nt8].x[7] *= rescale_old;
                    }
                }
            }
            __syncthreads();

            load_matrix_sync(pa, s_prob, 16);
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                fill_fragment(c, 0.0f);
                load_matrix_sync(vb, sv[0] + nt8 * 16, HEAD_DIM);
                mma_sync(c, pa, vb, c);
                for (int i = 0; i < c.num_elements; i++) acc[t][nt8].x[i] += c.x[i];
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_Q; t++) {
        if (t >= num_query_tokens) break;
        const int out_head = head_base + group;
        if (group < gqa) {
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
                float inv = 1.0f / rsum[t][0];
                scalar_t* o = out + ((int64_t)seq_idx * num_query_tokens + t) * num_heads * HEAD_DIM
                             + (int64_t)out_head * HEAD_DIM;
                o[c0] = psp_from_float<scalar_t>(acc[t][nt8].x[0] * inv);
                o[c0 + 1] = psp_from_float<scalar_t>(acc[t][nt8].x[1] * inv);
                o[c1] = psp_from_float<scalar_t>(acc[t][nt8].x[4] * inv);
                o[c1 + 1] = psp_from_float<scalar_t>(acc[t][nt8].x[5] * inv);
            }
        }
    }
}

// ============================================================================
// fp8-query tensor-core decode path (PSPKV_FP8_QUERY=1). Quantizes the query to
// e4m3 (per-head max-abs scale) and reads the fp8 K cache directly for the QK
// m16n8k32 mma; the PV reuses the fp16 mma with the fp8 V dequantized. Enabled
// only behind the flag because the query quantization exceeds the fp32-query
// reference tolerance (~4.6%).
// ============================================================================
template <int HEAD_DIM, typename scalar_t>
__global__ void paged_attention_enhanced_fp8q_tc_kernel(
    float* __restrict__ partials,
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const uint32_t* __restrict__ block_offsets,
    const float* __restrict__ scale_table,
    int max_blocks_per_seq,
    int num_heads,
    int num_kv_heads,
    float scale,
    int num_splits,
    int fp8_fmt,
    int num_total_blocks)
{
    constexpr int NT8 = HEAD_DIM / 16;
    // Scale groups are PSPKV_SCALE_GROUP_SIZE wide (16 or 32 dims), so several
    // 16-dim MMA chunks may share one scale.
    constexpr int CHUNKS_PER_GROUP = PSP_KV_SCALE_GROUP / 16;
    constexpr int NK32 = HEAD_DIM / 32;
    constexpr int BLOCK_BYTES = BLOCK_SIZE * HEAD_DIM;

    const int kv_head = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int gqa = num_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const float log2e = 1.4426950408889634f;
    // m16n8k32 fragment layout: each thread holds 4 low-half + 4 high-half k
    // cols. A rows r0=lane/4, r1=r0+8; B n-col n=lane/4; k-base t4=(lane%4)*4.
    const int r0 = lane / 4, r1 = r0 + 8;
    const int n = lane / 4, t4 = (lane % 4) * 4;
    const __nv_fp8_interpretation_t interp = (fp8_fmt == 2) ? __NV_E5M2 : __NV_E4M3;

    __shared__ uint8_t s_q_fp8[16 * HEAD_DIM];
    __shared__ uint8_t sk_fp8[2][16 * HEAD_DIM];
    __shared__ __half sv[2][16 * HEAD_DIM];
    __shared__ float s_score[16 * 16];
    __shared__ __half s_prob[16 * 16];
    __shared__ unsigned int s_qscale_bits[16];

    fragment<matrix_a, 16, 16, 16, __half, row_major> pa;
    fragment<matrix_b, 16, 16, 16, __half, row_major> vb;
    fragment<accumulator, 16, 16, 16, float> c;
    fragment<accumulator, 16, 16, 16, float> acc[NT8];
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) fill_fragment(acc[nt8], 0.0f);

    // Query -> fp8 (e4m3) with the per-head max-abs scale.
    for (int i = tid; i < 16; i += 32) s_qscale_bits[i] = 0u;
    __syncthreads();
    const int head_base = kv_head * gqa;
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int h = i / HEAD_DIM, d = i % HEAD_DIM;
        float qv = psp_to_float<scalar_t>(q[(int64_t)seq_idx * num_heads * HEAD_DIM
                                     + (int64_t)(head_base + h) * HEAD_DIM + d]);
        atomicMax(&s_qscale_bits[h], __float_as_uint(fabsf(qv)));
    }
    __syncthreads();
    const float qs0 = fmaxf(__uint_as_float(s_qscale_bits[r0]), 1e-6f);
    const float qs1 = fmaxf(__uint_as_float(s_qscale_bits[r1]), 1e-6f);
    for (int i = tid; i < gqa * HEAD_DIM; i += 32) {
        int h = i / HEAD_DIM, d = i % HEAD_DIM;
        float qv = psp_to_float<scalar_t>(q[(int64_t)seq_idx * num_heads * HEAD_DIM
                                     + (int64_t)(head_base + h) * HEAD_DIM + d]);
        float qs = fmaxf(__uint_as_float(s_qscale_bits[h]), 1e-6f);
        s_q_fp8[h * HEAD_DIM + d] = (uint8_t)__nv_cvt_float_to_fp8(qv / qs, __NV_SATFINITE, __NV_E4M3);
    }
    for (int i = tid; i < (16 - gqa) * HEAD_DIM; i += 32) {
        int h = gqa + i / HEAD_DIM, d = i % HEAD_DIM;
        s_q_fp8[h * HEAD_DIM + d] = 0;
    }
    __syncthreads();

    float rmax0 = -1e30f, rmax1 = -1e30f, rsum0 = 0.0f, rsum1 = 0.0f;

    const int context_len = context_lens[seq_idx];
    const int num_blocks = (context_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int blocks_per_split = (num_blocks + num_splits - 1) / num_splits;
    const int split_start = split_idx * blocks_per_split;
    const int split_end = min(split_start + blocks_per_split, num_blocks);
    const int chunk_blocks = split_end - split_start;
    const int block_bytes_per_head = BLOCK_BYTES;

    for (int nb = 0; nb < chunk_blocks; nb++) {
        const int b = split_start + nb;
        const int start_token = b * BLOCK_SIZE;
        const int tokens_in_block = min(BLOCK_SIZE, context_len - start_token);
        const int physical_block = block_tables[seq_idx * max_blocks_per_seq + b];
        const uint8_t* k_base = k_cache + block_offsets[physical_block]
                              + (size_t)kv_head * block_bytes_per_head;
        const uint8_t* v_base = v_cache + block_offsets[num_total_blocks + physical_block]
                              + (size_t)kv_head * block_bytes_per_head;

        int cur = nb & 1;
        const float k_scale = scale_table[((int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];
        const float v_scale = scale_table[((int64_t)num_total_blocks * num_kv_heads
                                          + (int64_t)physical_block * num_kv_heads + kv_head) * psp_kv_num_groups(HEAD_DIM)];

        // K: fp8 direct uint4 copy. V: fp8 -> fp16 (exact vectorized cvt).
        constexpr int VEC = 16;
        for (int i = tid; i < BLOCK_SIZE * HEAD_DIM / VEC; i += 32) {
            *reinterpret_cast<uint4*>(sk_fp8[cur] + i * VEC) =
                *reinterpret_cast<const uint4*>(k_base + i * VEC);
        }
        for (int i = tid; i < BLOCK_SIZE * HEAD_DIM / 2; i += 32) {
            __nv_fp8x2_storage_t vb = *reinterpret_cast<const __nv_fp8x2_storage_t*>(v_base + i * 2);
            __half2 vh = __half2(__nv_cvt_fp8x2_to_halfraw2(vb, interp));
            sv[cur][i * 2 + 0] = vh.x;
            sv[cur][i * 2 + 1] = vh.y;
        }
        __syncthreads();

        // QK in fp8 (m16n8k32): scores [16, 16] = 2 n8 tiles x NK32 k32 chunks.
        const float qk_scale = scale * k_scale;
        for (int n8 = 0; n8 < 2; n8++) {
            float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
            #pragma unroll
            for (int kt = 0; kt < NK32; kt++) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(s_q_fp8 + r0 * HEAD_DIM + kt * 32 + t4 + 0);
                a[1] = *reinterpret_cast<const uint32_t*>(s_q_fp8 + r1 * HEAD_DIM + kt * 32 + t4 + 0);
                a[2] = *reinterpret_cast<const uint32_t*>(s_q_fp8 + r0 * HEAD_DIM + kt * 32 + t4 + 16);
                a[3] = *reinterpret_cast<const uint32_t*>(s_q_fp8 + r1 * HEAD_DIM + kt * 32 + t4 + 16);
                const int tok = n8 * 8 + n;
                uint32_t bv[2];
                bv[0] = *reinterpret_cast<const uint32_t*>(sk_fp8[cur] + tok * HEAD_DIM + kt * 32 + t4 + 0);
                bv[1] = *reinterpret_cast<const uint32_t*>(sk_fp8[cur] + tok * HEAD_DIM + kt * 32 + t4 + 16);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bv[0]), "r"(bv[1]));
            }
            c0 *= qs0 * qk_scale; c1 *= qs0 * qk_scale;
            c2 *= qs1 * qk_scale; c3 *= qs1 * qk_scale;
            const int col0 = tig * 2;
            s_score[r0 * 16 + n8 * 8 + col0] = c0;
            s_score[r0 * 16 + n8 * 8 + col0 + 1] = c1;
            s_score[r1 * 16 + n8 * 8 + col0] = c2;
            s_score[r1 * 16 + n8 * 8 + col0 + 1] = c3;
        }
        __syncthreads();

        // per-row online softmax (2 rows per thread), masked to valid tokens.
        for (int r = group; r < 16; r += 8) {
            // Padding rows (r >= gqa) hold zero Q and never reach the output;
            // their softmax is pure overhead.
            if (r >= gqa) continue;
            float mx = -1e30f;
            for (int cc = 0; cc < tokens_in_block; cc++) mx = fmaxf(mx, s_score[r * 16 + cc]);
            float& rmax = (r == group) ? rmax0 : rmax1;
            float& rsum = (r == group) ? rsum0 : rsum1;
            float m_new = fmaxf(rmax, mx);
            float rescale_old = exp2f((rmax - m_new) * log2e);
            float rescale_new = exp2f((mx - m_new) * log2e);
            rsum *= rescale_old;
            float tsum = 0.0f;
            for (int cc = 0; cc < 16; cc++) {
                float e = (cc < tokens_in_block)
                    ? exp2f((s_score[r * 16 + cc] - mx) * log2e) : 0.0f;
                s_prob[r * 16 + cc] = __float2half(e * rescale_new);
                tsum += e;
            }
            rsum += tsum * rescale_new;
            rmax = m_new;
            #pragma unroll
            for (int nt8 = 0; nt8 < NT8; nt8++) {
                if (r == group) {
                    acc[nt8].x[0] *= rescale_old; acc[nt8].x[1] *= rescale_old;
                    acc[nt8].x[4] *= rescale_old; acc[nt8].x[5] *= rescale_old;
                } else {
                    acc[nt8].x[2] *= rescale_old; acc[nt8].x[3] *= rescale_old;
                    acc[nt8].x[6] *= rescale_old; acc[nt8].x[7] *= rescale_old;
                }
            }
        }
        __syncthreads();

        // PV: acc += (prob @ V_tile) * v_scale (fp32 V scale after the mma).
        load_matrix_sync(pa, s_prob, 16);
        #pragma unroll
        for (int nt8 = 0; nt8 < NT8; nt8++) {
            fill_fragment(c, 0.0f);
            load_matrix_sync(vb, sv[cur] + nt8 * 16, HEAD_DIM);
            mma_sync(c, pa, vb, c);
            for (int i = 0; i < c.num_elements; i++) acc[nt8].x[i] += c.x[i] * v_scale;
        }
        __syncthreads();
    }

    const int64_t p_base =
        (((int64_t)kv_head * gridDim.y + seq_idx) * num_splits + split_idx) * gqa + group;
    #pragma unroll
    for (int nt8 = 0; nt8 < NT8; nt8++) {
        int c0 = nt8 * 16 + tig * 2, c1 = nt8 * 16 + 8 + tig * 2;
        if (group < gqa) {
            float* p = partials + p_base * (2 + HEAD_DIM);
            p[2 + c0]      = acc[nt8].x[0];
            p[2 + c0 + 1]  = acc[nt8].x[1];
            p[2 + c1]      = acc[nt8].x[4];
            p[2 + c1 + 1]  = acc[nt8].x[5];
        }
    }
    if (tig == 0 && group < gqa) {
        partials[p_base * (2 + HEAD_DIM) + 0] = rmax0;
        partials[p_base * (2 + HEAD_DIM) + 1] = rsum0;
    }
}

template <typename scalar_t>
void launch_paged_attention_enhanced_fp8q_tc(
    scalar_t* out,
    const scalar_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint32_t* block_offsets,
    const float* scale_table,
    float* partials,
    int max_blocks_per_seq,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int fp8_fmt,
    int num_total_blocks,
    cudaStream_t stream = 0)
{
    const int num_splits = TC_NUM_SPLITS;
    dim3 grid(num_kv_heads, num_seqs, num_splits);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        paged_attention_enhanced_fp8q_tc_kernel<HEAD_DIM, scalar_t><<<grid, TC_THREADS, 0, stream>>>(
            partials, q, k_cache, v_cache,
            block_tables, context_lens, block_offsets, scale_table,
            max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits, fp8_fmt,
            num_total_blocks);
        paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, scalar_t>
            <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
            out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
    });
}

template <typename scalar_t>
void launch_paged_attention_enhanced_tc(
    scalar_t* out,
    const scalar_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint32_t* block_offsets,
    float* partials,
    int max_blocks_per_seq,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int sliding_window,
    int num_splits,
    int num_total_blocks,
    cudaStream_t stream = 0)
{
    dim3 grid(num_kv_heads, num_seqs, num_splits);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        paged_attention_enhanced_tc_kernel<HEAD_DIM, scalar_t><<<grid, TC_THREADS, 0, stream>>>(
            partials, q, k_cache, v_cache,
            block_tables, context_lens, block_offsets,
            max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits, sliding_window,
            num_total_blocks);
        paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, scalar_t>
            <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
            out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
    });

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Enhanced TC paged attention launch failed: %s\n", cudaGetErrorString(err));
    }
}

void launch_paged_attention_enhanced_tf32_tc(
    float* out,
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint32_t* block_offsets,
    float* partials,
    int max_blocks_per_seq,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int sliding_window,
    int num_total_blocks,
    cudaStream_t stream = 0)
{
    const int num_splits = TC_NUM_SPLITS;
    dim3 grid(num_kv_heads, num_seqs, num_splits);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        if constexpr (HEAD_DIM <= 128) {
            paged_attention_enhanced_tf32_tc_kernel<HEAD_DIM><<<grid, TC_THREADS, 0, stream>>>(
                partials, q, k_cache, v_cache,
                block_tables, context_lens, block_offsets,
                max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits, sliding_window,
                num_total_blocks);
            paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, float>
                <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
                out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
        }
    });

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Enhanced tf32 TC paged attention launch failed: %s\n", cudaGetErrorString(err));
    }
}

template <typename scalar_t>
void launch_paged_attention_enhanced_fp8_tc(
    scalar_t* out,
    const scalar_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint32_t* block_offsets,
    const float* scale_table,
    float* partials,
    int max_blocks_per_seq,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int fp8_fmt,
    int num_total_blocks,
    int num_splits,
    cudaStream_t stream = 0)
{
    const bool use_4warp = (num_splits % 4 == 0);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        if constexpr (HEAD_DIM <= 128) {
            if (use_4warp) {
                dim3 grid(num_kv_heads, num_seqs, num_splits / 4);
                // Dynamic smem for the 4-warp kernel (matches the kernel's
                // extern __shared__ layout): TILE=16 with per-warp
                // double-buffered K/V, scores, probs, shared Q, and fp4_lut.
                constexpr int TILE = 16;
                constexpr int smem_bytes =
                    4 * 2 * TILE * HEAD_DIM * (int)sizeof(__half) +  // sk
                    4 * 2 * TILE * HEAD_DIM * (int)sizeof(__half) +  // sv
                    4 * 16 * TILE * (int)sizeof(float) +             // s_score
                    4 * 16 * TILE * (int)sizeof(__half) +            // s_prob
                    16 * HEAD_DIM * (int)sizeof(__half) +            // s_q
                    16 * (int)sizeof(__half);                        // fp4_lut
                static bool attr_set = false;
                if (!attr_set) {
                    int max_dyn_smem = 0;
                    cudaDeviceGetAttribute(&max_dyn_smem,
                                           cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
                    if (smem_bytes > max_dyn_smem) {
                        fprintf(stderr,
                                "4-warp fp8 TC smem %d exceeds device opt-in limit %d\n",
                                smem_bytes, max_dyn_smem);
                    }
                    cudaFuncSetAttribute(
                        paged_attention_enhanced_fp8_tc_4warp_kernel<HEAD_DIM, scalar_t>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
                    attr_set = true;
                }
                paged_attention_enhanced_fp8_tc_4warp_kernel<HEAD_DIM, scalar_t>
                    <<<grid, 128, smem_bytes, stream>>>(
                    partials, q, k_cache, v_cache,
                    block_tables, context_lens, block_offsets, scale_table,
                    max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits, fp8_fmt,
                    num_total_blocks);
                paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, scalar_t>
                    <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
                    out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
                return;
            }
        }
        dim3 grid(num_kv_heads, num_seqs, num_splits);
        paged_attention_enhanced_fp8_tc_kernel<HEAD_DIM, scalar_t><<<grid, TC_THREADS, 0, stream>>>(
            partials, q, k_cache, v_cache,
            block_tables, context_lens, block_offsets, scale_table,
            max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits, fp8_fmt,
            num_total_blocks);
        paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, scalar_t>
            <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
            out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
    });

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Enhanced fp8 TC paged attention launch failed: %s\n", cudaGetErrorString(err));
    }
}

template <typename scalar_t>
void launch_paged_attention_enhanced_int_tc(
    scalar_t* out,
    const scalar_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint32_t* block_offsets,
    const float* scale_table,
    float* partials,
    int max_blocks_per_seq,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int fmt,             // 4 = int8, 3 = int4 (both per-group scale)
    int num_total_blocks,
    int num_splits,
    cudaStream_t stream = 0)
{
    const bool use_4warp = (num_splits % 4 == 0);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        if constexpr (HEAD_DIM <= 128) {
            if (use_4warp) {
                auto launch_4warp = [&](auto fmt_c) {
                    constexpr int FMT = decltype(fmt_c)::value;
                    dim3 grid(num_kv_heads, num_seqs, num_splits / 4);
                    // Dynamic smem: per-warp int8 K/V double-buffer, scores,
                    // probs, shared int8 Q (int4 dequantizes in place, so the
                    // footprint is identical for FMT=3 and FMT=4).
                    constexpr int TILE = 16;
                    constexpr int SMEM_STRIDE = HEAD_DIM + 16;                  // padded int8 row stride
                    constexpr int smem_bytes =
                        4 * 2 * TILE * SMEM_STRIDE * (int)sizeof(signed char) +  // sk
                        4 * 2 * TILE * SMEM_STRIDE * (int)sizeof(signed char) +  // sv
                        4 * 16 * TILE * (int)sizeof(float) +                     // s_score
                        4 * 16 * TILE * (int)sizeof(signed char) +               // s_prob
                        16 * SMEM_STRIDE * (int)sizeof(signed char);             // s_q_int8
                    static bool attr_set = false;
                    if (!attr_set) {
                        int max_dyn_smem = 0;
                        cudaDeviceGetAttribute(&max_dyn_smem,
                                               cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
                        if (smem_bytes > max_dyn_smem) {
                            fprintf(stderr,
                                    "4-warp int TC smem %d exceeds device opt-in limit %d\n",
                                    smem_bytes, max_dyn_smem);
                        }
                        cudaFuncSetAttribute(
                            paged_attention_enhanced_int_tc_4warp_kernel<HEAD_DIM, scalar_t, FMT>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
                        attr_set = true;
                    }
                    paged_attention_enhanced_int_tc_4warp_kernel<HEAD_DIM, scalar_t, FMT>
                        <<<grid, 128, smem_bytes, stream>>>(
                        partials, q, k_cache, v_cache,
                        block_tables, context_lens, block_offsets, scale_table,
                        max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits,
                        num_total_blocks);
                    paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, scalar_t>
                        <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
                        out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
                };
                if (fmt == 3) launch_4warp(std::integral_constant<int, 3>{});
                else           launch_4warp(std::integral_constant<int, 4>{});
                return;
            }
        }
        // Single-warp fallback (int8 only; int4 always uses the 4-warp path).
        dim3 grid(num_kv_heads, num_seqs, num_splits);
        paged_attention_enhanced_int8_tc_kernel<HEAD_DIM, scalar_t><<<grid, TC_THREADS, 0, stream>>>(
            partials, q, k_cache, v_cache,
            block_tables, context_lens, block_offsets, scale_table,
            max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits,
            num_total_blocks);
        paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, scalar_t>
            <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
            out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
    });

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Enhanced int TC paged attention launch failed: %s\n", cudaGetErrorString(err));
    }
}

template <typename scalar_t>
void launch_paged_attention_enhanced_fp8pv_tc(
    scalar_t* out,
    const scalar_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint32_t* block_offsets,
    const float* scale_table,
    const uint8_t* precision_table,
    const uint8_t* k_fmt_table,
    const int32_t* k_row_offsets,
    float* partials,
    int max_blocks_per_seq,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int fp8_fmt,
    int k_fmt,
    int num_total_blocks,
    int num_splits,
    cudaStream_t stream = 0)
{
    dim3 grid(num_kv_heads, num_seqs, num_splits);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        paged_attention_enhanced_fp8pv_tc_kernel<HEAD_DIM, scalar_t>
            <<<grid, TC_THREADS, 0, stream>>>(
            out, partials, q, k_cache, v_cache,
            block_tables, context_lens, block_offsets, scale_table,
            precision_table, k_fmt_table, k_row_offsets,
            max_blocks_per_seq, num_heads, num_kv_heads, scale, num_splits,
            fp8_fmt, num_total_blocks);
        paged_attention_enhanced_tc_merge_kernel<HEAD_DIM, scalar_t>
            <<<dim3(num_kv_heads, num_seqs), 128, 0, stream>>>(
            out, partials, num_kv_heads, num_seqs, num_heads, num_splits);
    });

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Enhanced fp8+fp4 TC paged attention launch failed: %s\n", cudaGetErrorString(err));
    }
}

template <typename scalar_t>
void launch_paged_attention_enhanced_fp8pv_mt(
    scalar_t* out,
    const scalar_t* q,
    const scalar_t* key,
    const scalar_t* value,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const int* block_tables,
    const int* context_lens,
    const uint32_t* block_offsets,
    const float* scale_table,
    const uint8_t* precision_table,
    int max_blocks_per_seq,
    int num_tokens,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int fp8_fmt,
    int num_total_blocks,
    int num_query_tokens,
    cudaStream_t stream = 0)
{
    const int num_seqs = num_tokens / num_query_tokens;
    dim3 grid(num_kv_heads, num_seqs);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        paged_attention_enhanced_fp8pv_mt_kernel<HEAD_DIM, 8, scalar_t>
            <<<grid, TC_THREADS, 0, stream>>>(
            out, q, key, value, k_cache, v_cache,
            block_tables, context_lens, block_offsets, scale_table,
            precision_table,
            max_blocks_per_seq, num_heads, num_kv_heads, scale, fp8_fmt,
            num_total_blocks, num_query_tokens);
    });
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Enhanced fp8+fp4 MT paged attention launch failed: %s\n", cudaGetErrorString(err));
    }
}

template void launch_paged_attention_enhanced_fp8pv_mt<half>(
    half*, const half*, const half*, const half*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, const uint8_t*, int, int,
    int, int, int, float, int, int, int, cudaStream_t);
template void launch_paged_attention_enhanced_fp8pv_mt<__nv_bfloat16>(
    __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
    const uint8_t*, const uint8_t*, const int*, const int*, const uint32_t*, const float*,
    const uint8_t*, int, int, int, int, int, float, int, int, int, cudaStream_t);

template <typename scalar_t>
void launch_paged_attention_enhanced(
    scalar_t* out,
    const scalar_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    const int* block_tables,
    const int* context_lens,
    const uint8_t* precision_table,
    const uint8_t* k_fmt_table,
    const uint32_t* block_offsets,
    float* partials,
    int max_blocks_per_seq,
    int num_tokens,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    int sliding_window,
    int num_blocks,
    cudaStream_t stream = 0)
{
    dim3 grid(num_heads, num_seqs, NUM_SPLITS * NUM_SPLITS_H);
    psp_kv_dispatch_head_dim(head_dim, [&](auto hd) {
        constexpr int HEAD_DIM = decltype(hd)::value;
        paged_attention_enhanced_split_kernel<scalar_t, HEAD_DIM><<<grid, THREADS, 0, stream>>>(
            partials, q, k_cache, v_cache,
            k_scales, v_scales,
            block_tables, context_lens, precision_table, k_fmt_table, block_offsets,
            max_blocks_per_seq, num_heads, num_kv_heads, head_dim, scale, NUM_SPLITS,
            sliding_window, num_blocks);
        paged_attention_enhanced_merge_kernel<scalar_t, HEAD_DIM>
            <<<dim3(num_heads, num_seqs, NUM_SPLITS_H), THREADS, 0, stream>>>(
            out, partials, num_heads, num_seqs, NUM_SPLITS);
    });

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Enhanced paged attention kernel launch failed: %s\n", cudaGetErrorString(err));
    }
}

template void launch_paged_attention_enhanced<half>(
    half*, const half*, const uint8_t*, const uint8_t*,
    const float*, const float*, const int*, const int*, const uint8_t*, const uint8_t*,
    const uint32_t*, float*, int, int, int, int, int, int, float, int, int, cudaStream_t);
template void launch_paged_attention_enhanced<__nv_bfloat16>(
    __nv_bfloat16*, const __nv_bfloat16*, const uint8_t*, const uint8_t*,
    const float*, const float*, const int*, const int*, const uint8_t*, const uint8_t*,
    const uint32_t*, float*, int, int, int, int, int, int, float, int, int, cudaStream_t);
template void launch_paged_attention_enhanced<float>(
    float*, const float*, const uint8_t*, const uint8_t*,
    const float*, const float*, const int*, const int*, const uint8_t*, const uint8_t*,
    const uint32_t*, float*, int, int, int, int, int, int, float, int, int, cudaStream_t);
template void launch_paged_attention_enhanced<__nv_fp8_e4m3>(
    __nv_fp8_e4m3*, const __nv_fp8_e4m3*, const uint8_t*, const uint8_t*,
    const float*, const float*, const int*, const int*, const uint8_t*, const uint8_t*,
    const uint32_t*, float*, int, int, int, int, int, int, float, int, int, cudaStream_t);
template void launch_paged_attention_enhanced<__nv_fp8_e5m2>(
    __nv_fp8_e5m2*, const __nv_fp8_e5m2*, const uint8_t*, const uint8_t*,
    const float*, const float*, const int*, const int*, const uint8_t*, const uint8_t*,
    const uint32_t*, float*, int, int, int, int, int, int, float, int, int, cudaStream_t);

template void launch_paged_attention_enhanced_tc<half>(
    half*, const half*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, float*,
    int, int, int, int, int, float, int, int, int, cudaStream_t);
template void launch_paged_attention_enhanced_tc<__nv_bfloat16>(
    __nv_bfloat16*, const __nv_bfloat16*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, float*,
    int, int, int, int, int, float, int, int, int, cudaStream_t);

template void launch_paged_attention_enhanced_fp8_tc<half>(
    half*, const half*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, float*,
    int, int, int, int, int, float, int, int, int, cudaStream_t);
template void launch_paged_attention_enhanced_fp8_tc<__nv_bfloat16>(
    __nv_bfloat16*, const __nv_bfloat16*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, float*,
    int, int, int, int, int, float, int, int, int, cudaStream_t);

template void launch_paged_attention_enhanced_int_tc<half>(
    half*, const half*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, float*,
    int, int, int, int, int, float, int, int, int, cudaStream_t);
template void launch_paged_attention_enhanced_int_tc<__nv_bfloat16>(
    __nv_bfloat16*, const __nv_bfloat16*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, float*,
    int, int, int, int, int, float, int, int, int, cudaStream_t);

template void launch_paged_attention_enhanced_fp8q_tc<half>(
    half*, const half*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, float*,
    int, int, int, int, int, float, int, int, cudaStream_t);
template void launch_paged_attention_enhanced_fp8q_tc<__nv_bfloat16>(
    __nv_bfloat16*, const __nv_bfloat16*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, float*,
    int, int, int, int, int, float, int, int, cudaStream_t);

template void launch_paged_attention_enhanced_fp8pv_tc<half>(
    half*, const half*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, const uint8_t*,
    const uint8_t*, const int32_t*, float*,
    int, int, int, int, int, float, int, int, int, int, cudaStream_t);
template void launch_paged_attention_enhanced_fp8pv_tc<__nv_bfloat16>(
    __nv_bfloat16*, const __nv_bfloat16*, const uint8_t*, const uint8_t*,
    const int*, const int*, const uint32_t*, const float*, const uint8_t*,
    const uint8_t*, const int32_t*, float*,
    int, int, int, int, int, float, int, int, int, int, cudaStream_t);

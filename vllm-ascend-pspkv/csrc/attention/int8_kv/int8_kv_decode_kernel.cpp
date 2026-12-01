// Scaffold for a fused INT8-KV decode kernel.
//
// This file is intentionally not part of the default CMake build: it is the
// next step after the Python prototype in
// vllm_ascend/attention/attention_int8_kv.py.  It documents the exact
// interface and tile pipeline expected by the plugin, so the kernel can be
// implemented and benchmarked without changing the Python dispatch again.
//
// Build: add to csrc/attention/CMakeLists.txt only when the kernel body is
// implemented and validated on 910B3.

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t kHeadDim = 128;
constexpr int32_t kTileTokens = 128;
}  // namespace

// q:        [B, Hq, 1, 128] fp16
// k_cache:  paged int8 [num_blocks, block_size, Hkv, 128]
// v_cache:  paged int8 [num_blocks, block_size, Hkv, 128]
// k_scale/k_offset, v_scale/v_offset: [1, Hkv, 1, 128] fp16
// out:      [B, Hq, 1, 128] fp16
extern "C" __global__ __aicore__ void int8_kv_decode(
    GM_ADDR q, GM_ADDR k_cache, GM_ADDR v_cache,
    GM_ADDR k_scale, GM_ADDR k_offset,
    GM_ADDR v_scale, GM_ADDR v_offset,
    GM_ADDR block_table, GM_ADDR seq_lens, GM_ADDR out,
    int32_t batch, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t block_size, int32_t num_blocks, float scale)
{
    // TODO(ascend): one CTA per (batch, q_head_group):
    //   1. load q tile to UB;
    //   2. for each KV block in block_table:
    //        load int8 K tile -> dequantize to fp16 in UB
    //        QK^T -> online max/sum/acc
    //        load int8 V tile -> dequantize in UB
    //        PV accumulate;
    //   3. normalize acc by sum and store fp16 out.
    //
    // Keep K/V tiles in UB; never write dequantized K/V to GM.
}

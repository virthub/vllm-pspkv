// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Batch independent row operations across four complete pages. Prefix maxima
// and denominator updates retain the original page order, including the
// separate Mul/Add rounding steps. pstats[0] is the same supplied P maximum
// as Exp(page_max - prefix_max) in OnlineSoftmax's per-page caller.
__aicore__ inline void QuadSoftmaxBatch(LocalTensor<float> scores, LocalTensor<float> state,
    LocalTensor<float> work, LocalTensor<float> pstats_all, LocalTensor<float> stats,
    LocalTensor<float> alphas, LocalTensor<uint32_t> indices,
    uint32_t count, uint32_t group, float scale) {
  const uint32_t rows = count * group;
  Muls(scores, scores, scale, rows * MC_TILE);
  pipe_barrier(PIPE_V);
  Max(work, scores, scores[64], 64, rows, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceMax(stats, work, 64, rows, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
  pipe_barrier(PIPE_V);
  for (uint32_t p = 0; p < count; ++p)
    Gather(pstats_all[p * 256 + 64], stats, indices[p * 8], 0, group);
  pipe_barrier(PIPE_V);
  for (uint32_t p = 0; p < count; ++p) {
    auto before = p ? pstats_all[(p - 1) * 256 + 96] : state;
    Max(pstats_all[p * 256 + 96], before, pstats_all[p * 256 + 64], group);
    pipe_barrier(PIPE_V);
  }
  Gather(stats[32], pstats_all[96], indices[QUAD_PAGES * 8], 0, rows);
  // Clear unused lanes too: later bulk Exp must never consume stale values.
  Duplicate(alphas, 0.0f, QUAD_PAGES * 32);
  pipe_barrier(PIPE_V);
  for (uint32_t p = 0; p < count; ++p) {
    auto before = p ? pstats_all[(p - 1) * 256 + 96] : state;
    Sub(alphas[p * 32], before, pstats_all[p * 256 + 96], group);
  }
  Brcb(work, stats[32], (rows + 7) / 8, {1, 8});
  Sub(stats[64], stats, stats[32], rows);
  pipe_barrier(PIPE_V);
  for (uint32_t t = 0; t < MC_TILE; t += 64)
    Sub(scores[t], scores[t], work, 64, rows, {1, 1, 0, 16, 16, 1});
  Exp(alphas, alphas, QUAD_PAGES * 32);
  Exp(stats[64], stats[64], rows);
  pipe_barrier(PIPE_V);
  Exp(scores, scores, rows * MC_TILE);
  pipe_barrier(PIPE_V);
  Add(work, scores, scores[64], 64, rows, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceSum(stats, work, 64, rows, 1, 1, 16);
  pipe_barrier(PIPE_V);
  for (uint32_t p = 0; p < count; ++p) {
    Gather(pstats_all[p * 256], stats[64], indices[p * 8], 0, group);
    Gather(pstats_all[p * 256 + 160], stats, indices[p * 8], 0, group);
  }
  pipe_barrier(PIPE_V);
  for (uint32_t p = 0; p < count; ++p) {
    Mul(state[32], state[32], alphas[p * 32], group);
    pipe_barrier(PIPE_V);
    Add(state[32], state[32], pstats_all[p * 256 + 160], group);
    pipe_barrier(PIPE_V);
  }
  Adds(state, pstats_all[(count - 1) * 256 + 96], 0.0f, group);
  pipe_barrier(PIPE_ALL);
}

// One online transition for the complete four-page chunk. Each page retains
// its own P quantizer and V scale. The shared prefix removes three redundant
// denominator/accumulator rescalings; floating-point order differs from the
// ordered page implementation and is validated against FP32 attention.
__aicore__ inline void QuadSoftmaxChunk(LocalTensor<float> scores, LocalTensor<float> state,
    LocalTensor<float> work, LocalTensor<float> stats, LocalTensor<float> alphas,
    LocalTensor<uint32_t> head_indices, uint32_t group, float scale) {
  const uint32_t rows = QUAD_PAGES * group;
  Muls(scores, scores, scale, rows * MC_TILE);
  pipe_barrier(PIPE_V);
  Max(work, scores, scores[64], 64, rows, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceMax(stats, work, 64, rows, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
  pipe_barrier(PIPE_V);
  // Brcb gives each head an aligned eight-float lane. Raw stats[group]
  // is not a legal Vector operand when GQA is one or two.
  Brcb(work, stats, (rows + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  Max(state[64], work, work[group * 8], group * 8);
  Max(state[96], work[2 * group * 8], work[3 * group * 8], group * 8);
  pipe_barrier(PIPE_V);
  Max(state[64], state[64], state[96], group * 8);
  pipe_barrier(PIPE_V);
  WholeReduceMax(state[128], state[64], 8, group, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
  pipe_barrier(PIPE_V);
  Max(state[128], state[128], state, group);
  Duplicate(alphas, 1.0f, QUAD_PAGES * 32);
  pipe_barrier(PIPE_V);
  Sub(alphas, state, state[128], group);
  Gather(stats[32], state[128], head_indices, 0, rows);
  pipe_barrier(PIPE_V);
  Exp(alphas, alphas, group);
  Sub(stats[224], stats, stats[32], rows);
  Brcb(work, stats[32], (rows + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  Exp(stats[224], stats[224], rows);
  for (uint32_t t = 0; t < MC_TILE; t += 64)
    Sub(scores[t], scores[t], work, 64, rows, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  Exp(scores, scores, rows * MC_TILE);
  pipe_barrier(PIPE_V);
  Add(work, scores, scores[64], 64, rows, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceSum(stats, work, 64, rows, 1, 1, 16);
  pipe_barrier(PIPE_V);
  Brcb(work, stats, (rows + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  Add(state[64], work, work[group * 8], group * 8);
  Add(state[96], work[2 * group * 8], work[3 * group * 8], group * 8);
  pipe_barrier(PIPE_V);
  Add(state[64], state[64], state[96], group * 8);
  pipe_barrier(PIPE_V);
  WholeReduceMax(state[96], state[64], 8, group, 1, 1, 1, ReduceOrder::ORDER_ONLY_VALUE);
  pipe_barrier(PIPE_V);
  Mul(state[32], state[32], alphas, group);
  pipe_barrier(PIPE_V);
  Add(state[32], state[32], state[96], group);
  Adds(state, state[128], 0.0f, group);
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void QuadAccumulateChunk(LocalTensor<float> acc, LocalTensor<float> result,
    LocalTensor<float> value_scales, LocalTensor<float> work, LocalTensor<float> alphas, uint32_t group) {
  for (uint32_t h = 0; h < group; ++h)
    for (uint32_t d = 0; d < DIM; d += 64)
      Mul(result[h * DIM + d], result[h * DIM + d], value_scales[d],
          64, QUAD_PAGES, {1, 1, 1, uint8_t(group * 16), uint8_t(group * 16), 16});
  pipe_barrier(PIPE_V);
  Add(result, result, result[group * DIM], group * DIM);
  Add(result[2 * group * DIM], result[2 * group * DIM], result[3 * group * DIM], group * DIM);
  pipe_barrier(PIPE_V);
  Add(result, result, result[2 * group * DIM], group * DIM);
  Brcb(work, alphas, (group + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  for (uint32_t d = 0; d < DIM; d += 64)
    Mul(acc[d], acc[d], work, 64, group, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  Add(acc, acc, result, group * DIM);
  pipe_barrier(PIPE_ALL);
}

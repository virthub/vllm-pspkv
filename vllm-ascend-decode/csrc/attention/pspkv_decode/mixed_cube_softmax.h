// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

__aicore__ inline void OnlineSoftmax(LocalTensor<float> scores, LocalTensor<float> state,
    LocalTensor<float> work, LocalTensor<float> acc, LocalTensor<half> prob,
    uint32_t group, uint32_t valid, float scale, bool write_probability = true, bool update_acc = true) {
  Muls(scores, scores, scale, group * MC_TILE);
  pipe_barrier(PIPE_ALL);
  if (valid < MC_TILE) {
    const uint32_t aligned = (valid + 7) / 8 * 8;
    for (uint32_t h = 0; h < group; ++h) {
      for (uint32_t t = valid; t < aligned; ++t) scores.SetValue(h * MC_TILE + t, LOWEST);
      if (aligned < MC_TILE) Duplicate(scores[h * MC_TILE + aligned], LOWEST, MC_TILE - aligned);
    }
    pipe_barrier(PIPE_ALL);
  }
  Max(work, scores, scores[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceMax(state[64], work, 64, group, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
  pipe_barrier(PIPE_V);
  Max(state[128], state, state[64], group);
  pipe_barrier(PIPE_V);
  Sub(state[160], state, state[128], group);
  Brcb(work, state[128], (group + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  for (uint32_t t = 0; t < MC_TILE; t += 64)
    Sub(scores[t], scores[t], work, 64, group, {1, 1, 0, 16, 16, 1});
  Exp(state[160], state[160], group);
  pipe_barrier(PIPE_V);
  Exp(scores, scores, group * MC_TILE);
  Mul(state[32], state[32], state[160], group);
  Brcb(work, state[160], (group + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  if (update_acc) {
    for (uint32_t d = 0; d < DIM; d += 64)
      Mul(acc[d], acc[d], work, 64, group, {1, 1, 0, 16, 16, 1});
  }
  pipe_barrier(PIPE_V);
  Add(work, scores, scores[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceSum(state[96], work, 64, group, 1, 1, 16);
  pipe_barrier(PIPE_V);
  Add(state[32], state[32], state[96], group);
  Adds(state, state[128], 0.0f, group);
  pipe_barrier(PIPE_ALL);
  if (write_probability) Cast(prob, scores, RoundMode::CAST_NONE, group * MC_TILE);
  pipe_barrier(PIPE_ALL);
}

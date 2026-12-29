// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

struct QuadPendingPv {
  uint32_t count = 0;
  bool native[QUAD_PAGES] = {}, chunk = false, compact_scales = false;
};

// The trailing lanes in the fourth page's stats buffer are unused by
// QuantizePair. Store its full-group scales in PV's interleaved row order.
constexpr uint32_t QUAD_P_COMPACT_SCALES = QUAD_PAGES * 256 - ROWS;

template <uint64_t Optimizations>
__aicore__ inline void QuadConsumePv(QuadTrace<Optimizations>& trace,
    bool first_job, uint32_t index, uint32_t groups, uint32_t count,
    const bool* native_pv, bool chunk_softmax, bool compact_scales, uint32_t group,
    GlobalTensor<int32_t> go_i, GlobalTensor<float> go,
    LocalTensor<int32_t> qint, LocalTensor<float> tile_float,
    LocalTensor<float> qstats, LocalTensor<float> pstats_all,
    LocalTensor<float> work, LocalTensor<float> result,
    LocalTensor<float> acc, LocalTensor<float> value_scales,
    LocalTensor<float> alphas, LocalTensor<uint32_t> gather_indices) {
  const int64_t output_begin = trace.template Wait<3>(4);
  trace.Event(first_job, index, 3, output_begin);
  bool joined_pv = count >= 2 && !(Optimizations & OPT_GROUP_SERIAL);
  for (uint32_t p = 0; p < count; ++p) joined_pv &= native_pv[p];
  const bool batch_restore_pv = (Optimizations & OPT_QUAD_RESTORE) && joined_pv &&
                                (Optimizations & OPT_GROUP_COMPACT_PV);
  if (batch_restore_pv) {
    DataCopy(qint, go_i, count * 2 * group * DIM);
    pipe_barrier(PIPE_ALL);
    if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
      // All GM output is now in qint. Cube can overwrite the output bridge
      // while Vector restores and accumulates this group in its original order.
      if (index + 1 < groups) CrossCoreSetFlag<2, PIPE_MTE3>(8);
    }
    Cast(tile_float, qint, RoundMode::CAST_NONE, count * 2 * group * DIM);
    pipe_barrier(PIPE_ALL);
    auto scales = qstats;
    if ((Optimizations & OPT_QUAD_P_PUBLISH) && compact_scales) scales = pstats_all[QUAD_P_COMPACT_SCALES];
    else {
      Gather(qstats, pstats_all, gather_indices[QUAD_PAGES * 8 + 8 + ROWS], 0, count * 2 * group);
      pipe_barrier(PIPE_ALL);
    }
    QuadRestoreBatch(result, tile_float, scales, work, count, group);
  }
  if ((Optimizations & OPT_QUAD_CHUNK_ACC) && chunk_softmax && batch_restore_pv) {
    QuadAccumulateChunk(acc, result, value_scales, work, alphas, group);
  } else {
    const bool batch_value_scale = (Optimizations & OPT_QUAD_V_SCALE_BATCH) && batch_restore_pv;
    if (batch_value_scale) {
      // Identical per-element Mul; only independent pages are batched.
      // Alpha multiplication and Add retain the original page order.
      for (uint32_t h = 0; h < group; ++h)
        for (uint32_t d = 0; d < DIM; d += 64)
          Mul(result[h * DIM + d], result[h * DIM + d], value_scales[d],
              64, count, {1, 1, 1, uint8_t(group * 16), uint8_t(group * 16), 16});
      pipe_barrier(PIPE_ALL);
    }
    for (uint32_t p = 0; p < count; ++p) {
      auto pstats = pstats_all[p * 256];
      const uint32_t output_row = (Optimizations & OPT_GROUP_COMPACT_PV) && joined_pv
        ? p * group * (native_pv[p] ? 2 : 1) : p * ROWS;
      auto page_result = result[batch_restore_pv ? p * group * DIM : 0];
      if (native_pv[p]) {
        if (!batch_restore_pv) {
          DataCopy(qint, go_i[output_row * DIM], 2 * group * DIM);
          pipe_barrier(PIPE_ALL);
          Cast(tile_float, qint, RoundMode::CAST_NONE, 2 * group * DIM);
          pipe_barrier(PIPE_ALL);
          RestorePair(page_result, tile_float, pstats, work, group);
        }
        if (!batch_value_scale) for (uint32_t d = 0; d < DIM; d += 64)
          Mul(page_result[d], page_result[d], value_scales[p * DIM + d], 64, group, {1, 1, 1, 16, 16, 0});
      } else {
        DataCopy(page_result, go[output_row * DIM], group * DIM);
      }
      pipe_barrier(PIPE_ALL);
      bool unity_alpha = false;
      if constexpr (Optimizations & OPT_QUAD_UNITY_ACC) {
        // The preceding PIPE_ALL makes Scalar reads of Vector alphas safe.
        // Multiplication by an exactly-one alpha preserves every FP32 bit.
        unity_alpha = alphas.GetValue(p * 32) == 1.0f;
        for (uint32_t h = 1; h < group; ++h)
          unity_alpha &= alphas.GetValue(p * 32 + h) == 1.0f;
      }
      if (!unity_alpha) {
        Brcb(work, alphas[p * 32], (group + 7) / 8, {1, 8});
        pipe_barrier(PIPE_V);
        for (uint32_t d = 0; d < DIM; d += 64)
          Mul(acc[d], acc[d], work, 64, group, {1, 1, 0, 16, 16, 1});
        pipe_barrier(PIPE_V);
      }
      Add(acc, acc, page_result, group * DIM);
      pipe_barrier(PIPE_ALL);
    }
  }
  if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
    if (!batch_restore_pv && index + 1 < groups) CrossCoreSetFlag<2, PIPE_MTE3>(8);
  }
  trace.EndSample(first_job, index, 2, 9, output_begin);
}

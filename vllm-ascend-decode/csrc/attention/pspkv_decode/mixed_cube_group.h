// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "mixed_cube_group_worker.h"
#include "mixed_cube_group_query.h"

// This is complete paged attention, not the pre-encoded products probe.
// Both pages retain their own scales, guards and online-softmax transition.
template <uint32_t Optimizations>
__global__ __mix__(1, 2) void MixedGroupedCube(GM_ADDR query, GM_ADDR keys, GM_ADDR values,
    GM_ADDR formats, GM_ADDR offsets, GM_ADDR scales_k, GM_ADDR scales_v,
    GM_ADDR lengths, GM_ADDR tables, GM_ADDR partials, GM_ADDR diagnostics,
    GM_ADDR scratch, uint32_t batch, uint32_t heads, uint32_t kvheads,
    uint32_t blocks, uint32_t max_pages, uint32_t splits, float scale,
    uint64_t arena_bytes, bool int8_qk, float query_nmse, bool int8_pv,
    float probability_nmse, bool paired, GM_ADDR routes) {
  const bool inferred_pv = int8_pv && probability_nmse >= 1e-5f;
  if ASCEND_IS_AIC {
    GroupCubeWorker<Optimizations>(keys, values, lengths, scratch, batch, heads, kvheads,
      max_pages, splits, int8_pv, inferred_pv, routes, tables, formats, offsets, blocks, arena_bytes);
    return;
  }
  if (GetSubBlockIdx() == 1) {
    GroupQueryWorker<Optimizations>(query, keys, formats, offsets, scales_k, scales_v, lengths,
      tables, scratch, batch, heads, kvheads, blocks, max_pages, splits, arena_bytes,
      int8_qk, query_nmse, routes);
    return;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> rawb, hb, fb, qwb, qib, qhb, qbb, sb, pb, ob, ab;
  TBuf<TPosition::VECCALC> metab, stb, qsb, psb, wb, cb, headerb, db, matrixb, packedb, alphab, gatherb;
  pipe.InitBuffer(rawb, MC_TILE * DIM);
  pipe.InitBuffer(hb, MC_TILE * DIM * 2);
  pipe.InitBuffer(fb, MC_TILE * DIM * 4);
  pipe.InitBuffer(qwb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qib, ROWS * DIM * 4);
  pipe.InitBuffer(qhb, ROWS * DIM * 2);
  pipe.InitBuffer(qbb, ROWS * DIM);
  pipe.InitBuffer(sb, MAX_GROUP * MC_TILE * 4);
  pipe.InitBuffer(pb, ROWS * MC_TILE * 2);
  pipe.InitBuffer(ob, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(ab, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(metab, 2 * DIM * 4);
  pipe.InitBuffer(stb, 256 * 4);
  pipe.InitBuffer(qsb, 256 * 4);
  pipe.InitBuffer(psb, 2 * 256 * 4);
  pipe.InitBuffer(wb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(cb, 2 * QUERY_RELAY_HEADER);
  pipe.InitBuffer(headerb, HEADER * 4);
  pipe.InitBuffer(db, 16 * 4);
  pipe.InitBuffer(matrixb, 2 * ROWS * MC_TILE * 4);
  pipe.InitBuffer(packedb, ROWS * GROUP_TOKENS * 2);
  pipe.InitBuffer(alphab, 64 * 4);
  if constexpr (Optimizations & OPT_GROUP_BATCH) pipe.InitBuffer(gatherb, 24 * sizeof(uint32_t));
  auto raw = rawb.Get<int8_t>(), qbytes = qbb.Get<int8_t>();
  auto halfkv = hb.Get<half>(), qhalf = qhb.Get<half>(), prob = pb.Get<half>();
  auto tile_float = fb.Get<float>(), qwork = qwb.Get<float>();
  auto qint = qib.Get<int32_t>();
  auto scores = sb.Get<float>(), result = ob.Get<float>(), acc = ab.Get<float>();
  auto value_scales = metab.Get<float>(), state = stb.Get<float>(), qstats = qsb.Get<float>();
  auto pstats_all = psb.Get<float>(), work = wb.Get<float>(), alphas = alphab.Get<float>();
  auto relay_local = cb.Get<int64_t>();
  auto header = headerb.Get<float>(), counts = db.Get<float>();
  auto matrix = matrixb.Get<float>();
  auto packed_p = packedb.Get<int8_t>();
  GlobalTensor<half> vh, gvh;
  GlobalTensor<int8_t> vi, gpi;
  GlobalTensor<float> sv, pg, gs, go, dg, relay_float;
  GlobalTensor<int32_t> lg, control_i, budget_errors, go_i;
  GlobalTensor<int64_t> relay_header;
  vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values));
  vi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values));
  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  pg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partials));
  dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostics));
  budget_errors.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch + STICKY_OFF));
  const uint32_t core = GetBlockIdx() / GetTaskRation(), group = heads / kvheads;
  LocalTensor<uint32_t> gather_indices;
  if constexpr (Optimizations & OPT_GROUP_BATCH) {
    gather_indices = gatherb.Get<uint32_t>();
    for (uint32_t p = 0; p < 2; ++p)
      for (uint32_t h = 0; h < 8; ++h) gather_indices.SetValue(p * 8 + h, (p * group + h) * sizeof(float));
    for (uint32_t h = 0; h < 8; ++h)
      gather_indices.SetValue(16 + h, (h / group * 256 + h % group) * sizeof(float));
    pipe_barrier(PIPE_ALL);
  }
  auto bridge = scratch + GROUP_CORE_BASE + core * GROUP_CORE_BYTES;
  gpi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + GROUP_P));
  gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + GROUP_S));
  go.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + GROUP_O));
  go_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + GROUP_O));
  for (uint32_t job = core; job < batch * kvheads * splits; job += GetBlockNum()) {
    const auto r = GroupGeometry(job, lg.GetValue(job / (kvheads * splits)), heads, kvheads, splits, max_pages);
    uint32_t job_error = r.error, pv_tiles = 0, pv_rejected = 0;
    uint32_t probability_certificates = 0, probability_single_tiles = 0, probability_pair_tiles = 0;
    uint32_t packed_signature = ~uint32_t(0);
    float maximum_probability_error = 0, maximum_probability_bound = 0;
    Duplicate(acc, 0.0f, MAX_GROUP * DIM);
    Duplicate(state, LOWEST, 32);
    Duplicate(state[32], 0.0f, 32);
    Duplicate(counts, 0.0f, 16);
    pipe_barrier(PIPE_ALL);
    if (r.count) CrossCoreSetFlag<2, PIPE_MTE3>(0);
    for (uint32_t index = 0; index < r.count; ++index) {
      const uint32_t count = GroupPages(r, index);
      CrossCoreWaitFlag<2, PIPE_MTE2>(1);
      auto relay = scratch + QUERY_RELAY_OFF + (core * 2 + index % 2) * QUERY_RELAY_BYTES;
      relay_header.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(relay));
      relay_float.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(relay));
      DataCopy(relay_local, relay_header, 2 * QUERY_RELAY_HEADER / 8);
      if (index + 1 == r.count) DataCopy(counts, relay_float[GROUP_RELAY_DIAG / 4], 16);
      pipe_barrier(PIPE_ALL);
      PreparedMixedQuery prepared[2];
      bool joined_qk = false;
      if constexpr (Optimizations & OPT_GROUP_COMPACT_QK)
        joined_qk = count == 2 && !(Optimizations & OPT_GROUP_SERIAL) &&
          (relay_local.GetValue(1) == 1) == (relay_local[QUERY_RELAY_HEADER / 8].GetValue(1) == 1);
      for (uint32_t p = 0; p < count; ++p) {
        auto local = relay_local[p * QUERY_RELAY_HEADER / 8];
        prepared[p] = {uint64_t(local.GetValue(0)), uint32_t(local.GetValue(3)), uint32_t(local.GetValue(2)),
                       uint32_t(local.GetValue(1)), uint32_t(local.GetValue(4)), local.GetValue(5) != 0,
                       uint64_t(local.GetValue(6))};
        const uint32_t rows = group * (prepared[p].mode == 1 ? 2 : 1);
        // Copy both scores before allowing the next group to overwrite the
        // shared bridge. The AIV1 producer may then prepare Q_(group+1).
        if ((Optimizations & OPT_GROUP_COMPACT_QK) && joined_qk) {
          DataCopy(matrix[p * ROWS * MC_TILE], gs[p * rows * GROUP_TOKENS + p * MC_TILE],
            DataCopyParams(rows, MC_TILE * sizeof(float) / 32, (GROUP_TOKENS - MC_TILE) * sizeof(float) / 32, 0));
        } else {
          DataCopy(matrix[p * ROWS * MC_TILE], gs[p * ROWS * MC_TILE], rows * MC_TILE);
        }
        if (!prepared[p].error && prepared[p].format == 1)
          DataCopy(value_scales[p * DIM], sv[prepared[p].scale_index], DIM);
      }
      pipe_barrier(PIPE_ALL);
      if (index + 1 < r.count) CrossCoreSetFlag<2, PIPE_MTE3>(0);
      // Every active diagonal is overwritten. Off-diagonal zeros can survive
      // groups with the SAME count and element-width layout. Reset on every
      // transition, every job, and whenever strict P guards decide routing
      // dynamically. The complete packed buffer remains inside the kernel.
      bool clear_packed = true;
      if constexpr (Optimizations & OPT_GROUP_PACK) {
        uint32_t signature = count;
        for (uint32_t p = 0; p < count; ++p) {
          const bool integer = inferred_pv && !prepared[p].error && prepared[p].format == 1;
          signature |= uint32_t(integer) << (p + 2);
        }
        clear_packed = (int8_pv && !inferred_pv) || signature != packed_signature;
        packed_signature = signature;
      }
      if (clear_packed)
        Duplicate(packed_p.ReinterpretCast<uint16_t>(), uint16_t(0), ROWS * GROUP_TOKENS);
      bool native_pv[2] = {};
      bool batch_probability = false;
      if constexpr (Optimizations & OPT_GROUP_BATCH)
        batch_probability = inferred_pv && count == 2 && 2 * group <= MAX_GROUP &&
          !prepared[0].error && !prepared[1].error && prepared[0].format == 1 && prepared[1].format == 1;
      for (uint32_t p = 0; p < count; ++p) {
        const auto& page = prepared[p];
        uint32_t error = page.error;
        auto pstats = pstats_all[p * 256];
        auto page_scores = scores[batch_probability ? p * group * MC_TILE : 0];
        if (page.mode == 1) {
          auto local = relay_local[p * QUERY_RELAY_HEADER / 8].ReinterpretCast<float>();
          Adds(qstats[32], local[QUERY_RELAY_HIGH / 4], 0.0f, 8);
          Adds(qstats[160], local[QUERY_RELAY_LOW / 4], 0.0f, 8);
          pipe_barrier(PIPE_ALL);
          Cast(tile_float, matrix[p * ROWS * MC_TILE].ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, 2 * group * MC_TILE);
          pipe_barrier(PIPE_ALL);
          RestorePair(page_scores, tile_float, qstats, work, group);
        } else {
          Adds(page_scores, matrix[p * ROWS * MC_TILE], 0.0f, group * MC_TILE);
        }
        pipe_barrier(PIPE_ALL);
        // Update softmax statistics in original page order. PV is pending,
        // so save each rescale and apply it to acc in that same order later.
        OnlineSoftmax(page_scores, state, work, acc, prob, group, page.valid, scale, false, false);
        Adds(alphas[p * 32], state[160], 0.0f, group);
        pipe_barrier(PIPE_ALL);
        if (batch_probability) {
          Sub(pstats, state[64], state[128], group);
          pipe_barrier(PIPE_V);
          Exp(pstats, pstats, group);
          pipe_barrier(PIPE_V);
          continue;
        }
        if (int8_pv && !error && page.format == 1) {
          Sub(pstats, state[64], state[128], group);
          pipe_barrier(PIPE_V);
          Exp(pstats, pstats, group);
          pipe_barrier(PIPE_V);
          bool single = false;
          const float measured = QuantizePair(scores, tile_float, qwork, qint, qhalf, qbytes,
            pstats, work, group, probability_nmse, -1.0f, single, true);
          const float pe = measured < 0 ? -measured : measured;
          if (measured < 0) {
            ++probability_certificates;
            maximum_probability_bound = pe > maximum_probability_bound ? pe : maximum_probability_bound;
          } else {
            maximum_probability_error = pe > maximum_probability_error ? pe : maximum_probability_error;
          }
          native_pv[p] = pe <= probability_nmse;
          if (inferred_pv && !native_pv[p]) {
            error |= 16;
            native_pv[p] = true;
          }
          if (native_pv[p]) { ++pv_tiles; ++probability_pair_tiles; }
          else ++pv_rejected;
        }
        pipe_barrier(PIPE_ALL);
        if (native_pv[p]) {
          if constexpr (Optimizations & OPT_GROUP_PACK) {
            DataCopy(packed_p[p * 2 * group * GROUP_TOKENS + p * MC_TILE], qbytes,
              DataCopyParams(2 * group, MC_TILE / 32, 0, (GROUP_TOKENS - MC_TILE) / 32));
          } else {
            for (uint32_t row = 0; row < 2 * group; ++row)
              DataCopy(packed_p[p * 2 * group * GROUP_TOKENS + row * GROUP_TOKENS + p * MC_TILE],
                       qbytes[row * MC_TILE], MC_TILE);
          }
        } else {
          Cast(prob, scores, RoundMode::CAST_NONE, group * MC_TILE);
          pipe_barrier(PIPE_ALL);
          if constexpr (Optimizations & OPT_GROUP_PACK) {
            DataCopy(packed_p.ReinterpretCast<half>()[p * group * GROUP_TOKENS + p * MC_TILE], prob,
              DataCopyParams(group, MC_TILE * sizeof(half) / 32, 0,
                             (GROUP_TOKENS - MC_TILE) * sizeof(half) / 32));
          } else {
            for (uint32_t row = 0; row < group; ++row)
              DataCopy(packed_p.ReinterpretCast<half>()[p * group * GROUP_TOKENS + row * GROUP_TOKENS + p * MC_TILE],
                       prob[row * MC_TILE], MC_TILE);
          }
          if (page.mode != 0 || page.valid < MC_TILE) {
            gvh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + GROUP_VH + p * MC_TILE * DIM * 2));
            StageValue(vh, vi, gvh, page.offset, page.valid, page.format, raw, halfkv, tile_float,
                       value_scales[p * DIM], error != 0);
          }
        }
        if (int8_pv && !inferred_pv && !page.error && page.format == 1) {
          const uint32_t tile = r.begin + index * r.width + p;
          control_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(routes +
            ((uint64_t(r.seq) * kvheads + r.head) * max_pages + tile) * CONTROL_BYTES));
          // Use the dead qint workspace for this page's control update; the
          // two captured relay headers are still needed for page p+1.
          auto command = qint.ReinterpretCast<int64_t>();
          Duplicate(qint, int32_t(0), 16);
          pipe_barrier(PIPE_ALL);
          command.SetValue(0, int64_t(page.mode));
          command.SetValue(1, int64_t(page.offset));
          command.SetValue(2, int64_t(native_pv[p]));
          pipe_barrier(PIPE_ALL);
          DataCopy(control_i, qint, 16);
        }
        job_error |= error;
      }
      if (batch_probability) {
        pipe_barrier(PIPE_ALL);
        Gather(qstats, pstats_all, gather_indices[16], 0, 2 * group);
        pipe_barrier(PIPE_ALL);
        bool single = false;
        QuantizePair(scores, tile_float, qwork, qint, qhalf, qbytes, qstats, work, 2 * group,
                     probability_nmse, -1.0f, single, true);
        for (uint32_t p = 0; p < 2; ++p) {
          const float measured = GroupPairError(qstats[p * group], group, probability_nmse);
          const float pe = measured < 0 ? -measured : measured;
          if (measured < 0) {
            ++probability_certificates;
            maximum_probability_bound = pe > maximum_probability_bound ? pe : maximum_probability_bound;
          } else maximum_probability_error = pe > maximum_probability_error ? pe : maximum_probability_error;
          if (pe > probability_nmse) job_error |= 16;
          native_pv[p] = true;
          ++pv_tiles;
          ++probability_pair_tiles;
          auto pstats = pstats_all[p * 256];
          Gather(pstats[32], qstats[32], gather_indices[p * 8], 0, group);
          Gather(pstats[160], qstats[160], gather_indices[p * 8], 0, group);
          pipe_barrier(PIPE_ALL);
          for (uint32_t component = 0; component < 2; ++component)
            DataCopy(packed_p[(p * 2 * group + component * group) * GROUP_TOKENS + p * MC_TILE],
              qbytes[(component * 2 * group + p * group) * MC_TILE],
              DataCopyParams(group, MC_TILE / 32, 0, (GROUP_TOKENS - MC_TILE) / 32));
        }
      }
      pipe_barrier(PIPE_ALL);
      DataCopy(gpi, packed_p, count * 2 * group * GROUP_TOKENS);
      pipe_barrier(PIPE_ALL);
      CrossCoreSetFlag<2, PIPE_MTE3>(2);
      CrossCoreWaitFlag<2, PIPE_MTE2>(3);
      const bool joined_pv = count == 2 && native_pv[0] == native_pv[1] && !(Optimizations & OPT_GROUP_SERIAL);
      for (uint32_t p = 0; p < count; ++p) {
        const auto& page = prepared[p];
        auto pstats = pstats_all[p * 256];
        const uint32_t output_row = (Optimizations & OPT_GROUP_COMPACT_PV) && joined_pv
          ? p * group * (native_pv[p] ? 2 : 1) : p * ROWS;
        if (native_pv[p]) {
          DataCopy(qint, go_i[output_row * DIM], 2 * group * DIM);
          pipe_barrier(PIPE_ALL);
          Cast(tile_float, qint, RoundMode::CAST_NONE, 2 * group * DIM);
          pipe_barrier(PIPE_ALL);
          RestorePair(result, tile_float, pstats, work, group);
          for (uint32_t d = 0; d < DIM; d += 64)
            Mul(result[d], result[d], value_scales[p * DIM + d], 64, group, {1, 1, 1, 16, 16, 0});
        } else {
          DataCopy(result, go[output_row * DIM], group * DIM);
        }
        pipe_barrier(PIPE_ALL);
        Brcb(work, alphas[p * 32], (group + 7) / 8, {1, 8});
        pipe_barrier(PIPE_V);
        for (uint32_t d = 0; d < DIM; d += 64)
          Mul(acc[d], acc[d], work, 64, group, {1, 1, 0, 16, 16, 1});
        pipe_barrier(PIPE_V);
        Add(acc, acc, result, group * DIM);
        pipe_barrier(PIPE_ALL);
      }
    }
    const uint32_t error = job_error;
    counts.SetValue(4, float(static_cast<int32_t>(error)));
    counts.SetValue(5, float(int32_t(pv_tiles)));
    counts.SetValue(6, float(int32_t(pv_rejected)));
    counts.SetValue(7, maximum_probability_error);
    counts.SetValue(9, maximum_probability_bound);
    counts.SetValue(11, float(int32_t(probability_certificates)));
    counts.SetValue(13, float(int32_t(probability_single_tiles)));
    counts.SetValue(15, float(int32_t(probability_pair_tiles)));
    pipe_barrier(PIPE_ALL);
    DataCopy(dg[uint64_t(job) * 16], counts, 16);
    if (error & 16) {
      Duplicate(header.ReinterpretCast<int32_t>(), int32_t(16), 8);
      pipe_barrier(PIPE_ALL);
      DataCopy(budget_errors[core * 8], header.ReinterpretCast<int32_t>(), 8);
    }
    for (uint32_t h = 0; h < group; ++h) {
      Duplicate(header, 0.0f, HEADER);
      pipe_barrier(PIPE_ALL);
      header.SetValue(0, state.GetValue(h));
      header.SetValue(1, state.GetValue(32 + h));
      header.SetValue(2, float(static_cast<int32_t>(error)));
      pipe_barrier(PIPE_ALL);
      const uint64_t dst = ((uint64_t(r.seq) * heads + r.head * group + h) * splits + r.split) * PARTIAL;
      DataCopy(pg[dst], header, HEADER);
      DataCopy(pg[dst + HEADER], acc[h * DIM], DIM);
      pipe_barrier(PIPE_ALL);
    }
  }
}

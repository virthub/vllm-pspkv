// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "mixed_cube_quad_worker.h"
#include "mixed_cube_quad_query.h"
#include "mixed_cube_quad_softmax.h"


__aicore__ inline void QuadStageValue(GlobalTensor<half>& halfarena, GlobalTensor<int8_t>& bytearena,
    GlobalTensor<half>& destination, uint64_t offset, uint32_t valid, uint32_t format,
    LocalTensor<int8_t> raw, LocalTensor<half> halfkv, LocalTensor<float> f,
    LocalTensor<float> scale, bool zero) {
  if (zero) {
    Duplicate(halfkv.ReinterpretCast<uint16_t>(), uint16_t(0), MC_TILE * DIM);
    pipe_barrier(PIPE_ALL);
  } else {
    if (format == 1) {
      DataCopy(raw, bytearena[offset], valid * DIM);
      pipe_barrier(PIPE_ALL);
      Cast(halfkv, raw, RoundMode::CAST_NONE, valid * DIM);
      pipe_barrier(PIPE_V);
      for (uint32_t start = 0; start < valid; start += MC_TILE / 2) {
        const uint32_t count = valid - start < MC_TILE / 2 ? valid - start : MC_TILE / 2;
        Cast(f, halfkv[start * DIM], RoundMode::CAST_NONE, count * DIM);
        pipe_barrier(PIPE_V);
        for (uint32_t d = 0; d < DIM; d += 64)
          Mul(f[d], f[d], scale[d], 64, count, {1, 1, 1, 16, 16, 0});
        pipe_barrier(PIPE_V);
        Cast(halfkv[start * DIM], f, RoundMode::CAST_NONE, count * DIM);
        pipe_barrier(PIPE_V);
      }
    } else DataCopy(halfkv, halfarena[offset / 2], valid * DIM);
    pipe_barrier(PIPE_ALL);
    if (valid < MC_TILE) {
      Duplicate(halfkv[valid * DIM].ReinterpretCast<uint16_t>(), uint16_t(0), (MC_TILE - valid) * DIM);
      pipe_barrier(PIPE_ALL);
    }
  }
  DataCopy(destination, halfkv, MC_TILE * DIM);
  pipe_barrier(PIPE_ALL);
}

// Matrix rows are interleaved [page high rows, page low rows]. Restore
// every page in one Vector batch, preserving each page's original operands
// and the separate Mul/Mul/Add rounding sequence.
__aicore__ inline void QuadRestoreBatch(LocalTensor<float> output, LocalTensor<float> matrix,
    LocalTensor<float> row_scales, LocalTensor<float> work, uint32_t count, uint32_t group) {
  const uint32_t rows = 2 * count * group;
  Brcb(work, row_scales, (rows + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  for (uint32_t d = 0; d < DIM; d += 64)
    Mul(matrix[d], matrix[d], work, 64, rows, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  for (uint32_t p = 0; p < count; ++p)
    Add(output[p * group * DIM], matrix[p * 2 * group * DIM],
        matrix[(p * 2 * group + group) * DIM], group * DIM);
  pipe_barrier(PIPE_ALL);
}

// [page,row,token] -> [token/16,row,page,token%16]. Build byte
// offsets with integer operations; the final casts are exact below 8192.
__aicore__ inline void QuadExchangeIndices(LocalTensor<uint32_t> output,
    LocalTensor<uint16_t> scratch, LocalTensor<float> floats, uint32_t group) {
  const uint32_t rows = 2 * group, count = QUAD_PAGES * rows * MC_TILE;
  auto source = scratch, mask = scratch[count], temp = scratch[2 * count], result = scratch[3 * count];
  CreateVecIndex(source.ReinterpretCast<int16_t>(), int16_t(0), count);
  Duplicate(mask, uint16_t(15), count);
  pipe_barrier(PIPE_V);
  And(result, source, mask, count);
  pipe_barrier(PIPE_V);
  Duplicate(mask, uint16_t(112), count);
  pipe_barrier(PIPE_V);
  And(temp, source, mask, count);
  pipe_barrier(PIPE_V);
  ShiftLeft(temp, temp, uint16_t(group == 1 ? 3 : 4), count);
  pipe_barrier(PIPE_V);
  Or(result, result, temp, count);
  Duplicate(mask, uint16_t((rows - 1) * MC_TILE), count);
  pipe_barrier(PIPE_V);
  And(temp, source, mask, count);
  pipe_barrier(PIPE_V);
  ShiftRight(temp, temp, uint16_t(1), count);
  pipe_barrier(PIPE_V);
  Or(result, result, temp, count);
  Duplicate(mask, uint16_t(3 * rows * MC_TILE), count);
  pipe_barrier(PIPE_V);
  And(temp, source, mask, count);
  pipe_barrier(PIPE_V);
  ShiftRight(temp, temp, uint16_t(group == 1 ? 4 : 5), count);
  pipe_barrier(PIPE_V);
  Or(result, result, temp, count);
  pipe_barrier(PIPE_V);
  ShiftLeft(result, result, uint16_t(2), count);
  pipe_barrier(PIPE_V);
  Cast(floats, result.ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, count);
  pipe_barrier(PIPE_V);
  Cast(output.ReinterpretCast<int32_t>(), floats, RoundMode::CAST_RINT, count);
  pipe_barrier(PIPE_ALL);
}

#include "mixed_cube_quad_pv.h"

// This is complete paged attention, not the pre-encoded products probe.
// Every page retains its own scales, guards and online-softmax transition.
template <uint64_t Optimizations, uint32_t FixedGroup = 0>
__global__ __mix__(1, 2) void MixedQuadCube(GM_ADDR query, GM_ADDR keys, GM_ADDR values,
    GM_ADDR formats, GM_ADDR offsets, GM_ADDR scales_k, GM_ADDR scales_v,
    GM_ADDR lengths, GM_ADDR tables, GM_ADDR partials, GM_ADDR diagnostics,
    GM_ADDR scratch, uint32_t batch, uint32_t heads, uint32_t kvheads,
    uint32_t blocks, uint32_t max_pages, uint32_t splits, float scale,
    uint64_t arena_bytes, bool int8_qk, float query_nmse, bool int8_pv,
    float probability_nmse, bool paired, GM_ADDR routes) {
  // The host only enables packed V with this route. An accepted INT8 page
  // always uses integer PV, so FP16 staging reads only FP16 pages.
  const bool inferred_pv = int8_pv && probability_nmse >= QUAD_INFERRED_PV_MIN_NMSE;
  if ASCEND_IS_AIC {
    QuadCubeWorker<Optimizations, FixedGroup>(keys, values, lengths, scratch, batch, heads, kvheads,
      max_pages, splits, int8_pv, inferred_pv, routes, tables, formats, offsets, blocks, arena_bytes);
    return;
  }
  if (GetSubBlockIdx() == 1) {
    QuadQueryWorker<Optimizations, FixedGroup>(query, keys, formats, offsets, scales_k, scales_v, lengths,
      tables, scratch, batch, heads, kvheads, blocks, max_pages, splits, arena_bytes,
      int8_qk, query_nmse, routes);
    return;
  }
  TPipe pipe;
  constexpr uint64_t p_publish_required = OPT_GROUP_BATCH | OPT_QUAD_P_BRIDGE | OPT_QUAD_RESTORE | OPT_GROUP_COMPACT_PV;
  static_assert(!(Optimizations & OPT_QUAD_P_PUBLISH) ||
                ((Optimizations & p_publish_required) == p_publish_required && !(Optimizations & OPT_GROUP_SERIAL)),
                "Direct P publication requires batched encoding and compact joined PV");
  constexpr uint32_t pv_slots = (Optimizations & OPT_QUAD_P_PIPE) ? 2 : 1;
  constexpr uint32_t p_publish_indices = QUAD_PAGES * 8 + 8 + 2 * ROWS + MAX_GROUP;
  TBuf<TPosition::VECCALC> rawb, hb, fb, qwb, qib, qhb, qbb, sb, pb, ob, ab;
  TBuf<TPosition::VECCALC> metab, stb, qsb, psb, wb, cb, headerb, db, matrixb, packedb, alphab, gatherb, exchangeb;
  pipe.InitBuffer(rawb, MC_TILE * DIM);
  pipe.InitBuffer(hb, MC_TILE * DIM * 2);
  pipe.InitBuffer(fb, (MC_TILE / 2) * DIM * 4);
  pipe.InitBuffer(qwb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qib, ROWS * DIM * 4);
  pipe.InitBuffer(qhb, ROWS * DIM * 2);
  pipe.InitBuffer(qbb, ROWS * DIM);
  pipe.InitBuffer(sb, MAX_GROUP * MC_TILE * 4);
  pipe.InitBuffer(pb, ROWS * MC_TILE * 2);
  pipe.InitBuffer(ob, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(ab, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(metab, pv_slots * QUAD_PAGES * DIM * 4);
  pipe.InitBuffer(stb, 256 * 4);
  pipe.InitBuffer(qsb, 256 * 4);
  pipe.InitBuffer(psb, pv_slots * QUAD_PAGES * 256 * 4);
  pipe.InitBuffer(wb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(cb, QUAD_PAGES * QUERY_RELAY_HEADER);
  pipe.InitBuffer(headerb, HEADER * 4);
  pipe.InitBuffer(db, 16 * 4);
  pipe.InitBuffer(matrixb, QUAD_PAGES * ROWS * MC_TILE * 4);
  pipe.InitBuffer(packedb, ROWS * ((Optimizations & OPT_QUAD_P_BRIDGE) ? MC_TILE : QUAD_TOKENS));
  pipe.InitBuffer(alphab, pv_slots * QUAD_PAGES * 32 * 4);
  if constexpr (Optimizations & OPT_QUAD_EXCHANGE) pipe.InitBuffer(exchangeb, ROWS * MC_TILE * sizeof(uint32_t));
  if constexpr (Optimizations & OPT_GROUP_BATCH) {
    constexpr uint32_t indices = (Optimizations & OPT_QUAD_P_PUBLISH) ? p_publish_indices + ROWS
      : QUAD_PAGES * 8 + 8 + ((Optimizations & OPT_QUAD_RESTORE) ? 2 * ROWS : 0)
        + ((Optimizations & OPT_QUAD_CHUNK_SM) ? MAX_GROUP : 0);
    pipe.InitBuffer(gatherb, indices * sizeof(uint32_t));
  }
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
  GlobalTensor<int32_t> lg, control_i, budget_errors, go_i, gs_i;
  GlobalTensor<int64_t> relay_header;
  vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values));
  vi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values));
  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  pg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partials));
  dg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diagnostics));
  budget_errors.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch + STICKY_OFF));
  const uint32_t core = GetBlockIdx() / GetTaskRation(), group = FixedGroup ? FixedGroup : heads / kvheads;
  const uint32_t score_page_rows = (Optimizations & OPT_QUAD_SCORE2) ? 2 * group : ROWS;
  QuadTrace<Optimizations> trace;
  trace.Init(scratch, core, 0);
  LocalTensor<uint32_t> gather_indices;
  if constexpr (Optimizations & OPT_GROUP_BATCH) {
    gather_indices = gatherb.Get<uint32_t>();
    for (uint32_t p = 0; p < QUAD_PAGES; ++p)
      for (uint32_t h = 0; h < 8; ++h) gather_indices.SetValue(p * 8 + h, (p * group + h) * sizeof(float));
    for (uint32_t h = 0; h < 8; ++h)
      gather_indices.SetValue(QUAD_PAGES * 8 + h, (h / group * 256 + h % group) * sizeof(float));
    if constexpr (Optimizations & OPT_QUAD_RESTORE) {
      for (uint32_t p = 0; p < QUAD_PAGES; ++p)
        for (uint32_t component = 0; component < 2; ++component)
          for (uint32_t h = 0; h < group; ++h) {
            const uint32_t row = (p * 2 + component) * group + h;
            gather_indices.SetValue(QUAD_PAGES * 8 + 8 + row,
              p * QUERY_RELAY_HEADER + (component ? QUERY_RELAY_LOW : QUERY_RELAY_HIGH) + h * sizeof(float));
            gather_indices.SetValue(QUAD_PAGES * 8 + 8 + ROWS + row,
              (p * 256 + (component ? 160 : 32) + h) * sizeof(float));
            if constexpr (Optimizations & OPT_QUAD_P_PUBLISH)
              gather_indices.SetValue(p_publish_indices + row,
                ((component ? 160 : 32) + p * group + h) * sizeof(float));
          }
    }
    pipe_barrier(PIPE_ALL);
  }
  if constexpr (Optimizations & OPT_QUAD_CHUNK_SM) {
    for (uint32_t h = 0; h < MAX_GROUP; ++h)
      gather_indices.SetValue(QUAD_PAGES * 8 + 8 + 2 * ROWS + h, (h % group) * sizeof(float));
    pipe_barrier(PIPE_ALL);
  }
  LocalTensor<uint32_t> exchange_indices;
  if constexpr (Optimizations & OPT_QUAD_EXCHANGE) {
    if (group == 2) {
      exchange_indices = exchangeb.Get<uint32_t>();
      QuadExchangeIndices(exchange_indices, matrix.ReinterpretCast<uint16_t>(), tile_float, group);
    }
  }
  auto bridge = scratch + QUAD_CORE_BASE + core * QUAD_CORE_BYTES;
  gpi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + QUAD_P));
  gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + QUAD_S));
  gs_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + QUAD_S));
  go.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + QUAD_O));
  go_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + QUAD_O));
  for (uint32_t job = core; job < batch * kvheads * splits; job += GetBlockNum()) {
    const int64_t init_begin = QuadClock<Optimizations>();
    const auto r = QuadGeometry(job, lg.GetValue(job / (kvheads * splits)), heads, kvheads, splits, max_pages);
    uint32_t job_error = r.error, pv_tiles = 0, pv_rejected = 0;
    uint32_t probability_certificates = 0, probability_single_tiles = 0, probability_pair_tiles = 0;
    uint32_t packed_signature = ~uint32_t(0);
    float maximum_probability_error = 0, maximum_probability_bound = 0;
    // Once any previous group lacks a finite integer-score proof, retain
    // the original measured P guard for the rest of this job.
    bool finite_prefix = scale >= 0.0f && scale <= 1.0f;
    QuadPendingPv pending_pv[2];
    int32_t pending_pv_index = -1;
    Duplicate(acc, 0.0f, MAX_GROUP * DIM);
    Duplicate(state, LOWEST, 32);
    Duplicate(state[32], 0.0f, 32);
    Duplicate(counts, 0.0f, 16);
    pipe_barrier(PIPE_ALL);
    if (r.count) {
      if constexpr (Optimizations & OPT_QUAD_P_PIPE) CrossCoreSetFlag<2, PIPE_MTE3>(8);
      QuadPublishQuery<Optimizations>(0, false);
      trace.Event(job == core, 0, 0, QuadClock<Optimizations>());
      if constexpr (Optimizations & OPT_QUAD_SCORE2) {
        if (r.count > 1) {
          QuadPublishQuery<Optimizations>(1, false);
          trace.Event(job == core, 1, 0, QuadClock<Optimizations>());
        }
      }
    }
    trace.End(12, init_begin);
    for (uint32_t index = 0; index < r.count; ++index) {
      const uint32_t count = QuadPages(r, index);
      if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
        value_scales = metab.Get<float>()[(index & 1) * QUAD_PAGES * DIM];
        pstats_all = psb.Get<float>()[(index & 1) * QUAD_PAGES * 256];
        alphas = alphab.Get<float>()[(index & 1) * QUAD_PAGES * 32];
        auto bank = (index & 1) ? scratch + QUAD_P_AUX_OFF + core * QUAD_P_BANK_BYTES : bridge + QUAD_P;
        gpi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bank));
      }
      const int64_t score_begin = QuadWaitQuery<Optimizations>(trace, index, true, 3);
      trace.Event(job == core, index, 2, score_begin);
      auto relay = QuadRelay<Optimizations>(scratch, core, index);
      if constexpr (Optimizations & OPT_QUAD_SCORE2) {
        auto bank = bridge + QUAD_S + (index & 1) * QUAD_SCORE_BANK_BYTES;
        gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bank));
        gs_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bank));
      }
      relay_header.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(relay));
      relay_float.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(relay));
      DataCopy(relay_local, relay_header, QUAD_PAGES * QUERY_RELAY_HEADER / 8);
      if (index + 1 == r.count) DataCopy(counts, relay_float[QUAD_RELAY_DIAG / 4], 16);
      pipe_barrier(PIPE_ALL);
      PreparedMixedQuery prepared[QUAD_PAGES];
      bool joined_qk = false;
      if constexpr (Optimizations & OPT_GROUP_COMPACT_QK) {
        joined_qk = count >= 2 && !(Optimizations & OPT_GROUP_SERIAL);
        for (uint32_t p = 0; p < count; ++p)
          joined_qk &= relay_local[p * QUERY_RELAY_HEADER / 8].GetValue(1) == 1;
      }
      bool batch_restore_qk = false;
      if constexpr (Optimizations & OPT_QUAD_RESTORE) {
        batch_restore_qk = count >= 2 && !(Optimizations & OPT_GROUP_SERIAL);
        for (uint32_t p = 0; p < count; ++p)
          batch_restore_qk &= relay_local[p * QUERY_RELAY_HEADER / 8].GetValue(1) == 1;
      }
      for (uint32_t p = 0; p < count; ++p) {
        auto local = relay_local[p * QUERY_RELAY_HEADER / 8];
        prepared[p] = {uint64_t(local.GetValue(0)), uint32_t(local.GetValue(3)), uint32_t(local.GetValue(2)),
                       uint32_t(local.GetValue(1)), uint32_t(local.GetValue(4)), local.GetValue(5) != 0,
                       uint64_t(local.GetValue(6))};
        if constexpr (Optimizations & OPT_QUAD_P_PROVEN) {
          // Accepted Q certificates bound both scales below 2^54. A
          // DIM=128 INT8 dot fits INT32 and reconstructed scores are then
          // below 2^80, including both components and the attention scale.
          finite_prefix &= prepared[p].mode == 1 && local.GetValue(7) == 1;
        }
        const uint32_t rows = group * (prepared[p].mode == 1 ? 2 : 1);
        // Copy both scores before allowing the next group to overwrite the
        // shared bridge. The AIV1 producer may then prepare Q_(group+1).
        if (batch_restore_qk) {
          // All active score rows are fetched together below.
        } else if ((Optimizations & OPT_GROUP_COMPACT_QK) && joined_qk) {
          DataCopy(matrix[p * ROWS * MC_TILE], gs[p * rows * count * MC_TILE + p * MC_TILE],
            DataCopyParams(rows, MC_TILE * sizeof(float) / 32, (count * MC_TILE - MC_TILE) * sizeof(float) / 32, 0));
        } else {
          DataCopy(matrix[p * ROWS * MC_TILE], gs[p * score_page_rows * MC_TILE], rows * MC_TILE);
        }
        if (!prepared[p].error && prepared[p].format == 1)
          DataCopy(value_scales[p * DIM], sv[prepared[p].scale_index], DIM);
      }
      pipe_barrier(PIPE_ALL);
      if (batch_restore_qk) {
        DataCopy(qint, gs_i, count * 2 * group * MC_TILE);
        pipe_barrier(PIPE_ALL);
      }
      constexpr uint32_t score_slots = (Optimizations & OPT_QUAD_SCORE2) ? 2 : 1;
      if (index + score_slots < r.count) {
        QuadPublishQuery<Optimizations>(index + score_slots, false);
        trace.Event(job == core, index + score_slots, 0, QuadClock<Optimizations>());
      }
      if (batch_restore_qk) {
        Cast(tile_float, qint, RoundMode::CAST_NONE, count * 2 * group * MC_TILE);
        pipe_barrier(PIPE_ALL);
        Gather(qstats, relay_local.ReinterpretCast<float>(), gather_indices[QUAD_PAGES * 8 + 8],
               0, count * 2 * group);
        pipe_barrier(PIPE_ALL);
        if ((Optimizations & OPT_QUAD_EXCHANGE) && group == 2 && count == QUAD_PAGES) {
          Gather(matrix, tile_float, exchange_indices, 0, count * 2 * group * MC_TILE);
          pipe_barrier(PIPE_V);
          QuadRestoreBatch(scores, matrix, qstats, work, count, group);
        } else QuadRestoreBatch(scores, tile_float, qstats, work, count, group);
      }
      if constexpr (Optimizations & OPT_QUAD_P_PROVEN) finite_prefix &= batch_restore_qk;
      trace.EndSample(job == core, index, 0, 7, score_begin);
      bool defer_pv = false;
      if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
        // FP16/staged V still uses its original shared bridge. Drain a
        // pending INT8 group before any such overwrite, then run this group
        // synchronously. Only complete INT8 groups cross iteration boundaries.
        defer_pv = inferred_pv && count == QUAD_PAGES;
        for (uint32_t p = 0; p < count; ++p)
          defer_pv &= prepared[p].format == 1 && prepared[p].valid == MC_TILE && !prepared[p].error;
        if (!defer_pv && pending_pv_index >= 0) {
          QuadConsumePv<Optimizations>(trace, job == core, uint32_t(pending_pv_index), r.count,
          pending_pv[uint32_t(pending_pv_index) & 1].count,
          pending_pv[uint32_t(pending_pv_index) & 1].native,
          pending_pv[uint32_t(pending_pv_index) & 1].chunk,
          pending_pv[uint32_t(pending_pv_index) & 1].compact_scales, group, go_i, go, qint, tile_float,
          qstats, psb.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * 256],
          work, result, acc, metab.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * DIM],
          alphab.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * 32], gather_indices);
          pending_pv_index = -1;
        }
      }
      const int64_t probability_begin = QuadClock<Optimizations>();
      trace.Detail(job == core, index, 1, probability_begin);
      // Every active diagonal is overwritten. Off-diagonal zeros can survive
      // groups with the SAME count and element-width layout. Reset on every
      // transition, every job, and whenever strict P guards decide routing
      // dynamically. The complete packed buffer remains inside the kernel.
      bool clear_packed = true;
      if constexpr (Optimizations & OPT_GROUP_PACK) {
        uint32_t signature = count;
        for (uint32_t p = 0; p < count; ++p) {
          const bool integer = inferred_pv && !prepared[p].error && prepared[p].format == 1;
          signature |= uint32_t(integer) << (p + 3);
        }
        clear_packed = (int8_pv && !inferred_pv) || signature != packed_signature;
        packed_signature = signature;
      }
      if (clear_packed && !(Optimizations & OPT_QUAD_P_BRIDGE))
        Duplicate(packed_p.ReinterpretCast<uint16_t>(), uint16_t(0), ROWS * QUAD_TOKENS / 2);
      bool native_pv[QUAD_PAGES] = {};
      bool batch_probability = false;
      if constexpr (Optimizations & OPT_GROUP_BATCH) {
        batch_probability = inferred_pv && count == QUAD_PAGES && QUAD_PAGES * group <= MAX_GROUP;
        for (uint32_t p = 0; p < count; ++p)
          batch_probability &= !prepared[p].error && prepared[p].format == 1;
      }
      const bool direct_probability = (Optimizations & OPT_QUAD_P_PUBLISH) && batch_probability;
      bool batch_softmax = false;
      if constexpr (Optimizations & OPT_QUAD_SOFTMAX) {
        batch_softmax = batch_restore_qk && batch_probability;
        for (uint32_t p = 0; p < count; ++p) batch_softmax &= prepared[p].valid == MC_TILE;
      }
      const bool chunk_softmax = (Optimizations & OPT_QUAD_CHUNK_SM) && batch_softmax;
      if (chunk_softmax)
        QuadSoftmaxChunk(scores, state, work, qstats, alphas,
          gather_indices[QUAD_PAGES * 8 + 8 + 2 * ROWS], group, scale);
      else if (batch_softmax)
        QuadSoftmaxBatch(scores, state, work, pstats_all, qstats, alphas, gather_indices, count, group, scale);
      for (uint32_t p = 0; p < count; ++p) {
        if (batch_softmax) continue;  // P encoding below consumes the whole group.
        const auto& page = prepared[p];
        uint32_t error = page.error;
        auto pstats = pstats_all[p * 256];
        auto page_scores = scores[(batch_probability || batch_restore_qk) ? p * group * MC_TILE : 0];
        if (!batch_restore_qk) {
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
        }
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
          const float measured = QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0,
            (Optimizations & (OPT_PAIR_CERT_P | OPT_PAIR_BINARY_P)) != 0,
            (Optimizations & OPT_PAIR_BINARY_P) != 0>(page_scores, tile_float, qwork, qint, qhalf, qbytes,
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
          if constexpr (Optimizations & OPT_QUAD_P_BRIDGE) {
            DataCopy(packed_p[p * 2 * group * MC_TILE], qbytes, 2 * group * MC_TILE);
          } else if constexpr (Optimizations & OPT_GROUP_PACK) {
            DataCopy(packed_p[p * 2 * group * QUAD_TOKENS + p * MC_TILE], qbytes,
              DataCopyParams(2 * group, MC_TILE / 32, 0, (QUAD_TOKENS - MC_TILE) / 32));
          } else {
            for (uint32_t row = 0; row < 2 * group; ++row)
              DataCopy(packed_p[p * 2 * group * QUAD_TOKENS + row * QUAD_TOKENS + p * MC_TILE],
                       qbytes[row * MC_TILE], MC_TILE);
          }
        } else {
          Cast(prob, page_scores, RoundMode::CAST_NONE, group * MC_TILE);
          pipe_barrier(PIPE_ALL);
          if constexpr (Optimizations & OPT_QUAD_P_BRIDGE) {
            DataCopy(packed_p.ReinterpretCast<half>()[p * group * MC_TILE], prob, group * MC_TILE);
          } else if constexpr (Optimizations & OPT_GROUP_PACK) {
            DataCopy(packed_p.ReinterpretCast<half>()[p * group * QUAD_TOKENS + p * MC_TILE], prob,
              DataCopyParams(group, MC_TILE * sizeof(half) / 32, 0,
                             (QUAD_TOKENS - MC_TILE) * sizeof(half) / 32));
          } else {
            for (uint32_t row = 0; row < group; ++row)
              DataCopy(packed_p.ReinterpretCast<half>()[p * group * QUAD_TOKENS + row * QUAD_TOKENS + p * MC_TILE],
                       prob[row * MC_TILE], MC_TILE);
          }
          if (page.mode != 0 || page.valid < MC_TILE) {
            gvh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QUAD_VH + p * MC_TILE * DIM * 2));
            QuadStageValue(vh, vi, gvh, page.offset, page.valid, page.format, raw, halfkv, tile_float,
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
        if (chunk_softmax) Adds(qstats, qstats[224], 0.0f, QUAD_PAGES * group);
        else Gather(qstats, pstats_all, gather_indices[QUAD_PAGES * 8], 0, QUAD_PAGES * group);
        pipe_barrier(PIPE_ALL);
        bool single = false;
        QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0,
          (Optimizations & (OPT_PAIR_CERT_P | OPT_PAIR_BINARY_P)) != 0,
          (Optimizations & OPT_PAIR_BINARY_P) != 0,
          (Optimizations & OPT_QUAD_P_PROVEN) != 0>(scores, tile_float, qwork, qint, qhalf, qbytes, qstats, work, QUAD_PAGES * group,
                     probability_nmse, -1.0f, single, true, finite_prefix && batch_softmax);
        if (direct_probability) {
          // Publish both components directly from the batched encoder.
          // Stride across pages to preserve Cube's page/component layout.
          const uint16_t component_blocks = group * MC_TILE / 32;
          const DataCopyParams publish(QUAD_PAGES, component_blocks, 0, component_blocks);
          DataCopy(gpi, qbytes, publish);
          DataCopy(gpi[group * MC_TILE], qbytes[QUAD_PAGES * group * MC_TILE], publish);
          Gather(pstats_all[QUAD_P_COMPACT_SCALES], qstats, gather_indices[p_publish_indices],
                 0, 2 * QUAD_PAGES * group);
        }
        for (uint32_t p = 0; p < QUAD_PAGES; ++p) {
          const float measured = GroupPairError(qstats[p * group], group, probability_nmse,
            (Optimizations & (OPT_QUAD_VECTOR_GUARD | OPT_PAIR_CERT_P | OPT_PAIR_BINARY_P | OPT_QUAD_P_PROVEN)) != 0);
          const float pe = measured < 0 ? -measured : measured;
          if (measured < 0) {
            ++probability_certificates;
            maximum_probability_bound = pe > maximum_probability_bound ? pe : maximum_probability_bound;
          } else maximum_probability_error = pe > maximum_probability_error ? pe : maximum_probability_error;
          if (pe > probability_nmse) job_error |= 16;
          native_pv[p] = true;
          ++pv_tiles;
          ++probability_pair_tiles;
          if (direct_probability) continue;
          auto pstats = pstats_all[p * 256];
          Gather(pstats[32], qstats[32], gather_indices[p * 8], 0, group);
          Gather(pstats[160], qstats[160], gather_indices[p * 8], 0, group);
          pipe_barrier(PIPE_ALL);
          for (uint32_t component = 0; component < 2; ++component) {
            if constexpr (Optimizations & OPT_QUAD_P_BRIDGE) {
              DataCopy(packed_p[(p * 2 * group + component * group) * MC_TILE],
                qbytes[(component * QUAD_PAGES * group + p * group) * MC_TILE], group * MC_TILE);
            } else {
              DataCopy(packed_p[(p * 2 * group + component * group) * QUAD_TOKENS + p * MC_TILE],
                qbytes[(component * QUAD_PAGES * group + p * group) * MC_TILE],
                DataCopyParams(group, MC_TILE / 32, 0, (QUAD_TOKENS - MC_TILE) / 32));
            }
          }
        }
      }
      if (!direct_probability) {
        pipe_barrier(PIPE_ALL);
        DataCopy(gpi, packed_p, count * 2 * group * ((Optimizations & OPT_QUAD_P_BRIDGE) ? MC_TILE : QUAD_TOKENS));
      }
      pipe_barrier(PIPE_ALL);
      QuadPublishProbability<Optimizations>(index, false);
      trace.Event(job == core, index, 1, QuadClock<Optimizations>());
      trace.End(8, probability_begin);
      if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
        auto& current = pending_pv[index & 1];
        current.count = count;
        current.chunk = chunk_softmax;
        current.compact_scales = direct_probability;
        for (uint32_t p = 0; p < count; ++p) current.native[p] = native_pv[p];
        if (pending_pv_index >= 0) {
          QuadConsumePv<Optimizations>(trace, job == core, uint32_t(pending_pv_index), r.count,
          pending_pv[uint32_t(pending_pv_index) & 1].count,
          pending_pv[uint32_t(pending_pv_index) & 1].native,
          pending_pv[uint32_t(pending_pv_index) & 1].chunk,
          pending_pv[uint32_t(pending_pv_index) & 1].compact_scales, group, go_i, go, qint, tile_float,
          qstats, psb.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * 256],
          work, result, acc, metab.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * DIM],
          alphab.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * 32], gather_indices);
          pending_pv_index = -1;
        }
        if (defer_pv) pending_pv_index = int32_t(index);
        else QuadConsumePv<Optimizations>(trace, job == core, index, r.count, count,
          native_pv, chunk_softmax, direct_probability, group, go_i, go, qint, tile_float, qstats, pstats_all,
          work, result, acc, value_scales, alphas, gather_indices);
      } else QuadConsumePv<Optimizations>(trace, job == core, index, r.count, count,
        native_pv, chunk_softmax, direct_probability, group, go_i, go, qint, tile_float, qstats, pstats_all,
        work, result, acc, value_scales, alphas, gather_indices);
    }
    if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
      if (pending_pv_index >= 0) {
        QuadConsumePv<Optimizations>(trace, job == core, uint32_t(pending_pv_index), r.count,
          pending_pv[uint32_t(pending_pv_index) & 1].count,
          pending_pv[uint32_t(pending_pv_index) & 1].native,
          pending_pv[uint32_t(pending_pv_index) & 1].chunk,
          pending_pv[uint32_t(pending_pv_index) & 1].compact_scales, group, go_i, go, qint, tile_float,
          qstats, psb.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * 256],
          work, result, acc, metab.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * DIM],
          alphab.Get<float>()[(uint32_t(pending_pv_index) & 1) * QUAD_PAGES * 32], gather_indices);
      }
    }
    const int64_t tail_begin = QuadClock<Optimizations>();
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
    trace.End(13, tail_begin);
  }
  trace.Finish();
}

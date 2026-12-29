// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "mixed_cube_group_batch.h"

template <uint64_t Optimizations, uint32_t FixedGroup = 0>
__aicore__ inline void QuadQueryWorker(GM_ADDR query, GM_ADDR keys, GM_ADDR formats,
    GM_ADDR offsets, GM_ADDR scales_k, GM_ADDR scales_v, GM_ADDR lengths, GM_ADDR tables,
    GM_ADDR scratch, uint32_t batch, uint32_t heads, uint32_t kvheads, uint32_t blocks,
    uint32_t max_pages, uint32_t splits, uint64_t arena_bytes, bool int8_qk,
    float query_nmse, GM_ADDR routes) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> rawb, halfb, floatb, qrawb, qb, qworkb, qintb;
  TBuf<TPosition::VECCALC> qhalfb, qbytesb, metab, statsb, workb, controlb, relayb, countb, gatherb, commandb;
  pipe.InitBuffer(rawb, MC_TILE * DIM);
  pipe.InitBuffer(halfb, MC_TILE * DIM * 2);
  pipe.InitBuffer(floatb, MC_TILE * DIM * 4);
  pipe.InitBuffer(qrawb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qworkb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qintb, ROWS * DIM * 4);
  pipe.InitBuffer(qhalfb, ROWS * DIM * 2);
  pipe.InitBuffer(qbytesb, ROWS * DIM);
  pipe.InitBuffer(metab, QUAD_PAGES * DIM * 4);
  pipe.InitBuffer(statsb, 256 * 4);
  pipe.InitBuffer(workb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(controlb, CONTROL_BYTES);
  if constexpr (Optimizations & OPT_QUAD_COMMAND) pipe.InitBuffer(commandb, 64);
  pipe.InitBuffer(relayb, QUAD_PAGES * QUERY_RELAY_HEADER);
  pipe.InitBuffer(countb, 16 * 4);
  if constexpr (Optimizations & OPT_GROUP_BATCH) pipe.InitBuffer(gatherb, QUAD_PAGES * 8 * sizeof(uint32_t));
  auto raw = rawb.Get<int8_t>(), qbytes = qbytesb.Get<int8_t>();
  auto halfkv = halfb.Get<half>(), qhalf = qhalfb.Get<half>();
  auto tile_float = floatb.Get<float>(), qraw = qrawb.Get<float>(), q = qb.Get<float>();
  auto qwork = qworkb.Get<float>(), qstats = statsb.Get<float>(), work = workb.Get<float>();
  auto meta = metab.Get<float>(), counts = countb.Get<float>();
  auto qint = qintb.Get<int32_t>();
  auto control_local = controlb.Get<int64_t>(), relay_local = relayb.Get<int64_t>();
  LocalTensor<int64_t> cube_command;
  if constexpr (Optimizations & OPT_QUAD_COMMAND) cube_command = commandb.Get<int64_t>();
  GlobalTensor<half> qg, gqh, gkh;
  GlobalTensor<int8_t> ki, gqi;
  GlobalTensor<float> sk, sv;
  GlobalTensor<int32_t> bt, fg, lg, control_i;
  GlobalTensor<int64_t> og, relay_header;
  GlobalTensor<float> relay_float;
  qg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(query));
  ki.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(keys));
  sk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_k));
  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));
  bt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables));
  fg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(formats));
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  og.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets));
  DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(og);
  const uint32_t core = GetBlockIdx() / GetTaskRation(), group = FixedGroup ? FixedGroup : heads / kvheads;
  QuadTrace<Optimizations> trace;
  trace.Init(scratch, core, 1);
  LocalTensor<uint32_t> gather_indices;
  if constexpr (Optimizations & OPT_GROUP_BATCH) {
    gather_indices = gatherb.Get<uint32_t>();
    for (uint32_t p = 0; p < QUAD_PAGES; ++p)
      for (uint32_t h = 0; h < 8; ++h) gather_indices.SetValue(p * 8 + h, (p * group + h) * sizeof(float));
    pipe_barrier(PIPE_ALL);
  }
  auto bridge = scratch + QUAD_CORE_BASE + core * QUAD_CORE_BYTES;
  for (uint32_t job = core; job < batch * kvheads * splits; job += GetBlockNum()) {
    const int64_t init_begin = QuadClock<Optimizations>();
    const auto r = QuadGeometry(job, lg.GetValue(job / (kvheads * splits)), heads, kvheads, splits, max_pages);
    uint32_t error = r.error, quant_tiles = 0, rejected_tiles = 0, half_tiles = 0;
    uint32_t query_certificates = 0, query_single_tiles = 0, query_pair_tiles = 0;
    float maximum_query_error = 0, maximum_query_bound = 0;
    Duplicate(qhalf.ReinterpretCast<uint16_t>(), uint16_t(0), ROWS * DIM);
    Duplicate(qbytes.ReinterpretCast<uint16_t>(), uint16_t(0), ROWS * DIM / 2);
    Duplicate(qstats, 0.0f, 256);
    Duplicate(counts, 0.0f, 16);
    pipe_barrier(PIPE_ALL);
    DataCopy(qhalf, qg[(uint64_t(r.seq) * heads + r.head * group) * DIM], group * DIM);
    pipe_barrier(PIPE_ALL);
    Cast(qraw, qhalf, RoundMode::CAST_NONE, group * DIM);
    pipe_barrier(PIPE_ALL);
    trace.End(12, init_begin);
    uint32_t first_unretired = 0;
    bool staged_key_in_use = false;
    for (uint32_t index = 0; index < r.count; ++index) {
      if constexpr (Optimizations & OPT_QUAD_Q_BANKS) {
        // Q alternates between two banks. A staged FP16 K uses the original
        // shared bridge and needs the previous QK to finish before reuse.
        const uint32_t live_slots = staged_key_in_use ? 1 : 2;
        while (first_unretired + live_slots <= index) {
          const int64_t relay_free = QuadWaitQuery<Optimizations>(trace, first_unretired, true, 5);
          ++first_unretired;
          trace.Event(job == core, index, 3, relay_free);
        }
        staged_key_in_use = false;
      } else if (index) {
        const int64_t relay_free = QuadWaitQuery<Optimizations>(trace, index - 1, true, 5);
        trace.Event(job == core, index, 3, relay_free);
      }
      const bool odd_bank = (Optimizations & OPT_QUAD_Q_BANKS) && (index & 1);
      const uint32_t q_half_offset = odd_bank ? QUAD_QH_ODD : QUAD_QH;
      const uint32_t q_int8_offset = odd_bank ? QUAD_QI_ODD : QUAD_QI;
      const int64_t query_begin = QuadClock<Optimizations>();
      trace.Event(job == core, index, 0, query_begin);
      Duplicate(relay_local.ReinterpretCast<int32_t>(), int32_t(0), QUAD_PAGES * QUERY_RELAY_HEADER / 4);
      if constexpr (Optimizations & OPT_QUAD_COMMAND)
        Duplicate(cube_command.ReinterpretCast<int32_t>(), int32_t(0), 16);
      pipe_barrier(PIPE_ALL);
      const uint32_t count = QuadPages(r, index);
      PreparedMixedQuery batched[QUAD_PAGES];
      bool bounded_query_scale[QUAD_PAGES] = {};
      bool batch_query = false;
      if constexpr (Optimizations & OPT_GROUP_BATCH) {
        batch_query = int8_qk && !error && count == QUAD_PAGES && QUAD_PAGES * group <= MAX_GROUP;
        if (batch_query) {
          for (uint32_t p = 0; p < QUAD_PAGES; ++p) {
            const uint32_t tile = r.begin + index * r.width + p;
            const auto page = ReadCubePage(bt, fg, og, r.seq, r.head, tile, max_pages, kvheads, blocks, arena_bytes);
            const uint32_t valid = r.length - tile * MC_TILE < MC_TILE ? r.length - tile * MC_TILE : MC_TILE;
            batch_query &= page.valid && page.format == 1 && valid == MC_TILE;
            if (!batch_query) break;
            const uint32_t physical = uint32_t(bt.GetValue(r.seq * max_pages + tile));
            const uint64_t scale_index = (uint64_t(physical) * kvheads + r.head) * DIM;
            batched[p] = {page.offset, valid, 1, 2, 0, false, scale_index};
          }
        }
        if (batch_query) {
          for (uint32_t p = 0; p < QUAD_PAGES; ++p) {
            DataCopy(meta[p * DIM], sk[batched[p].scale_index], DIM);
            if constexpr (Optimizations & OPT_WARM_V_SCALE)
              DataCopy(tile_float[MAX_GROUP * DIM + p * DIM], sv[batched[p].scale_index], DIM);
          }
          pipe_barrier(PIPE_ALL);
          if constexpr (Optimizations & OPT_QUAD_BATCH_Q_SCALE) {
            // Repeat across pages. Each repeat selects the next K scale but
            // broadcasts the same query head, keeping the page-major Q layout.
            constexpr uint8_t row_blocks = DIM * sizeof(float) / 32;
            for (uint32_t h = 0; h < group; ++h)
              for (uint32_t d = 0; d < DIM; d += 64)
                Mul(q[h * DIM + d], qraw[h * DIM + d], meta[d], 64, QUAD_PAGES,
                    {1, 1, 1, uint8_t(group * row_blocks), 0, row_blocks});
          } else {
            for (uint32_t p = 0; p < QUAD_PAGES; ++p)
              for (uint32_t d = 0; d < DIM; d += 64)
                Mul(q[p * group * DIM + d], qraw[d], meta[p * DIM + d], 64, group, {1, 1, 1, 16, 16, 0});
          }
          pipe_barrier(PIPE_V);
          bool single = false;
          QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0,
            (Optimizations & (OPT_PAIR_CERT_Q | OPT_PAIR_BINARY_Q)) != 0,
            (Optimizations & OPT_PAIR_BINARY_Q) != 0, false,
            (Optimizations & OPT_QUAD_Q_ROW_BOUNDS) != 0>(q, tile_float, qwork, qint, qhalf, qbytes, qstats, work, QUAD_PAGES * group,
                       query_nmse, -1.0f, single, false);
          if constexpr (Optimizations & OPT_QUAD_Q_PUBLISH) {
            // The UB has all high rows followed by all low rows. Two
            // strided stores preserve Cube's [page, component, head] order.
            // A rejected page still reads only its staged FP16 operands.
            gqi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + q_int8_offset));
            const uint16_t blocks_per_component = group * DIM / 32;
            const DataCopyParams publish(QUAD_PAGES, blocks_per_component, 0, blocks_per_component);
            DataCopy(gqi, qbytes, publish);
            DataCopy(gqi[group * DIM], qbytes[QUAD_PAGES * group * DIM], publish);
          }
          for (uint32_t p = 0; p < QUAD_PAGES; ++p) {
            auto& page = batched[p];
            const float measured = GroupPairError(qstats[p * group], group, query_nmse,
              (Optimizations & (OPT_QUAD_VECTOR_GUARD | OPT_PAIR_CERT_Q | OPT_PAIR_BINARY_Q |
                                OPT_QUAD_Q_ROW_BOUNDS)) != 0);
            const float qe = measured < 0 ? -measured : measured;
            if (measured < 0) {
              // The accepted measured-error certificate checks a finite
              // source maximum <= 1e18 (analytical Q guards are tighter).
              // Thus both Q scales are finite and below 2^54. Reuse this
              // existing proof; do not rescan the scales on AIV0.
              if constexpr (Optimizations & OPT_QUAD_P_PROVEN) bounded_query_scale[p] = true;
              ++query_certificates;
              maximum_query_bound = qe > maximum_query_bound ? qe : maximum_query_bound;
            } else maximum_query_error = qe > maximum_query_error ? qe : maximum_query_error;
            if (qe <= query_nmse) {
              page.mode = 1;
              if constexpr (!(Optimizations & OPT_QUAD_Q_PUBLISH)) {
                gqi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + q_int8_offset) + p * 2 * group * DIM);
                DataCopy(gqi, qbytes[p * group * DIM], group * DIM);
                DataCopy(gqi[group * DIM], qbytes[(QUAD_PAGES * group + p * group) * DIM], group * DIM);
              }
              ++quant_tiles;
              ++query_pair_tiles;
            } else {
              ++rejected_tiles;
              gkh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QUAD_KH + p * MC_TILE * DIM * 2));
              gqh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + q_half_offset) + p * group * DIM);
              Cast(qhalf, q[p * group * DIM], RoundMode::CAST_NONE, group * DIM);
              DataCopy(raw, ki[page.offset], MC_TILE * DIM);
              pipe_barrier(PIPE_ALL);
              Cast(halfkv, raw, RoundMode::CAST_NONE, MC_TILE * DIM);
              pipe_barrier(PIPE_ALL);
              DataCopy(gkh, halfkv, MC_TILE * DIM);
              DataCopy(gqh, qhalf, group * DIM);
            }
            if constexpr (Optimizations & OPT_GROUP_RELAY) {
              if (page.mode != 1) pipe_barrier(PIPE_ALL);
            } else {
              const uint64_t tile = r.begin + index * r.width + p;
              const uint64_t address = ((uint64_t(r.seq) * kvheads + r.head) * max_pages + tile) * CONTROL_BYTES;
              control_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(routes + address));
              Duplicate(control_local.ReinterpretCast<int32_t>(), int32_t(0), 16);
              pipe_barrier(PIPE_ALL);
              control_local.SetValue(0, int64_t(page.mode));
              control_local.SetValue(1, int64_t(page.offset));
              pipe_barrier(PIPE_ALL);
              DataCopy(control_i, control_local.ReinterpretCast<int32_t>(), 16);
              pipe_barrier(PIPE_ALL);
            }
          }
        }
      }
      for (uint32_t p = 0; p < count; ++p) {
        gqh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + q_half_offset) + p * group * DIM);
        gqi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + q_int8_offset) + p * 2 * group * DIM);
        gkh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QUAD_KH + p * MC_TILE * DIM * 2));
        // Both packed Q operands are produced every group. A previous INT8
        // group must not leave stale scaled FP16 Q in a later FP16 page slot.
        bool half_query_written = false;
        const auto prepared = batch_query ? batched[p] : PrepareMixedQuery<uint32_t(Optimizations & 0x7fffffffULL)>(r.seq, r.head, r.begin + index * r.width + p,
          r.length, max_pages, kvheads, blocks, arena_bytes, group, int8_qk, query_nmse, true, routes,
          bt, fg, og, sk, sv, ki, gkh, gqi, gqh, control_i, control_local, meta, q, qraw,
          tile_float, qwork, qint, qhalf, qbytes, qstats, work, halfkv, raw, error,
          quant_tiles, rejected_tiles, half_tiles, maximum_query_error, maximum_query_bound,
          query_certificates, query_single_tiles, query_pair_tiles, half_query_written, false);
        if constexpr (Optimizations & OPT_QUAD_Q_BANKS) staged_key_in_use |= prepared.mode >= 2;
        auto local = relay_local[p * QUERY_RELAY_HEADER / 8];
        if (prepared.mode == 1) {
          if (batch_query) {
            // Gather keeps the source, destination and index tensors aligned
            // while selecting a compact page's possibly unaligned row slice.
            Gather(local.ReinterpretCast<float>()[QUERY_RELAY_HIGH / 4], qstats[32], gather_indices[p * 8], 0, group);
            Gather(local.ReinterpretCast<float>()[QUERY_RELAY_LOW / 4], qstats[160], gather_indices[p * 8], 0, group);
          } else {
            Adds(local.ReinterpretCast<float>()[QUERY_RELAY_HIGH / 4], qstats[32], 0.0f, 8);
            Adds(local.ReinterpretCast<float>()[QUERY_RELAY_LOW / 4], qstats[160], 0.0f, 8);
          }
          // The batched gathers read stable qstats and write disjoint relay
          // fields. The barrier before copying the relay completes them all.
          if (!(Optimizations & OPT_QUAD_Q_PUBLISH) || !batch_query) pipe_barrier(PIPE_ALL);
        }
        local.SetValue(0, int64_t(prepared.offset));
        local.SetValue(1, int64_t(prepared.mode));
        local.SetValue(2, int64_t(prepared.format));
        local.SetValue(3, int64_t(prepared.valid));
        local.SetValue(4, int64_t(prepared.error));
        local.SetValue(5, int64_t(prepared.query_single));
        local.SetValue(6, int64_t(prepared.scale_index));
        if constexpr (Optimizations & OPT_QUAD_P_PROVEN)
          local.SetValue(7, int64_t(bounded_query_scale[p]));
        if constexpr (Optimizations & OPT_QUAD_COMMAND) {
          cube_command.SetValue(p, int64_t(prepared.offset));
          cube_command.ReinterpretCast<int32_t>().SetValue(8 + p, int32_t(prepared.mode));
        }
      }
      auto relay = QuadRelay<Optimizations>(scratch, core, index);
      relay_header.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(relay));
      relay_float.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(relay));
      if (index + 1 == r.count) {
        counts.SetValue(0, float(int32_t(quant_tiles)));
        counts.SetValue(1, float(int32_t(rejected_tiles)));
        counts.SetValue(2, float(int32_t(half_tiles)));
        counts.SetValue(3, maximum_query_error);
        counts.SetValue(8, maximum_query_bound);
        counts.SetValue(10, float(int32_t(query_certificates)));
        counts.SetValue(12, float(int32_t(query_single_tiles)));
        counts.SetValue(14, float(int32_t(query_pair_tiles)));
        pipe_barrier(PIPE_ALL);
        DataCopy(relay_float[QUAD_RELAY_DIAG / 4], counts, 16);
      }
      pipe_barrier(PIPE_ALL);
      DataCopy(relay_header, relay_local, QUAD_PAGES * QUERY_RELAY_HEADER / 8);
      if constexpr (Optimizations & OPT_QUAD_COMMAND)
        DataCopy(relay_header[QUAD_COMMAND_OFF / sizeof(int64_t)], cube_command, 8);
      pipe_barrier(PIPE_ALL);
      QuadPublishQuery<Optimizations>(index, false);
      trace.Event(job == core, index, 1, QuadClock<Optimizations>());
      trace.End(6, query_begin);
      if (index) {
        if (index > 1) trace.template Wait<3>(14);
        QuadPublishProbability<Optimizations>(index - 1, true);
        trace.Event(job == core, index - 1, 2, QuadClock<Optimizations>());
      }
    }
    const int64_t tail_begin = QuadClock<Optimizations>();
    if (r.count) {
      if constexpr (Optimizations & OPT_QUAD_Q_BANKS) {
        while (first_unretired < r.count) {
          QuadWaitQuery<Optimizations>(trace, first_unretired, true, 5);
          ++first_unretired;
        }
      } else QuadWaitQuery<Optimizations>(trace, r.count - 1, true, 5);
      if (r.count > 1) trace.template Wait<3>(14);
      QuadPublishProbability<Optimizations>(r.count - 1, true);
      trace.Event(job == core, r.count - 1, 2, QuadClock<Optimizations>());
      trace.template Wait<3>(14);
    }
    trace.End(13, tail_begin);
  }
  trace.Finish();
}

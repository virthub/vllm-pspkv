// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// One complete physical page per tile: its format and channel scales are
// immutable after sealing. Do not combine pages with different scales in QK.
template <uint32_t Optimizations>
__aicore__ inline void MixedCubeStreamWorker(GM_ADDR keys, GM_ADDR values, GM_ADDR lengths,
    GM_ADDR scratch, uint32_t batch, uint32_t heads, uint32_t kvheads,
    uint32_t max_pages, uint32_t splits, bool int8_pv, bool inferred_pv, bool paired,
    GM_ADDR routes, GM_ADDR tables, GM_ADDR formats, GM_ADDR offsets,
    uint32_t blocks, uint64_t arena_bytes) {
  using namespace AscendC;
  TPipe pipe;
  TBuf<TPosition::A1> ab, query_resident;
  TBuf<TPosition::B1> bb, next_bb, value_bb, next_value_bb;
  TBuf<TPosition::A2> a2b;
  TBuf<TPosition::B2> b2b;
  TBuf<TPosition::CO1> cb;
  pipe.InitBuffer(ab, ROWS * MC_TILE * 2);
  if constexpr (Optimizations & OPT_RESIDENT_Q)
    pipe.InitBuffer(query_resident, ROWS * DIM * 2);
  pipe.InitBuffer(bb, MC_TILE * DIM * 2);
  pipe.InitBuffer(a2b, ROWS * MC_TILE * 2);
  pipe.InitBuffer(b2b, MC_TILE * DIM * 2);
  pipe.InitBuffer(cb, ROWS * MC_TILE * 4);
  constexpr bool page_controls = Optimizations & OPT_PAGE_CONTROLS;
  constexpr bool prefetch = Optimizations & OPT_PREFETCH;
  const uint32_t group = heads / kvheads;
  const uint32_t half_rows = Optimizations & OPT_VALID_ROWS ? group : ROWS;
  const uint32_t int8_rows = Optimizations & OPT_VALID_ROWS ? group * (paired ? 2 : 1) : ROWS;
  if (prefetch) {
    pipe.InitBuffer(next_bb, MC_TILE * DIM * 2);
    pipe.InitBuffer(value_bb, MC_TILE * DIM * 2);
    pipe.InitBuffer(next_value_bb, MC_TILE * DIM * 2);
  }
  auto a1 = ab.Get<half>(), b1 = bb.Get<half>();
  auto a2 = a2b.Get<half>(), b2 = b2b.Get<half>();
  auto c = cb.Get<float>();
  GlobalTensor<int32_t> lg;
  GlobalTensor<int32_t> table_g, format_g;
  GlobalTensor<int64_t> offset_g;
  table_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables));
  format_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(formats));
  offset_g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets));
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  const uint32_t core = GetBlockIdx();
  auto trace = InitCubeStageTrace<Optimizations>(scratch, core);
  GM_ADDR bridge = scratch + core * CORE_BYTES;
  GlobalTensor<int64_t> control;
  GlobalTensor<half> qh, ph, kh, vh;
  GlobalTensor<int8_t> qi, pi, ki, vi;
  GlobalTensor<float> scores, result;
  GlobalTensor<int32_t> scores_i, result_i;
  control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(bridge));
  if (page_controls) {
    // One invalidation per launch, including graph replay. Each page control
    // has its own 64-byte line and is read only after AIV publishes flag 0.
    DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE,
                            DcciDst::CACHELINE_OUT>(control);
  }
  qh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QH_OFF));
  qi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + Q8_OFF));
  pi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + P_OFF));
  ph.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + P_OFF));
  scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + S_OFF));
  scores_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + S_OFF));
  result.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + O_OFF));
  result_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + O_OFF));
  for (uint32_t job = core; job < batch * kvheads * splits; job += GetBlockNum()) {
    const int64_t job_start = StageBegin<Optimizations>();
    const uint32_t seq = job / (kvheads * splits), sp = job / kvheads % splits;
    const uint32_t head = job % kvheads;
    const int32_t requested = lg.GetValue(seq);
    const uint32_t length = requested < 0 || uint64_t(requested) > uint64_t(max_pages) * MC_TILE ? 0 : requested;
    const uint32_t tiles = (length + MC_TILE - 1) / MC_TILE;
    const uint32_t begin = tiles * sp / splits, end = tiles * (sp + 1) / splits;
    bool query_loaded = false;
    CubePage prefetched;
    if (prefetch && begin < end) {
      b1 = bb.Get<half>();
      prefetched = ReadCubePage(table_g, format_g, offset_g, seq, head, begin,
                               max_pages, kvheads, blocks, arena_bytes);
      PrefetchCubeKey(prefetched, keys, b1);
    }
    struct Command { int64_t mode = 0; uint64_t offset = 0; uint32_t valid = 0; bool prefetched_v = false; };
    Command pending[2];
    const uint32_t count = end - begin;
    StageRecord<Optimizations>(trace, 0, job_start);
    // QK0, QK1, PV0, QK2, PV1, ..., PVlast. One score bridge is safe:
    // AIV reads scores_i before publishing Q_{i+1}; P has its own bridge.
    for (uint32_t step = 0; step < 2 * count; ++step) {
      const bool query_stage = step == 0 || ((step & 1) && step + 1 < 2 * count);
      const uint32_t tile = begin + (query_stage ? (step + 1) / 2 : (step & 1) ? count - 1 : step / 2 - 1);
      if (query_stage) {
        if (prefetch)
          b1 = (tile - begin) % 2 == 0 ? bb.Get<half>() : next_bb.Get<half>();
        if (page_controls) {
          const uint64_t index = (uint64_t(seq) * kvheads + head) * max_pages + tile;
          control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes + index * CONTROL_BYTES));
        }
        StageWait<Optimizations, 0, 11>(trace);
        const int64_t query_start = StageBegin<Optimizations>();
        // AIV overwrites this same cache line for each page and graph replay.
        // Invalidate Scalar DCache before reading its MTE3-produced message.
        if (!page_controls)
          DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
                                  DcciDst::CACHELINE_OUT>(control);
        const int64_t mode = control.GetValue(0);
        const CubePage page = prefetch ? prefetched : CubePage{};
        const uint64_t offset = prefetch ? page.offset : control.GetValue(1);
        const uint32_t valid = length - tile * MC_TILE < MC_TILE ? length - tile * MC_TILE : MC_TILE;
        if (mode == 1) {
          ki.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(keys + offset));
          DataCopy(a1.ReinterpretCast<int8_t>(), qi, Nd2NzParams(1, int8_rows, DIM, 0, DIM, ROWS, 1, 0));
          if (!prefetch)
            DataCopy(b1.ReinterpretCast<int8_t>(), ki, Nd2NzParams(1, MC_TILE, DIM, 0, DIM, MC_TILE, 1, 0));
          CubeFence<HardEvent::MTE2_MTE1>();
          LoadData(a2.ReinterpretCast<int8_t>(), a1.ReinterpretCast<int8_t>(),
                   LoadData2dParams(0, DIM / 32, 1, 0, 0, false, 0));
          LoadData(b2.ReinterpretCast<int8_t>(), b1.ReinterpretCast<int8_t>(),
                   LoadData2dParams(0, MC_TILE * DIM / 512, 1, 0, 0, false, 0));
          CubeFence<HardEvent::MTE1_M>();
          Mmad(c.ReinterpretCast<int32_t>(), a2.ReinterpretCast<int8_t>(), b2.ReinterpretCast<int8_t>(),
               MmadParams(ROWS, MC_TILE, DIM, 0, false, true));
          CubeFence<HardEvent::M_FIX>();
          Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(scores_i, c.ReinterpretCast<int32_t>(),
                                                 FixpipeParamsV220(MC_TILE, int8_rows, ROWS, MC_TILE, false));
        } else {
          kh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mode == 0 ? keys + offset : bridge + KH_OFF));
          auto query_l1 = a1;
          if constexpr (Optimizations & OPT_RESIDENT_Q) {
            if (mode == 0) query_l1 = query_resident.Get<half>();
          }
          if (!(Optimizations & OPT_RESIDENT_Q) || mode != 0 || !query_loaded)
            DataCopy(query_l1, qh, Nd2NzParams(1, half_rows, DIM, 0, DIM, ROWS, 1, 0));
          if (mode == 0) query_loaded = true;
          if (!prefetch || mode != 0)
            DataCopy(b1, kh, Nd2NzParams(1, MC_TILE, DIM, 0, DIM, MC_TILE, 1, 0));
          CubeFence<HardEvent::MTE2_MTE1>();
          LoadData(a2, query_l1, LoadData2dParams(0, DIM / 16, 1, 0, 0, false, 0));
          LoadData(b2, b1, LoadData2dParams(0, MC_TILE / 2, 1, 0, 0, false, 0));
          CubeFence<HardEvent::MTE1_M>();
          Mmad(c, a2, b2, MmadParams(ROWS, MC_TILE, DIM, 0, false, true));
          CubeFence<HardEvent::M_FIX>();
          Fixpipe<float, float, CFG_ROW_MAJOR>(scores, c, FixpipeParamsV220(MC_TILE, half_rows, ROWS, MC_TILE, false));
        }
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        bool prefetched_v = false;
        LocalTensor<half> value_l1 = b1;
        if (prefetch) {
          value_l1 = (tile - begin) % 2 == 0 ? value_bb.Get<half>() : next_value_bb.Get<half>();
          // The current K L1 read is complete. Transfer V and the next K in
          // parallel with AIV's softmax/P encoding; keep independent K banks.
          CubeFence<HardEvent::MTE1_MTE2>();
          if (inferred_pv && (mode == 1 || mode == 2)) {
            vi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values + offset));
            DataCopy(value_l1.ReinterpretCast<int8_t>(), vi,
                     Nd2NzParams(1, MC_TILE, DIM, 0, DIM, MC_TILE, 1, 0));
            prefetched_v = true;
          } else if (mode == 0 && valid == MC_TILE) {
            vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values + offset));
            DataCopy(value_l1, vh, Nd2NzParams(1, MC_TILE, DIM, 0, DIM, MC_TILE, 1, 0));
            prefetched_v = true;
          }
          if (tile + 1 < end) {
            prefetched = ReadCubePage(table_g, format_g, offset_g, seq, head, tile + 1,
                                     max_pages, kvheads, blocks, arena_bytes);
            auto next_l1 = (tile - begin) % 2 == 0 ? next_bb.Get<half>() : bb.Get<half>();
            PrefetchCubeKey(prefetched, keys, next_l1);
          }
        }
        pending[(tile - begin) % 2] = {mode, offset, valid, prefetched_v};
        const int64_t query_end = StageRecord<Optimizations>(trace, 12, query_start);
        StageEvent<Optimizations>(trace, job == core, tile - begin, 0, query_start);
        StageEvent<Optimizations>(trace, job == core, tile - begin, 1, query_end);
        continue;
      }
      const auto command = pending[(tile - begin) % 2];
      const auto mode = command.mode;
      const auto offset = command.offset;
      const auto valid = command.valid;
      const bool prefetched_v = command.prefetched_v;
      auto value_l1 = (tile - begin) % 2 == 0 ? value_bb.Get<half>() : next_value_bb.Get<half>();
      const uint64_t index = (uint64_t(seq) * kvheads + head) * max_pages + tile;
      control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes + index * CONTROL_BYTES));
      StageWait<Optimizations, 2, 13>(trace);
      const int64_t value_start = StageBegin<Optimizations>();
      CubeFence<HardEvent::M_MTE1>();
      bool native_pv = false;
      if (int8_pv && (mode == 1 || mode == 2)) {
        if (inferred_pv) {
          native_pv = true;
        } else {
          DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
                                  DcciDst::CACHELINE_OUT>(control);
          native_pv = control.GetValue(2) == 1;
        }
      }
      if (native_pv) {
        vi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values + offset));
        DataCopy(a1.ReinterpretCast<int8_t>(), pi, Nd2NzParams(1, int8_rows, MC_TILE, 0, MC_TILE, ROWS, 1, 0));
        if (!prefetched_v)
          DataCopy(value_l1.ReinterpretCast<int8_t>(), vi,
                   Nd2NzParams(1, MC_TILE, DIM, 0, DIM, MC_TILE, 1, 0));
        CubeFence<HardEvent::MTE2_MTE1>();
        LoadData(a2.ReinterpretCast<int8_t>(), a1.ReinterpretCast<int8_t>(),
                 LoadData2dParams(0, MC_TILE / 32, 1, 0, 0, false, 0));
        LoadData2dTransposeParams transpose;
        transpose.repeatTimes = DIM / 32;
        transpose.srcStride = MC_TILE / 32;
        transpose.dstGap = 1;
        transpose.dstFracGap = 0;
        for (uint32_t k = 0; k < MC_TILE / 32; ++k)
          LoadDataWithTranspose(b2.ReinterpretCast<int8_t>()[k * DIM * 32],
              value_l1.ReinterpretCast<int8_t>()[k * 1024], transpose);
        CubeFence<HardEvent::MTE1_M>();
        CubeFence<HardEvent::FIX_M>();
        Mmad(c.ReinterpretCast<int32_t>(), a2.ReinterpretCast<int8_t>(), b2.ReinterpretCast<int8_t>(),
             MmadParams(ROWS, DIM, MC_TILE, 0, false, true));
        CubeFence<HardEvent::M_FIX>();
        Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(result_i, c.ReinterpretCast<int32_t>(),
                                               FixpipeParamsV220(DIM, int8_rows, ROWS, DIM, false));
      } else {
        vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
            mode == 0 && valid == MC_TILE ? values + offset : bridge + VH_OFF));
        DataCopy(a1, ph, Nd2NzParams(1, half_rows, MC_TILE, 0, MC_TILE, ROWS, 1, 0));
        if (!prefetched_v)
          DataCopy(value_l1, vh, Nd2NzParams(1, MC_TILE, DIM, 0, DIM, MC_TILE, 1, 0));
        CubeFence<HardEvent::MTE2_MTE1>();
        LoadData(a2, a1, LoadData2dParams(0, MC_TILE / 16, 1, 0, 0, false, 0));
        for (uint32_t k = 0; k < MC_TILE / 16; ++k)
          LoadData(b2[k * DIM * 16], value_l1[k * 256],
                   LoadData2dParams(0, DIM / 16, MC_TILE / 16, 0, 0, true, 0));
        CubeFence<HardEvent::MTE1_M>();
        CubeFence<HardEvent::FIX_M>();
        Mmad(c, a2, b2, MmadParams(ROWS, DIM, MC_TILE, 0, false, true));
        CubeFence<HardEvent::M_FIX>();
        Fixpipe<float, float, CFG_ROW_MAJOR>(result, c, FixpipeParamsV220(DIM, half_rows, ROWS, DIM, false));
      }
      CrossCoreSetFlag<2, PIPE_FIX>(3);
      CubeFence<HardEvent::FIX_MTE2>();
      const int64_t value_end = StageRecord<Optimizations>(trace, 14, value_start);
      StageEvent<Optimizations>(trace, job == core, tile - begin, 2, value_start);
      StageEvent<Optimizations>(trace, job == core, tile - begin, 3, value_end);
    }
  }
  FlushCubeStageTrace<Optimizations>(trace);
}


struct PreparedMixedQuery {
  uint64_t offset = 0;
  uint32_t valid = 0, format = 0, mode = 0, error = 0;
  bool query_single = false;
  uint64_t scale_index = 0;
};

template <uint32_t Optimizations>
__aicore__ inline PreparedMixedQuery PrepareMixedQuery(uint32_t seq, uint32_t head, uint32_t tile, uint32_t length, uint32_t max_pages,
    uint32_t kvheads, uint32_t blocks, uint64_t arena_bytes, uint32_t group,
    bool int8_qk, float query_nmse, bool paired, GM_ADDR routes,
    GlobalTensor<int32_t>& bt, GlobalTensor<int32_t>& fg, GlobalTensor<int64_t>& og,
    GlobalTensor<float>& sk, GlobalTensor<float>& sv, GlobalTensor<int8_t>& ki,
    GlobalTensor<half>& gkh, GlobalTensor<int8_t>& gqi, GlobalTensor<half>& gqh,
    GlobalTensor<int32_t>& control_i, LocalTensor<int64_t> control_local,
    LocalTensor<float> meta, LocalTensor<float> q, LocalTensor<float> qraw,
    LocalTensor<float> tile_float, LocalTensor<float> qwork, LocalTensor<int32_t> qint,
    LocalTensor<half> qhalf, LocalTensor<int8_t> qbytes, LocalTensor<float> qstats,
    LocalTensor<float> work, LocalTensor<half> halfkv, LocalTensor<int8_t> raw,
    uint32_t& error, uint32_t& quant_tiles, uint32_t& rejected_tiles, uint32_t& half_tiles,
    float& maximum_query_error, float& maximum_query_bound, uint32_t& query_certificates,
    uint32_t& query_single_tiles, uint32_t& query_pair_tiles, bool& half_query_written, bool publish = true) {
  constexpr auto optimizations = Optimizations;
  bool query_single = false;
  if (optimizations & OPT_PAGE_CONTROLS) {
    const uint64_t index = (uint64_t(seq) * kvheads + head) * max_pages + tile;
    control_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(routes + index * CONTROL_BYTES));
  }
  const uint32_t valid = length - tile * MC_TILE < MC_TILE ? length - tile * MC_TILE : MC_TILE;
  const int32_t physical = bt.GetValue(seq * max_pages + tile);
  uint32_t format = 0;
  uint64_t offset = 0;
  uint64_t scale_index = 0;
  if (physical < 0 || uint32_t(physical) >= blocks) {
    error |= 2;
  } else {
    const uint32_t mh = uint32_t(physical) * kvheads + head;
    const int64_t candidate = og.GetValue(mh);
    format = fg.GetValue(mh * 8);
    if (format > 1) error |= 4;
    const uint64_t span = uint64_t(MC_TILE) * DIM * (format == 1 ? 1 : 2);
    if (candidate < 0 || uint64_t(candidate) % 32 || span > arena_bytes || uint64_t(candidate) > arena_bytes - span)
      error |= 8;
    else
      offset = candidate;
    if (!error && format == 1) {
      DataCopy(meta, sk[uint64_t(mh) * DIM], DIM);
      if constexpr (Optimizations & OPT_DIRECT_V_SCALE)
        scale_index = uint64_t(mh) * DIM;
      else
        DataCopy(meta[DIM], sv[uint64_t(mh) * DIM], DIM);
      pipe_barrier(PIPE_ALL);
      if constexpr (Optimizations & OPT_WARM_V_SCALE) {
        // Warm the source cache lines without a GM relay write. This DMA is
        // independent of Q's K-scale multiplication and may overlap Vector
        // work. PrepareMixedQuery's later completion fences finish it before
        // Q-ready is published. AIV0 still reads the authoritative V scales.
        DataCopy(meta[DIM], sv[uint64_t(mh) * DIM], DIM);
      }
    }
  }
  uint32_t mode = error ? 3 : format == 1 ? 2 : 0;
  if (!error && format == 1) {
    for (uint32_t d = 0; d < DIM; d += 64)
      Mul(q[d], qraw[d], meta[d], 64, group, {1, 1, 1, 16, 16, 0});
    pipe_barrier(PIPE_V);
    if (int8_qk) {
      const float measured = paired ? QuantizePair(q, tile_float, qwork, qint, qhalf, qbytes, qstats, work, group,
                                        optimizations & OPT_CERTIFICATE ? query_nmse : -1.0f,
                                        optimizations & (OPT_ADAPTIVE_COMPONENTS | OPT_ADAPTIVE_QUERY) ? query_nmse : -1.0f,
                                        query_single, false)
                              : QuantizeQuery(q, qwork, qint, qhalf, qbytes, qstats, work, group);
      const float qe = measured < 0.0f ? -measured : measured;
      if (measured < 0.0f) {
        ++query_certificates;
        maximum_query_bound = qe > maximum_query_bound ? qe : maximum_query_bound;
      } else {
        maximum_query_error = qe > maximum_query_error ? qe : maximum_query_error;
      }
      if (qe <= query_nmse) {
        mode = 1;
        DataCopy(gqi, qbytes, group * DIM * (paired && !query_single ? 2 : 1));
        ++quant_tiles;
        if (paired && !query_single) ++query_pair_tiles;
        else ++query_single_tiles;
      } else {
        ++rejected_tiles;
      }
    }
    if (mode == 2) {
      Cast(qhalf, q, RoundMode::CAST_NONE, group * DIM);
      DataCopy(raw, ki[offset], MC_TILE * DIM);
      pipe_barrier(PIPE_ALL);
      Cast(halfkv, raw, RoundMode::CAST_NONE, MC_TILE * DIM);
      pipe_barrier(PIPE_ALL);
      DataCopy(gkh, halfkv, MC_TILE * DIM);
    }
  } else {
    ++half_tiles;
    if (!(Optimizations & OPT_RESIDENT_Q) || error || !half_query_written)
      Cast(qhalf, qraw, RoundMode::CAST_NONE, group * DIM);
    if (error) {
      Duplicate(halfkv.ReinterpretCast<uint16_t>(), uint16_t(0), MC_TILE * DIM);
      pipe_barrier(PIPE_ALL);
      DataCopy(gkh, halfkv, MC_TILE * DIM);
    }
  }
  pipe_barrier(PIPE_ALL);
  if (mode != 1 && (!(Optimizations & OPT_RESIDENT_Q) || mode != 0 || !half_query_written))
    DataCopy(gqh, qhalf, group * DIM);
  if (mode == 0) half_query_written = true;
  if constexpr (Optimizations & OPT_GROUP_RELAY) {
    // Grouped Cube consumes the existing query relay. Complete a staged
    // FP16 operand before its shared UB source is reused by the next page.
    if (mode != 1) pipe_barrier(PIPE_ALL);
  } else {
    Duplicate(control_local.ReinterpretCast<int32_t>(), int32_t(0), 16);
    pipe_barrier(PIPE_ALL);
    control_local.SetValue(0, mode);
    control_local.SetValue(1, offset);
    pipe_barrier(PIPE_ALL);
    DataCopy(control_i, control_local.ReinterpretCast<int32_t>(), 16);
    pipe_barrier(PIPE_ALL);
  }
  if (publish) CrossCoreSetFlag<2, PIPE_MTE3>(0);
  return {offset, valid, format, mode, error, query_single, scale_index};
}

template <uint32_t Optimizations>
__aicore__ inline void StreamIdleWorker(GM_ADDR lengths, uint32_t batch, uint32_t kvheads,
    uint32_t max_pages, uint32_t splits) {
  GlobalTensor<int32_t> lg;
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  for (uint32_t job = GetBlockIdx() / GetTaskRation(); job < batch * kvheads * splits; job += GetBlockNum()) {
    const auto requested = lg.GetValue(job / (kvheads * splits));
    const uint32_t length = requested < 0 || uint64_t(requested) > uint64_t(max_pages) * MC_TILE ? 0 : requested;
    const uint32_t tiles = (length + MC_TILE - 1) / MC_TILE, sp = job / kvheads % splits;
    const uint32_t begin = tiles * sp / splits, end = tiles * (sp + 1) / splits;
    if (begin < end) CrossCoreSetFlag<2, PIPE_MTE3>(0);
    for (uint32_t tile = begin; tile < end; ++tile) {
      CrossCoreWaitFlag<2, PIPE_MTE2>(1);
      if (tile + 1 < end) CrossCoreSetFlag<2, PIPE_MTE3>(0);
      CrossCoreSetFlag<2, PIPE_MTE3>(2);
      CrossCoreWaitFlag<2, PIPE_MTE2>(3);
    }
  }
}

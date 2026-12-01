// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// AIV1 prepares the next Q while AIV0 restores the current score and encodes P.
// Both AIVs still participate in mode-2 flag 0/2, and both consume flag 1/3.
// Thus Cube never overwrites score_i before AIV0 has copied it into UB.
template <uint32_t Optimizations>
__aicore__ inline void MixedQueryWorker(GM_ADDR query, GM_ADDR keys, GM_ADDR formats,
    GM_ADDR offsets, GM_ADDR scales_k, GM_ADDR scales_v, GM_ADDR lengths,
    GM_ADDR tables, GM_ADDR scratch, uint32_t batch, uint32_t heads,
    uint32_t kvheads, uint32_t blocks, uint32_t max_pages, uint32_t splits,
    uint64_t arena_bytes, bool int8_qk, float query_nmse, bool paired, GM_ADDR routes) {
  static_assert((Optimizations & OPT_STREAM) && (Optimizations & OPT_PAGE_CONTROLS),
                "Dual query preparation requires the stream page-control protocol");
  TPipe pipe;
  TBuf<TPosition::VECCALC> rawb, halfb, floatb, qrawb, qb, qworkb;
  TBuf<TPosition::VECCALC> qintb, qhalfb, qbytesb, metab, statsb, workb;
  TBuf<TPosition::VECCALC> controlb, relayb, countb;
  pipe.InitBuffer(rawb, MC_TILE * DIM);
  pipe.InitBuffer(halfb, MC_TILE * DIM * 2);
  pipe.InitBuffer(floatb, MC_TILE * DIM * 4);
  pipe.InitBuffer(qrawb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qworkb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(qintb, ROWS * DIM * 4);
  pipe.InitBuffer(qhalfb, ROWS * DIM * 2);
  pipe.InitBuffer(qbytesb, ROWS * DIM);
  pipe.InitBuffer(metab, 2 * DIM * 4);
  pipe.InitBuffer(statsb, 256 * 4);
  pipe.InitBuffer(workb, MAX_GROUP * DIM * 4);
  pipe.InitBuffer(controlb, CONTROL_BYTES);
  pipe.InitBuffer(relayb, QUERY_RELAY_HEADER);
  pipe.InitBuffer(countb, 16 * sizeof(float));
  TBuf<TPosition::VECCALC> traceb;
  const uint32_t trace_core = GetBlockIdx() / GetTaskRation();
  auto trace = InitStageTrace<Optimizations>(pipe, traceb, trace_core, 1);
  auto raw = rawb.Get<int8_t>(), qbytes = qbytesb.Get<int8_t>();
  auto halfkv = halfb.Get<half>(), qhalf = qhalfb.Get<half>();
  auto tile_float = floatb.Get<float>(), qraw = qrawb.Get<float>(), q = qb.Get<float>();
  auto qwork = qworkb.Get<float>(), qstats = statsb.Get<float>(), work = workb.Get<float>();
  auto meta = metab.Get<float>(), counts = countb.Get<float>();
  auto qint = qintb.Get<int32_t>();
  auto control_local = controlb.Get<int64_t>(), relay_local = relayb.Get<int64_t>();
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
  DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE,
                          DcciDst::CACHELINE_OUT>(og);
  const uint32_t core = GetBlockIdx() / GetTaskRation(), group = heads / kvheads;
  const auto bridge = scratch + core * CORE_BYTES;
  gqh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QH_OFF));
  gkh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + KH_OFF));
  gqi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + Q8_OFF));
  control_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge));
  for (uint32_t job = core; job < batch * kvheads * splits; job += GetBlockNum()) {
    const int64_t job_start = StageBegin<Optimizations>();
    const uint32_t seq = job / (kvheads * splits), head = job % kvheads, sp = job / kvheads % splits;
    const int32_t requested = lg.GetValue(seq);
    uint32_t error = requested < 0 || uint64_t(requested) > uint64_t(max_pages) * MC_TILE ? 1 : 0;
    const uint32_t length = error ? 0 : requested, tiles = (length + MC_TILE - 1) / MC_TILE;
    const uint32_t begin = tiles * sp / splits, end = tiles * (sp + 1) / splits;
    Duplicate(qhalf.ReinterpretCast<uint16_t>(), uint16_t(0), ROWS * DIM);
    Duplicate(qbytes.ReinterpretCast<uint16_t>(), uint16_t(0), ROWS * DIM / 2);
    Duplicate(qstats, 0.0f, 256);
    Duplicate(counts, 0.0f, 16);
    pipe_barrier(PIPE_ALL);
    DataCopy(qhalf, qg[(uint64_t(seq) * heads + head * group) * DIM], group * DIM);
    pipe_barrier(PIPE_ALL);
    Cast(qraw, qhalf, RoundMode::CAST_NONE, group * DIM);
    DataCopy(gqh, qhalf, ROWS * DIM);
    DataCopy(gqi, qbytes, ROWS * DIM);
    pipe_barrier(PIPE_ALL);
    uint32_t quant_tiles = 0, rejected_tiles = 0, half_tiles = 0;
    uint32_t query_certificates = 0, query_single_tiles = 0, query_pair_tiles = 0;
    float maximum_query_error = 0.0f, maximum_query_bound = 0.0f;
    bool half_query_written = false;
    StageRecord<Optimizations>(trace, 0, job_start);
    for (uint32_t tile = begin; tile < end; ++tile) {
      if (tile > begin) StageWait<Optimizations, 1, 1>(trace);
      const int64_t query_start = StageBegin<Optimizations>();
      const auto prepared = PrepareMixedQuery<Optimizations>(seq, head, tile, length, max_pages, kvheads,
        blocks, arena_bytes, group, int8_qk, query_nmse, paired, routes, bt, fg, og, sk, sv, ki,
        gkh, gqi, gqh, control_i, control_local, meta, q, qraw, tile_float, qwork, qint,
        qhalf, qbytes, qstats, work, halfkv, raw, error, quant_tiles, rejected_tiles, half_tiles,
        maximum_query_error, maximum_query_bound, query_certificates, query_single_tiles,
        query_pair_tiles, half_query_written, false);
      const int64_t query_end = StageRecord<Optimizations>(trace, 10, query_start);
      StageEvent<Optimizations>(trace, job == core, tile - begin, 0, query_start);
      StageEvent<Optimizations>(trace, job == core, tile - begin, 1, query_end);
      const int64_t relay_start = StageBegin<Optimizations>();
      const auto relay = scratch + QUERY_RELAY_OFF +
        (core * 2 + (tile - begin) % 2) * QUERY_RELAY_BYTES;
      relay_header.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(relay));
      relay_float.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(relay));
      if constexpr (!(Optimizations & OPT_DIRECT_V_SCALE)) {
        if (!prepared.error && prepared.format == 1)
          DataCopy(relay_float[QUERY_RELAY_VALUE / sizeof(float)], meta[DIM], DIM);
      }
      if (tile + 1 == end) {
        counts.SetValue(0, float(static_cast<int32_t>(quant_tiles)));
        counts.SetValue(1, float(static_cast<int32_t>(rejected_tiles)));
        counts.SetValue(2, float(static_cast<int32_t>(half_tiles)));
        counts.SetValue(3, maximum_query_error);
        counts.SetValue(8, maximum_query_bound);
        counts.SetValue(10, float(static_cast<int32_t>(query_certificates)));
        counts.SetValue(12, float(static_cast<int32_t>(query_single_tiles)));
        counts.SetValue(14, float(static_cast<int32_t>(query_pair_tiles)));
        pipe_barrier(PIPE_ALL);
        DataCopy(relay_float[QUERY_RELAY_DIAG / sizeof(float)], counts, 16);
      }
      Duplicate(relay_local.ReinterpretCast<int32_t>(), int32_t(0), QUERY_RELAY_HEADER / sizeof(int32_t));
      pipe_barrier(PIPE_ALL);
      if (prepared.mode == 1) {
        // Only the two scale vectors are consumed by RestorePair. Relay them
        // inside the header instead of transferring the 1 KiB working stats.
        Adds(relay_local.ReinterpretCast<float>()[QUERY_RELAY_HIGH / sizeof(float)], qstats[32], 0.0f, 8);
        Adds(relay_local.ReinterpretCast<float>()[QUERY_RELAY_LOW / sizeof(float)], qstats[160], 0.0f, 8);
        pipe_barrier(PIPE_ALL);
      }
      relay_local.SetValue(0, int64_t(prepared.offset));
      relay_local.SetValue(1, int64_t(prepared.mode));
      relay_local.SetValue(2, int64_t(prepared.format));
      relay_local.SetValue(3, int64_t(prepared.valid));
      relay_local.SetValue(4, int64_t(prepared.error));
      relay_local.SetValue(5, int64_t(prepared.query_single));
      if constexpr (Optimizations & OPT_DIRECT_V_SCALE)
        relay_local.SetValue(6, int64_t(prepared.scale_index));
      pipe_barrier(PIPE_ALL);
      DataCopy(relay_header, relay_local, QUERY_RELAY_HEADER / sizeof(int64_t));
      pipe_barrier(PIPE_ALL);
      CrossCoreSetFlag<2, PIPE_MTE3>(0);
      const int64_t relay_end = StageRecord<Optimizations>(trace, 2, relay_start);
      StageEvent<Optimizations>(trace, job == core, tile - begin, 2, relay_end);
      if (tile > begin) {
        if constexpr (Optimizations & OPT_DEEP_Q) {
          // Q_tile is now ready even if PV_{tile-2} is still in flight.
          // Consume its completion before acknowledging P_{tile-1}, so the
          // two AIVs cannot accidentally publish two P acknowledgements for
          // the same Cube wait. Relay tile-2 was consumed before QK_{tile-1}.
          if (tile > begin + 1) StageWait<Optimizations, 3, 7>(trace);
        }
        // AIV0 publishes the other half of P-ready after encoding page i-1.
        CrossCoreSetFlag<2, PIPE_MTE3>(2);
        if constexpr (!(Optimizations & OPT_DEEP_Q)) StageWait<Optimizations, 3, 7>(trace);
      }
    }
    if (begin < end) {
      StageWait<Optimizations, 1, 1>(trace);
      if constexpr (Optimizations & OPT_DEEP_Q) {
        if (end - begin > 1) StageWait<Optimizations, 3, 7>(trace);
      }
      CrossCoreSetFlag<2, PIPE_MTE3>(2);
      StageWait<Optimizations, 3, 7>(trace);
    }
  }
  FlushStageTrace<Optimizations>(trace, scratch, core, 1);
}

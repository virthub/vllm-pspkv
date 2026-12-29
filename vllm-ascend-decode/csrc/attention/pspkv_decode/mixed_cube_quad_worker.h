// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Four-page full attention keeps each page's scale/precision independent. The
// first 2 MiB retain the old sticky diagnostics and two query-relay slots.
constexpr uint32_t QUAD_PAGES = 4;
constexpr uint32_t QUAD_TOKENS = QUAD_PAGES * MC_TILE;
#include "mixed_cube_p_l1.h"
constexpr uint32_t QUAD_CORE_BASE = 2 * 1024 * 1024;
constexpr uint32_t QUAD_CORE_BYTES = 384 * 1024;
constexpr uint32_t QUAD_SCRATCH_BYTES = 10 * 1024 * 1024;
constexpr uint32_t QUAD_QH = 64;
constexpr uint32_t QUAD_QI = QUAD_QH + QUAD_PAGES * ROWS * DIM * 2;
constexpr uint32_t QUAD_KH = QUAD_QI + QUAD_PAGES * ROWS * DIM;
constexpr uint32_t QUAD_VH = QUAD_KH + QUAD_PAGES * MC_TILE * DIM * 2;
constexpr uint32_t QUAD_P = QUAD_VH + QUAD_PAGES * MC_TILE * DIM * 2;
// Quad is selected only for GQA <= 2: at most sixteen INT8 operand rows.
constexpr uint32_t QUAD_S = QUAD_P + ROWS * QUAD_TOKENS;
constexpr uint32_t QUAD_O = QUAD_S + QUAD_PAGES * ROWS * MC_TILE * 4;
constexpr uint32_t QUAD_QH_ODD = QUAD_O + QUAD_PAGES * ROWS * DIM * 4;
constexpr uint32_t QUAD_QI_ODD = QUAD_QH_ODD + QUAD_QI - QUAD_QH;
constexpr uint32_t QUAD_RELAY_DIAG = QUAD_PAGES * QUERY_RELAY_HEADER;
constexpr uint32_t QUAD_COMMAND_OFF = QUAD_RELAY_DIAG + 64;
static_assert(QUAD_COMMAND_OFF + 64 <= QUERY_RELAY_BYTES, "Compact command must fit relay slot");
constexpr uint32_t QUAD_COUNTER_OFF = STAGE_TRACE_END;
constexpr uint32_t QUAD_COUNTER_STRIDE = 64;
// GQA <= 2 uses at most eight joined QK rows (GQA=1 rectangular
// fallback) or sixteen compact diagonal rows (GQA=2 exchange export).
// Two 16 KiB score banks fit the existing 32 KiB score allocation.
constexpr uint32_t QUAD_SCORE_BANK_BYTES = 16 * 1024;
constexpr uint32_t QUAD_RELAY_SLOTS = 4;
constexpr uint32_t QUAD_AUX_OFF = QUAD_CORE_BASE + CORES * QUAD_CORE_BYTES;
constexpr uint32_t QUAD_P_BANK_BYTES = ROWS * QUAD_TOKENS;
constexpr uint32_t QUAD_P_AUX_OFF = QUAD_AUX_OFF + CORES * QUAD_RELAY_SLOTS * QUERY_RELAY_BYTES;
static_assert(QUAD_P_AUX_OFF + CORES * QUAD_P_BANK_BYTES <= QUAD_SCRATCH_BYTES,
              "P bank ring exceeds existing Quad scratch");
static_assert(2 * QUAD_SCORE_BANK_BYTES <= QUAD_O - QUAD_S, "Score banks overlap PV output");
static_assert(QUAD_AUX_OFF + CORES * QUAD_RELAY_SLOTS * QUERY_RELAY_BYTES <= QUAD_SCRATCH_BYTES,
              "Score pipeline relay ring exceeds Quad scratch");
static_assert(QUAD_O + QUAD_PAGES * ROWS * DIM * 4 <= QUAD_CORE_BYTES, "Quad bridge too small");
static_assert(QUAD_QI_ODD + QUAD_KH - QUAD_QI <= QUAD_CORE_BYTES, "Query banks exceed Quad bridge");
static_assert(QUAD_CORE_BASE + CORES * QUAD_CORE_BYTES <= QUAD_SCRATCH_BYTES, "Quad scratch too small");
static_assert(QUAD_RELAY_DIAG + 64 <= QUERY_RELAY_BYTES, "Quad relays must fit existing slots");
static_assert(QUAD_COUNTER_OFF + CORES * QUAD_COUNTER_STRIDE <= QUAD_CORE_BASE, "Counter overlap");

#include "mixed_cube_quad_timing.h"

struct QuadJob {
  uint32_t seq, head, split, length, begin, end, width, count, error;
};

template <uint64_t Optimizations>
__aicore__ inline GM_ADDR QuadRelay(GM_ADDR scratch, uint32_t core, uint32_t index) {
  if constexpr (Optimizations & OPT_QUAD_SCORE2)
    return scratch + QUAD_AUX_OFF + (core * QUAD_RELAY_SLOTS + index % QUAD_RELAY_SLOTS) * QUERY_RELAY_BYTES;
  return scratch + QUERY_RELAY_OFF + (core * 2 + index % 2) * QUERY_RELAY_BYTES;
}

template <uint64_t Optimizations>
__aicore__ inline void QuadPublishQuery(uint32_t index, bool score_ready) {
  if constexpr (Optimizations & OPT_QUAD_SCORE2) {
    if (index & 1) {
      if (score_ready) CrossCoreSetFlag<2, PIPE_FIX>(5);
      else CrossCoreSetFlag<2, PIPE_MTE3>(4);
      return;
    }
  }
  if (score_ready) CrossCoreSetFlag<2, PIPE_FIX>(1);
  else CrossCoreSetFlag<2, PIPE_MTE3>(0);
}

template <uint64_t Optimizations>
__aicore__ inline int64_t QuadWaitQuery(QuadTrace<Optimizations>& trace, uint32_t index,
                                      bool score_ready, uint32_t stage) {
  if constexpr (Optimizations & OPT_QUAD_SCORE2) {
    if (index & 1) {
      if (score_ready) return trace.template Wait<5>(stage);
      return trace.template Wait<4>(stage);
    }
  }
  if (score_ready) return trace.template Wait<1>(stage);
  return trace.template Wait<0>(stage);
}

template <uint64_t Optimizations>
__aicore__ inline void QuadPublishProbability(uint32_t index, bool query_actor) {
  if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
    if (index & 1) CrossCoreSetFlag<2, PIPE_MTE3>(6);
    else CrossCoreSetFlag<2, PIPE_MTE3>(2);
    // Both actors release each output generation exactly once. AIV0
    // releases after GM readback; AIV1 has consumed the preceding PV ack.
    if (query_actor) CrossCoreSetFlag<2, PIPE_MTE3>(8);
  } else CrossCoreSetFlag<2, PIPE_MTE3>(2);
}

template <uint64_t Optimizations>
__aicore__ inline int64_t QuadWaitProbability(QuadTrace<Optimizations>& trace, uint32_t index) {
  int64_t result;
  if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
    if (index & 1) result = trace.template Wait<6>(2);
    else result = trace.template Wait<2>(2);
    result = trace.template Wait<8>(14);
  } else result = trace.template Wait<2>(2);
  return result;
}

__aicore__ inline QuadJob QuadGeometry(uint32_t job, int32_t requested, uint32_t heads,
    uint32_t kvheads, uint32_t splits, uint32_t max_pages) {
  QuadJob r;
  r.seq = job / (kvheads * splits);
  r.head = job % kvheads;
  r.split = job / kvheads % splits;
  r.error = requested < 0 || uint64_t(requested) > uint64_t(max_pages) * MC_TILE ? 1 : 0;
  r.length = r.error ? 0 : uint32_t(requested);
  const uint32_t tiles = (r.length + MC_TILE - 1) / MC_TILE;
  r.begin = tiles * r.split / splits;
  r.end = tiles * (r.split + 1) / splits;
  r.width = QUAD_PAGES;
  r.count = (r.end - r.begin + r.width - 1) / r.width;
  return r;
}

__aicore__ inline uint32_t QuadPages(const QuadJob& r, uint32_t group_index) {
  const uint32_t left = r.end - (r.begin + group_index * r.width);
  return left < r.width ? left : r.width;
}

template <typename T>
__aicore__ inline void QuadLoadKey(LocalTensor<T> l0, LocalTensor<T> l1, uint32_t page, bool joined, uint32_t count, uint32_t l1_tokens = QUAD_TOKENS) {
  constexpr uint32_t C0 = 32 / sizeof(T);
  const uint32_t tokens = joined ? count * MC_TILE : MC_TILE;
  if constexpr (std::is_same_v<T, int8_t>) {
    if (joined && count == QUAD_PAGES) {
      LoadData(l0, l1, LoadData2dParams(0, QUAD_TOKENS * DIM / 512, 1, 0, 0, false, 0));
      return;
    }
  }
  // FP16 uses one page; a short joined INT8 group retains a 512-token
  // stride in L1 but is compact in the 64 KiB L0B destination.
  for (uint32_t kk = 0; kk < DIM / C0; ++kk) {
    LoadData(l0[kk * tokens * C0], l1[(kk * l1_tokens + page * MC_TILE) * C0],
             LoadData2dParams(0, tokens / 16, 1, 0, 0, false, 0));
    pipe_barrier(PIPE_MTE1);
  }
}

template <typename T, bool BatchTranspose = false>
__aicore__ inline void QuadLoadValue(LocalTensor<T> l0, LocalTensor<T> l1, uint32_t page, bool joined, uint32_t count, uint32_t l1_tokens = QUAD_TOKENS) {
  constexpr uint32_t C0 = 32 / sizeof(T);
  const uint32_t tokens = joined ? count * MC_TILE : MC_TILE;
  const uint32_t start = joined ? 0 : page * MC_TILE * C0;
  if constexpr (std::is_same_v<T, int8_t>) {
    LoadData2dTransposeParams transpose;
    if constexpr (BatchTranspose) {
      // Token blocks become repeats; the four channel blocks become
      // calls. Both layouts were checked against CPU INT32 matmul.
      transpose.repeatTimes = tokens / C0;
      transpose.srcStride = 1;
      transpose.dstGap = DIM * C0 / 512 - 1;
      transpose.dstFracGap = 0;
      for (uint32_t d = 0; d < DIM / C0; ++d) {
        LoadDataWithTranspose(l0[d * C0 * C0], l1[start + d * l1_tokens * C0], transpose);
        pipe_barrier(PIPE_MTE1);
      }
      return;
    }
    transpose.repeatTimes = DIM / C0;
    transpose.srcStride = l1_tokens / C0;
    transpose.dstGap = 1;
    transpose.dstFracGap = 0;
    for (uint32_t kk = 0; kk < tokens / C0; ++kk) {
      LoadDataWithTranspose(l0[kk * DIM * C0], l1[start + kk * C0 * C0], transpose);
      pipe_barrier(PIPE_MTE1);
    }
  } else {
    for (uint32_t kk = 0; kk < tokens / C0; ++kk) {
      LoadData(l0[kk * DIM * C0], l1[start + kk * 256],
               LoadData2dParams(0, DIM / C0, l1_tokens / C0, 0, 0, true, 0));
      pipe_barrier(PIPE_MTE1);
    }
  }
}

template <typename T>
__aicore__ inline void QuadKeyDma(GlobalTensor<T>& source, LocalTensor<T> l1, uint32_t page, uint32_t l1_tokens = QUAD_TOKENS) {
  constexpr uint32_t C0 = 32 / sizeof(T);
  DataCopy(l1[page * MC_TILE * C0], source,
           Nd2NzParams(1, MC_TILE, DIM, 0, DIM, l1_tokens, 1, 0));
}

template <bool PackedValue>
__aicore__ inline void QuadInt8ValueDma(GM_ADDR values, uint64_t offset, LocalTensor<int8_t> l1,
    uint32_t page, uint32_t l1_tokens = QUAD_TOKENS) {
  GlobalTensor<int8_t> source;
  source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values + offset));
  if constexpr (PackedValue) {
    // Each page contributes consecutive B2 blocks even when the physical
    // pages have arbitrary offsets. The L1 bank follows logical page order.
    DataCopy(l1[page * MC_TILE * DIM], source, DataCopyParams(1, MC_TILE * DIM / 32, 0, 0));
  } else {
    QuadKeyDma(source, l1, page, l1_tokens);
  }
}

__aicore__ inline void QuadPrefetchKeys(const QuadJob& r, uint32_t index,
    uint32_t max_pages, uint32_t kvheads, uint32_t blocks, uint64_t arena_bytes,
    GlobalTensor<int32_t> bt, GlobalTensor<int32_t> fg, GlobalTensor<int64_t> og,
    GM_ADDR keys, LocalTensor<half> bank, CubePage* prefetched, bool* clean_p = nullptr, bool compact_bank = false, bool interleave_keys = false) {
  for (uint32_t p = 0; p < QuadPages(r, index); ++p) {
    prefetched[p] = ReadCubePage(bt, fg, og, r.seq, r.head, r.begin + index * r.width + p,
                                max_pages, kvheads, blocks, arena_bytes);
    if (prefetched[p].valid) {
      // Compact banks prefetch only INT8. FP16 is loaded page-wise later.
      if (compact_bank && prefetched[p].format != 1) continue;
      if (clean_p && prefetched[p].format != 1) *clean_p = false;
      if (prefetched[p].format == 1) {
        GlobalTensor<int8_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(keys + prefetched[p].offset));
        if (interleave_keys && QuadPages(r, index) == QUAD_PAGES) {
          // Split each page into eight 16-token matrices. The four
          // pages occupy consecutive 16-token blocks within a chunk.
          DataCopy(bank.ReinterpretCast<int8_t>()[p * 16 * 32], source,
            Nd2NzParams(MC_TILE / 16, 16, DIM, 16 * DIM, DIM, QUAD_TOKENS, 1, QUAD_PAGES * 16 * 32));
        } else QuadKeyDma(source, bank.ReinterpretCast<int8_t>(), p);
      } else {
        GlobalTensor<half> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keys + prefetched[p].offset));
        QuadKeyDma(source, bank, p);
      }
    }
  }
}

template <uint64_t Optimizations, uint32_t FixedGroup = 0>
__aicore__ inline void QuadCubeWorker(GM_ADDR keys, GM_ADDR values, GM_ADDR lengths,
    GM_ADDR scratch, uint32_t batch, uint32_t heads, uint32_t kvheads, uint32_t max_pages,
    uint32_t splits, bool int8_pv, bool inferred_pv, GM_ADDR routes, GM_ADDR tables,
    GM_ADDR formats, GM_ADDR offsets, uint32_t blocks, uint64_t arena_bytes) {
  static_assert(!(Optimizations & OPT_QUAD_P_RESIDENT) ||
                ((Optimizations & (OPT_QUAD_P_BRIDGE | OPT_QUAD_PREFETCH)) ==
                 (OPT_QUAD_P_BRIDGE | OPT_QUAD_PREFETCH)), "Resident P requires the compact prefetch path");
  TPipe pipe;
  static_assert(!(Optimizations & OPT_QUAD_RING) || (Optimizations & OPT_QUAD_BANKS), "Ring requires compact INT8 banks");
  static_assert(!(Optimizations & OPT_QUAD_BANKS) || !(Optimizations & OPT_QUAD_P_RESIDENT), "Independent A1 replaces borrowed resident storage");
  static_assert(!(Optimizations & OPT_QUAD_PIPELINE) || ((Optimizations & OPT_QUAD_BANKS) && (Optimizations & OPT_GROUP_EVENTS)), "Pipeline requires independent A1 and explicit events");
  static_assert(!(Optimizations & OPT_QUAD_SCORE2) ||
                ((Optimizations & (OPT_QUAD_EXCHANGE | OPT_QUAD_RESTORE)) ==
                 (OPT_QUAD_EXCHANGE | OPT_QUAD_RESTORE)), "Score banks require compact diagonal QK exports");
  static_assert(!(Optimizations & OPT_QUAD_Q_BANKS) || (Optimizations & OPT_QUAD_SCORE2),
                "Query banks require parity-specific score acknowledgements");
  static_assert(!(Optimizations & OPT_QUAD_PREFETCH_VALUE) ||
                ((Optimizations & (OPT_QUAD_RING | OPT_QUAD_PREFETCH)) ==
                 (OPT_QUAD_RING | OPT_QUAD_PREFETCH)), "Lookahead V needs independent L1 banks");
  constexpr bool compact_banks = (Optimizations & OPT_QUAD_BANKS) != 0;
  constexpr bool packed_value = (Optimizations & OPT_QUAD_PACKED_VALUE) != 0;
  static_assert(!(Optimizations & OPT_QUAD_P_KEEP) ||
                (compact_banks && (Optimizations & OPT_QUAD_P_BRIDGE)),
                "Persistent P zeros require dedicated A1 and compact P operands");
  static_assert(!(Optimizations & OPT_QUAD_P_MULTI) || (Optimizations & OPT_QUAD_P_BRIDGE),
                "Batched P DMA requires compact P operands");
  static_assert(!(Optimizations & OPT_QUAD_P_STATIC) ||
                (compact_banks && (Optimizations & OPT_QUAD_P_BRIDGE) && !(Optimizations & OPT_QUAD_P_KEEP)),
                "Static P zeros require isolated joined/serial A1 buffers");
  constexpr uint32_t bank_slots = (Optimizations & OPT_QUAD_RING) ? 3 : 2;
  TBuf<TPosition::A1> ab, pab, serial_pab;
  TBuf<TPosition::B1> kb0, kb1, kb2, vb0, vb1, vb2;
  TBuf<TPosition::A2> a2b;
  TBuf<TPosition::B2> b2b;
  TBuf<TPosition::CO1> cb;
  // Four double-width banks occupy the complete 512 KiB L1. In the
  // prefetch variant, A1 borrows an already-consumed key bank instead.
  if constexpr (compact_banks) {
    pipe.InitBuffer(ab, ROWS * QUAD_TOKENS);
    pipe.InitBuffer(pab, ROWS * QUAD_TOKENS);
    if constexpr (Optimizations & OPT_QUAD_P_STATIC) pipe.InitBuffer(serial_pab, ROWS * QUAD_TOKENS);
  } else if constexpr (!(Optimizations & OPT_QUAD_PREFETCH)) pipe.InitBuffer(ab, ROWS * QUAD_TOKENS);
  constexpr uint32_t bank_bytes = QUAD_TOKENS * DIM * (compact_banks ? 1 : 2);
  pipe.InitBuffer(kb0, bank_bytes);
  pipe.InitBuffer(kb1, bank_bytes);
  pipe.InitBuffer(vb0, bank_bytes);
  if constexpr (Optimizations & OPT_QUAD_PREFETCH) pipe.InitBuffer(vb1, bank_bytes);
  if constexpr (Optimizations & OPT_QUAD_RING) {
    pipe.InitBuffer(kb2, bank_bytes);
    pipe.InitBuffer(vb2, bank_bytes);
  }
  static_assert(!compact_banks || (2 * bank_slots * bank_bytes +
    (2 + ((Optimizations & OPT_QUAD_P_STATIC) ? 1 : 0)) * ROWS * QUAD_TOKENS <= 512 * 1024), "L1 capacity exceeded");
  pipe.InitBuffer(a2b, ROWS * QUAD_TOKENS * 2);
  pipe.InitBuffer(b2b, 64 * 1024);  // L0B holds 512x128 INT8, or one FP16 page.
  pipe.InitBuffer(cb, ROWS * QUAD_TOKENS * 4);
  auto a2 = a2b.Get<half>(), b2 = b2b.Get<half>();
  auto c = cb.Get<float>();
  if constexpr (Optimizations & OPT_QUAD_P_STATIC) {
    // Only joined INT8 operands use pab. Serial INT8/FP16 use serial_pab,
    // so these off-diagonal zeros stay valid for the entire kernel launch.
    Fill(pab.Get<uint16_t>(),
         InitConstValueParams<uint16_t>(1, ROWS * QUAD_TOKENS / 32, 0, uint16_t(0)));
    pipe_barrier(PIPE_MTE2);
  }
  GlobalTensor<int32_t> lg, bt, fg, scores_i, output_i;
  GlobalTensor<int64_t> og, control;
  GlobalTensor<half> qh, ph, kh, vh;
  GlobalTensor<int8_t> qi, pi, ki;
  GlobalTensor<float> scores, output;
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  bt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables));
  fg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(formats));
  og.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets));
  control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes));
  // This launch-wide invalidation also protects mutable lengths, formats
  // and page tables during replay; compact commands only replace per-group
  // header invalidations, never this coherence boundary.
  DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(control);
  const uint32_t core = GetBlockIdx(), group = FixedGroup ? FixedGroup : heads / kvheads;
  QuadTrace<Optimizations> trace;
  trace.Init(scratch, core, 2);
  // The strided QK export is verified for four rows/page (GQA=2).
  // GQA=1 retains the original layout and export.
  const bool exchange_keys = (Optimizations & OPT_QUAD_EXCHANGE) && group == 2;
  const bool compact_keys = compact_banks || exchange_keys;
  const uint32_t score_page_rows = (Optimizations & OPT_QUAD_SCORE2) ? 2 * group : ROWS;
  auto bridge = scratch + QUAD_CORE_BASE + core * QUAD_CORE_BYTES;
  qh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QUAD_QH));
  qi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + QUAD_QI));
  ph.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QUAD_P));
  pi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + QUAD_P));
  scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + QUAD_S));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + QUAD_O));
  scores_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + QUAD_S));
  output_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + QUAD_O));
  GlobalTensor<int32_t> counters;
  counters.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch + QUAD_COUNTER_OFF + core * QUAD_COUNTER_STRIDE));
  uint32_t qk_joined = 0, pv_joined = 0, qk_serial = 0, pv_serial = 0, groups = 0, pages = 0;
  struct Pending {
    uint32_t count = 0, mode[QUAD_PAGES] = {}, valid[QUAD_PAGES] = {};
    uint64_t offset[QUAD_PAGES] = {};
    bool value_prefetched[QUAD_PAGES] = {};
  };
  // INT8 K occupies only the lower 64 KiB of a 128 KiB bank. The
  // resident specialization reserves separate Q and P areas in its upper
  // half. FP16 key replacement or serial PV invalidates preserved P zeros.
  bool clean_p[2] = {false, false};
  bool dedicated_p_clean = false;
  constexpr uint32_t RESIDENT_Q = QUAD_TOKENS * DIM;
  constexpr uint32_t RESIDENT_P = RESIDENT_Q + ROWS * DIM * 2;
  for (uint32_t job = core; job < batch * kvheads * splits; job += GetBlockNum()) {
    const int64_t init_begin = QuadClock<Optimizations>();
    const auto r = QuadGeometry(job, lg.GetValue(job / (kvheads * splits)), heads, kvheads, splits, max_pages);
    CubePage prefetched[bank_slots][QUAD_PAGES];
    Pending pending[2];
    if (r.count)
      QuadPrefetchKeys(r, 0, max_pages, kvheads, blocks, arena_bytes, bt, fg, og, keys, kb0.Get<half>(), prefetched[0],
        (Optimizations & OPT_QUAD_P_RESIDENT) ? &clean_p[0] : nullptr, compact_banks, exchange_keys);
    if constexpr (Optimizations & OPT_QUAD_RING) {
      if (r.count > 1) QuadPrefetchKeys(r, 1, max_pages, kvheads, blocks, arena_bytes, bt, fg, og, keys, kb1.Get<half>(), prefetched[1], nullptr, true, exchange_keys);
    }
    trace.End(12, init_begin);
    for (uint32_t step = 0; step < 2 * r.count; ++step) {
      const bool query_stage = step == 0 || ((step & 1) && step + 1 < 2 * r.count);
      const uint32_t index = query_stage ? (step + 1) / 2 : (step & 1) ? r.count - 1 : step / 2 - 1;
      const uint32_t slot = index % bank_slots;
      auto& page_prefetch = prefetched[slot];
      auto key_l1 = slot == 0 ? kb0.Get<half>() : kb1.Get<half>();
      auto value_l1 = vb0.Get<half>();
      if constexpr (Optimizations & OPT_QUAD_PREFETCH) { if (slot == 1) value_l1 = vb1.Get<half>(); }
      if constexpr (Optimizations & OPT_QUAD_RING) {
        if (slot == 2) { key_l1 = kb2.Get<half>(); value_l1 = vb2.Get<half>(); }
      }
      if constexpr (!(Optimizations & OPT_QUAD_PREFETCH)) value_l1 = vb0.Get<half>();
      LocalTensor<half> a1;
      uint32_t a1_bank = 0;
      if constexpr (compact_banks) {
        a1 = query_stage ? ab.Get<half>() : pab.Get<half>();
      } else if constexpr (Optimizations & OPT_QUAD_PREFETCH) {
        if (index & 1) value_l1 = vb1.Get<half>();
        const uint32_t last_query = index + 1 < r.count ? index + 1 : index;
        a1_bank = query_stage ? ((index ^ 1) & 1) : (last_query & 1);
        a1 = a1_bank ? kb1.Get<half>() : kb0.Get<half>();
      } else a1 = ab.Get<half>();
      if constexpr (Optimizations & OPT_QUAD_P_RESIDENT)
        a1 = a1[(query_stage ? RESIDENT_Q : RESIDENT_P) / sizeof(half)];
      auto& command = pending[index & 1];
      if (query_stage) {
        if constexpr (Optimizations & OPT_QUAD_PREFETCH_VALUE) {
          if (inferred_pv) {
            // The page table supplies the INT8 V address before Q is ready.
            // Enqueue these reads during Q preparation into this group's L1 bank.
            for (uint32_t p = 0; p < QuadPages(r, index); ++p) {
              if (page_prefetch[p].valid && page_prefetch[p].format == 1)
                QuadInt8ValueDma<packed_value>(values, page_prefetch[p].offset,
                                               value_l1.ReinterpretCast<int8_t>(), p);
            }
          }
        }
        trace.Event(job == core, index, 0, QuadClock<Optimizations>());
        const int64_t qk_begin = QuadWaitQuery<Optimizations>(trace, index, false, 1);
        trace.Event(job == core, index, 1, qk_begin);
        if constexpr (Optimizations & OPT_QUAD_Q_BANKS) {
          qh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + ((index & 1) ? QUAD_QH_ODD : QUAD_QH)));
          qi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + ((index & 1) ? QUAD_QI_ODD : QUAD_QI)));
        }
        if constexpr (Optimizations & OPT_QUAD_SCORE2) {
          auto bank = bridge + QUAD_S + (index & 1) * QUAD_SCORE_BANK_BYTES;
          scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bank));
          scores_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bank));
        }
        command.count = QuadPages(r, index);
        ++groups;
        pages += command.count;
        uint64_t mode_lo = 0, mode_hi = 0;
        if constexpr (Optimizations & OPT_QUAD_COMMAND) {
          auto relay = QuadRelay<Optimizations>(scratch, core, index) + QUAD_COMMAND_OFF;
          control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(relay));
          DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(control);
          mode_lo = uint64_t(control.GetValue(4));
          mode_hi = uint64_t(control.GetValue(5));
        }
        for (uint32_t p = 0; p < command.count; ++p) {
          const uint32_t tile = r.begin + index * r.width + p;
          if constexpr (Optimizations & OPT_QUAD_COMMAND) {
            command.offset[p] = uint64_t(control.GetValue(p));
            command.mode[p] = uint32_t((p < 2 ? mode_lo : mode_hi) >> ((p & 1) * 32));
          } else if constexpr (Optimizations & OPT_GROUP_RELAY) {
            auto relay = QuadRelay<Optimizations>(scratch, core, index) + p * QUERY_RELAY_HEADER;
            control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(relay));
            // The two relay slots are reused inside each launch. Q-ready
            // publishes the header; invalidate its Scalar cache line before
            // reading. AIV1 cannot recycle it until this QK has completed.
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(control);
            command.mode[p] = uint32_t(control.GetValue(1));
            command.offset[p] = uint64_t(control.GetValue(0));
          } else {
            control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes +
              ((uint64_t(r.seq) * kvheads + r.head) * max_pages + tile) * CONTROL_BYTES));
            command.mode[p] = uint32_t(control.GetValue(0));
            command.offset[p] = uint64_t(control.GetValue(1));
          }
          command.valid[p] = r.length - tile * MC_TILE < MC_TILE ? r.length - tile * MC_TILE : MC_TILE;
          if (!compact_keys && command.mode[p] >= 2) {
            if constexpr (Optimizations & OPT_QUAD_P_RESIDENT) clean_p[index & 1] = false;
            kh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + QUAD_KH + p * MC_TILE * DIM * 2));
            QuadKeyDma(kh, key_l1, p);
          }
        }
        bool joined = !(Optimizations & OPT_GROUP_SERIAL) && command.count >= 2;
        for (uint32_t p = 0; p < command.count; ++p) joined &= command.mode[p] == 1;
        bool staged_key = false;
        for (uint32_t p = 0; p < command.count; ++p)
          staged_key |= command.mode[p] >= 2 || command.valid[p] < MC_TILE;
        if (joined) ++qk_joined; else ++qk_serial;
        for (uint32_t p = 0; p < (joined ? 1 : command.count); ++p) {
          // The previous product finishes reading L0A/L0B at M_MTE1
          // below. MTE1_MTE2 protects the reused A1 bank; MTE2_MTE1
          // finishes its new DMA, and FIX_M protects reused L0C.
          // Retain the per-LoadData MTE1 fences that fixed the R1 hazard.
          if constexpr (Optimizations & OPT_GROUP_EVENTS) {
            // A rejected Q replaces prefetched INT8 K with staged FP16.
            // That mixed-width bank transition still needs the full drain.
            if (staged_key || !joined) pipe_barrier(PIPE_ALL);
          } else pipe_barrier(PIPE_ALL);
          const bool integer = command.mode[p] == 1;
          const uint32_t rows = group * (integer ? 2 : 1), n = joined ? command.count * MC_TILE : MC_TILE;
          const uint32_t key_stride = compact_keys && !joined ? MC_TILE : QUAD_TOKENS;
          const uint32_t key_page = compact_keys && !joined ? 0 : p;
          if (compact_keys) {
            if (!joined) {
              // A serial FP16/staged page may overwrite other prefetched
              // INT8 slots. Reload every serial page with compact stride.
              if (integer) {
                GlobalTensor<int8_t> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(keys + command.offset[p]));
                QuadKeyDma(source, key_l1.ReinterpretCast<int8_t>(), 0, MC_TILE);
              } else {
                GlobalTensor<half> source;
                source.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(command.mode[p] == 0 ? keys + command.offset[p]
                  : bridge + QUAD_KH + p * MC_TILE * DIM * 2));
                QuadKeyDma(source, key_l1, 0, MC_TILE);
              }
            }
          }
          if (integer) {
            DataCopy(a1.ReinterpretCast<int8_t>(), qi[p * 2 * group * DIM],
              Nd2NzParams(1, rows * (joined ? command.count : 1), DIM, 0, DIM, ROWS, 1, 0));
            CubeFence<HardEvent::MTE2_MTE1>();
            if constexpr (Optimizations & OPT_QUAD_RING) {
              if (p == 0 && index + 2 < r.count) {
                const uint32_t ahead_slot = (index + 2) % bank_slots;
                auto ahead = ahead_slot == 0 ? kb0.Get<half>() : ahead_slot == 1 ? kb1.Get<half>() : kb2.Get<half>();
                QuadPrefetchKeys(r, index + 2, max_pages, kvheads, blocks, arena_bytes,
                  bt, fg, og, keys, ahead, prefetched[ahead_slot], nullptr, true, exchange_keys);
              }
            }
            LoadData(a2.ReinterpretCast<int8_t>(), a1.ReinterpretCast<int8_t>(), LoadData2dParams(0, DIM / 32, 1, 0, 0, false, 0));
            QuadLoadKey(b2.ReinterpretCast<int8_t>(), key_l1.ReinterpretCast<int8_t>(), key_page, joined, command.count, key_stride);
            CubeFence<HardEvent::MTE1_M>();
            CubeFence<HardEvent::FIX_M>();
            Mmad(c.ReinterpretCast<int32_t>(), a2.ReinterpretCast<int8_t>(), b2.ReinterpretCast<int8_t>(),
                 MmadParams(ROWS, n, DIM, 0, false, true));
            CubeFence<HardEvent::M_FIX>();
            if (exchange_keys && joined && command.count == QUAD_PAGES) {
              // Four useful page diagonals become eight 64-column
              // matrices. All pitches are representable in V220.
              FixpipeParamsV220 params(QUAD_PAGES * 16, rows, ROWS + rows, QUAD_PAGES * 16, false);
              params.ndNum = MC_TILE / 16;
              params.srcNdStride = QUAD_PAGES * 16 * ROWS * sizeof(int32_t) / 1024;
              params.dstNdStride = rows * QUAD_PAGES * 16;
              Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(scores_i, c.ReinterpretCast<int32_t>(), params);
            } else if ((Optimizations & OPT_GROUP_COMPACT_QK) && joined) {
              // Publish one rectangular result. AIV reads only its active
              // diagonal page blocks using strided DMA; extra columns stay
              // inside the existing score bridge.
              Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(scores_i,
                c.ReinterpretCast<int32_t>(), FixpipeParamsV220(n, command.count * rows, ROWS, n, false));
            } else {
              for (uint32_t z = 0; z < (joined ? command.count : 1); ++z)
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(scores_i[(joined && (Optimizations & OPT_QUAD_RESTORE) ? z * rows : (joined ? z : p) * score_page_rows) * MC_TILE],
                  c.ReinterpretCast<int32_t>()[z * MC_TILE * ROWS + z * rows * 16],
                  FixpipeParamsV220(MC_TILE, rows, ROWS, MC_TILE, false));
            }
          } else {
            DataCopy(a1, qh[p * group * DIM], Nd2NzParams(1, rows * (joined ? command.count : 1), DIM, 0, DIM, ROWS, 1, 0));
            CubeFence<HardEvent::MTE2_MTE1>();
            if constexpr (Optimizations & OPT_QUAD_RING) {
              if (p == 0 && index + 2 < r.count) {
                const uint32_t ahead_slot = (index + 2) % bank_slots;
                auto ahead = ahead_slot == 0 ? kb0.Get<half>() : ahead_slot == 1 ? kb1.Get<half>() : kb2.Get<half>();
                QuadPrefetchKeys(r, index + 2, max_pages, kvheads, blocks, arena_bytes,
                  bt, fg, og, keys, ahead, prefetched[ahead_slot], nullptr, true, exchange_keys);
              }
            }
            LoadData(a2, a1, LoadData2dParams(0, DIM / 16, 1, 0, 0, false, 0));
            QuadLoadKey(b2, key_l1, key_page, joined, command.count, key_stride);
            CubeFence<HardEvent::MTE1_M>();
            CubeFence<HardEvent::FIX_M>();
            Mmad(c, a2, b2, MmadParams(ROWS, n, DIM, 0, false, true));
            CubeFence<HardEvent::M_FIX>();
            if ((Optimizations & OPT_GROUP_COMPACT_QK) && joined) {
              Fixpipe<float, float, CFG_ROW_MAJOR>(scores, c,
                FixpipeParamsV220(n, command.count * rows, ROWS, n, false));
            } else {
              Fixpipe<float, float, CFG_ROW_MAJOR>(scores[p * score_page_rows * MC_TILE], c,
                FixpipeParamsV220(MC_TILE, rows, ROWS, MC_TILE, false));
              if (joined)
                Fixpipe<float, float, CFG_ROW_MAJOR>(scores[ROWS * MC_TILE], c[MC_TILE * ROWS + rows * 16],
                  FixpipeParamsV220(MC_TILE, rows, ROWS, MC_TILE, false));
            }
          }
          CubeFence<HardEvent::MTE1_MTE2>();
          CubeFence<HardEvent::M_MTE1>();
        }
        QuadPublishQuery<Optimizations>(index, true);
        CubeFence<HardEvent::MTE1_MTE2>();
        for (uint32_t p = 0; p < command.count; ++p) {
          command.value_prefetched[p] = false;
          if (!(Optimizations & OPT_QUAD_PREFETCH) || !page_prefetch[p].valid) continue;
          if (page_prefetch[p].format == 1 && inferred_pv) {
            if (!(Optimizations & OPT_QUAD_PREFETCH_VALUE) || command.offset[p] != page_prefetch[p].offset)
              QuadInt8ValueDma<packed_value>(values, command.offset[p], value_l1.ReinterpretCast<int8_t>(), p);
            command.value_prefetched[p] = true;
          } else if (!compact_banks && command.mode[p] == 0 && command.valid[p] == MC_TILE) {
            vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values + command.offset[p]));
            QuadKeyDma(vh, value_l1, p);
            command.value_prefetched[p] = true;
          }
        }
        if (!(Optimizations & OPT_QUAD_RING) && index + 1 < r.count) {
          auto next = (index & 1) ? kb0.Get<half>() : kb1.Get<half>();
          QuadPrefetchKeys(r, index + 1, max_pages, kvheads, blocks, arena_bytes,
                            bt, fg, og, keys, next, prefetched[(index + 1) % bank_slots],
                            (Optimizations & OPT_QUAD_P_RESIDENT) ? &clean_p[(index + 1) & 1] : nullptr, compact_banks, exchange_keys);
        }
        trace.EndSample(job == core, index, 0, 10, qk_begin);
        continue;
      }
      trace.Event(job == core, index, 2, QuadClock<Optimizations>());
      const int64_t pv_begin = QuadWaitProbability<Optimizations>(trace, index);
      trace.Event(job == core, index, 3, pv_begin);
      if constexpr (Optimizations & OPT_QUAD_P_PIPE) {
        auto bank = (index & 1) ? scratch + QUAD_P_AUX_OFF + core * QUAD_P_BANK_BYTES : bridge + QUAD_P;
        ph.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bank));
        pi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bank));
      }
      bool integer[QUAD_PAGES] = {};
      for (uint32_t p = 0; p < command.count; ++p) {
        integer[p] = int8_pv && (command.mode[p] == 1 || command.mode[p] == 2);
        if (integer[p] && !inferred_pv) {
          const uint32_t tile = r.begin + index * r.width + p;
          control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes +
            ((uint64_t(r.seq) * kvheads + r.head) * max_pages + tile) * CONTROL_BYTES));
          DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(control);
          integer[p] = control.GetValue(2) == 1;
        }
        if (!compact_banks && !command.value_prefetched[p]) {
          if (integer[p]) {
            QuadInt8ValueDma<packed_value>(values, command.offset[p], value_l1.ReinterpretCast<int8_t>(), p);
          } else {
            vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
              command.mode[p] == 0 && command.valid[p] == MC_TILE ? values + command.offset[p]
              : bridge + QUAD_VH + p * MC_TILE * DIM * 2));
            QuadKeyDma(vh, value_l1, p);
          }
        }
      }
      bool joined = !(Optimizations & OPT_GROUP_SERIAL) && command.count >= 2;
      for (uint32_t p = 0; p < command.count; ++p) joined &= integer[p];
      bool staged_value = false;
      for (uint32_t p = 0; p < command.count; ++p)
        staged_value |= !integer[p] && (command.mode[p] != 0 || command.valid[p] < MC_TILE);
      if (joined) ++pv_joined; else ++pv_serial;
      if constexpr (Optimizations & OPT_QUAD_P_STATIC) {
        if (!joined) a1 = serial_pab.Get<half>();
      }
      if constexpr (Optimizations & OPT_QUAD_P_KEEP) {
        // Serial INT8 and FP16 share this A1 buffer. Conservatively clear
        // on every serial path before a later joined INT8 group reuses it.
        if (!joined) dedicated_p_clean = false;
      }
      for (uint32_t p = 0; p < (joined ? 1 : command.count); ++p) {
        if constexpr (Optimizations & OPT_GROUP_EVENTS) {
          if (staged_value || !joined) pipe_barrier(PIPE_ALL);
        } else pipe_barrier(PIPE_ALL);
        const uint32_t rows = group * (integer[p] ? 2 : 1), k = joined ? command.count * MC_TILE : MC_TILE;
        const uint32_t value_stride = compact_banks && !joined ? MC_TILE : QUAD_TOKENS;
        const uint32_t value_page = compact_banks && !joined ? 0 : p;
        if constexpr (compact_banks) {
          // Joined INT8 values were prefetched at their QK stage. Mixed
          // groups reload one page at a time, including untouched INT8.
          if (!joined) {
            if (integer[p]) {
              QuadInt8ValueDma<packed_value>(values, command.offset[p], value_l1.ReinterpretCast<int8_t>(),
                                            0, MC_TILE);
            } else {
              GlobalTensor<half> source;
              source.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(command.mode[p] == 0 && command.valid[p] == MC_TILE
                ? values + command.offset[p] : bridge + QUAD_VH + p * MC_TILE * DIM * 2));
              QuadKeyDma(source, value_l1, 0, MC_TILE);
            }
          } else {
            for (uint32_t z = 0; z < command.count; ++z) {
              if (!command.value_prefetched[z]) {
                QuadInt8ValueDma<packed_value>(values, command.offset[z], value_l1.ReinterpretCast<int8_t>(), z);
              }
            }
          }
        }
        if (integer[p]) {
          if constexpr (Optimizations & OPT_QUAD_P_BRIDGE) {
            if (joined) {
              bool temporary_clean = (Optimizations & OPT_QUAD_P_STATIC) != 0;
              bool& preserved = (Optimizations & OPT_QUAD_P_KEEP) ? dedicated_p_clean :
                (Optimizations & OPT_QUAD_P_RESIDENT) ? clean_p[a1_bank] : temporary_clean;
              QuadLoadCompactP<(Optimizations & OPT_QUAD_P_MULTI) != 0,
                (Optimizations & (OPT_QUAD_P_KEEP | OPT_QUAD_P_RESIDENT | OPT_QUAD_P_STATIC)) != 0>(
                  a1.ReinterpretCast<int8_t>(), pi, rows, command.count, preserved);
            } else {
              if constexpr (Optimizations & OPT_QUAD_P_RESIDENT) clean_p[a1_bank] = false;
              DataCopy(a1.ReinterpretCast<int8_t>(), pi[p * 2 * group * MC_TILE],
                Nd2NzParams(1, rows, MC_TILE, 0, MC_TILE, ROWS, 1, 0));
            }
          } else {
            DataCopy(a1.ReinterpretCast<int8_t>(), pi[p * 2 * group * QUAD_TOKENS + p * MC_TILE],
              Nd2NzParams(1, rows * (joined ? command.count : 1), k, 0, QUAD_TOKENS, ROWS, 1, 0));
          }
          CubeFence<HardEvent::MTE2_MTE1>();
          LoadData(a2.ReinterpretCast<int8_t>(), a1.ReinterpretCast<int8_t>(), LoadData2dParams(0, k / 32, 1, 0, 0, false, 0));
          if constexpr (packed_value) {
            constexpr uint32_t fractal_elements = ROWS * VALUE_TOKEN_BLOCK;
            LoadData(b2.ReinterpretCast<int8_t>(), value_l1.ReinterpretCast<int8_t>()[value_page * MC_TILE * DIM],
                     LoadData2dParams(0, k * DIM / fractal_elements, 1, 0, 0, false, 0));
          } else {
            QuadLoadValue<int8_t, (Optimizations & OPT_QUAD_V_BATCH) != 0>(b2.ReinterpretCast<int8_t>(),
              value_l1.ReinterpretCast<int8_t>(), value_page, joined, command.count, value_stride);
          }
          CubeFence<HardEvent::MTE1_M>();
          CubeFence<HardEvent::FIX_M>();
          Mmad(c.ReinterpretCast<int32_t>(), a2.ReinterpretCast<int8_t>(), b2.ReinterpretCast<int8_t>(),
            MmadParams(ROWS, DIM, k, 0, false, true));
          CubeFence<HardEvent::M_FIX>();
          if constexpr (Optimizations & OPT_GROUP_COMPACT_PV) {
            // Joined PV rows are already adjacent in L0C. Publish them with
            // one FIX command, without a padded gap between the pages.
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(output_i[joined ? 0 : p * ROWS * DIM],
              c.ReinterpretCast<int32_t>(), FixpipeParamsV220(DIM, rows * (joined ? command.count : 1), ROWS, DIM, false));
          } else {
            for (uint32_t z = 0; z < (joined ? command.count : 1); ++z)
              Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(output_i[(joined ? z : p) * ROWS * DIM],
                c.ReinterpretCast<int32_t>()[z * rows * 16], FixpipeParamsV220(DIM, rows, ROWS, DIM, false));
          }
        } else {
          if constexpr (Optimizations & OPT_QUAD_P_BRIDGE) {
            if constexpr (Optimizations & OPT_QUAD_P_RESIDENT) clean_p[a1_bank] = false;
            DataCopy(a1, ph[p * group * MC_TILE], Nd2NzParams(1, rows, MC_TILE, 0, MC_TILE, ROWS, 1, 0));
          } else {
            DataCopy(a1, ph[p * group * QUAD_TOKENS + p * MC_TILE],
              Nd2NzParams(1, rows * (joined ? command.count : 1), k, 0, QUAD_TOKENS, ROWS, 1, 0));
          }
          CubeFence<HardEvent::MTE2_MTE1>();
          LoadData(a2, a1, LoadData2dParams(0, k / 16, 1, 0, 0, false, 0));
          QuadLoadValue(b2, value_l1, value_page, joined, command.count, value_stride);
          CubeFence<HardEvent::MTE1_M>();
          CubeFence<HardEvent::FIX_M>();
          Mmad(c, a2, b2, MmadParams(ROWS, DIM, k, 0, false, true));
          CubeFence<HardEvent::M_FIX>();
          if constexpr (Optimizations & OPT_GROUP_COMPACT_PV) {
            Fixpipe<float, float, CFG_ROW_MAJOR>(output[joined ? 0 : p * ROWS * DIM], c,
              FixpipeParamsV220(DIM, rows * (joined ? command.count : 1), ROWS, DIM, false));
          } else {
            Fixpipe<float, float, CFG_ROW_MAJOR>(output[p * ROWS * DIM], c,
              FixpipeParamsV220(DIM, rows, ROWS, DIM, false));
            if (joined)
              Fixpipe<float, float, CFG_ROW_MAJOR>(output[ROWS * DIM], c[rows * 16],
                FixpipeParamsV220(DIM, rows, ROWS, DIM, false));
          }
        }
        CubeFence<HardEvent::MTE1_MTE2>();
        CubeFence<HardEvent::M_MTE1>();
      }
      CrossCoreSetFlag<2, PIPE_FIX>(3);
      // FIX->M still protects L0C reuse, and the FIX publication above
      // protects AIV's GM read. With independent A1, next-stage MTE2
      // touches disjoint Q/P/K/V buffers and need not drain PV FIX.
      if (!(Optimizations & OPT_QUAD_PIPELINE) || !joined) CubeFence<HardEvent::FIX_MTE2>();
      trace.EndSample(job == core, index, 1, 11, pv_begin);
    }
  }
  for (uint32_t i = 0; i < 16; ++i) counters.SetValue(i, 0);
  counters.SetValue(0, int32_t(qk_joined));
  counters.SetValue(1, int32_t(pv_joined));
  counters.SetValue(2, int32_t(qk_serial));
  counters.SetValue(3, int32_t(pv_serial));
  counters.SetValue(4, int32_t(groups));
  counters.SetValue(5, int32_t(pages));
  DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(counters);
  trace.Finish();
}

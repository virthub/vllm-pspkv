// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Grouped full attention keeps each page's scale/precision independent. The
// first 2 MiB retain the old sticky diagnostics and two query-relay slots.
constexpr uint32_t GROUP_TOKENS = 2 * MC_TILE;
constexpr uint32_t GROUP_CORE_BASE = 2 * 1024 * 1024;
constexpr uint32_t GROUP_CORE_BYTES = 192 * 1024;
constexpr uint32_t GROUP_SCRATCH_BYTES = 6 * 1024 * 1024;
constexpr uint32_t GROUP_QH = 64;
constexpr uint32_t GROUP_QI = GROUP_QH + 2 * ROWS * DIM * 2;
constexpr uint32_t GROUP_KH = GROUP_QI + 2 * ROWS * DIM;
constexpr uint32_t GROUP_VH = GROUP_KH + 2 * MC_TILE * DIM * 2;
constexpr uint32_t GROUP_P = GROUP_VH + 2 * MC_TILE * DIM * 2;
constexpr uint32_t GROUP_S = GROUP_P + ROWS * GROUP_TOKENS * 2;
constexpr uint32_t GROUP_O = GROUP_S + 2 * ROWS * MC_TILE * 4;
constexpr uint32_t GROUP_RELAY_DIAG = 2 * QUERY_RELAY_HEADER;
constexpr uint32_t GROUP_COUNTER_OFF = STAGE_TRACE_END;
constexpr uint32_t GROUP_COUNTER_STRIDE = 64;
static_assert(GROUP_O + 2 * ROWS * DIM * 4 <= GROUP_CORE_BYTES, "Grouped bridge too small");
static_assert(GROUP_CORE_BASE + CORES * GROUP_CORE_BYTES <= GROUP_SCRATCH_BYTES, "Grouped scratch too small");
static_assert(GROUP_RELAY_DIAG + 64 <= QUERY_RELAY_BYTES, "Grouped relays must fit existing slots");
static_assert(GROUP_COUNTER_OFF + CORES * GROUP_COUNTER_STRIDE <= GROUP_CORE_BASE, "Counter overlap");

struct GroupJob {
  uint32_t seq, head, split, length, begin, end, width, count, error;
};

__aicore__ inline GroupJob GroupGeometry(uint32_t job, int32_t requested, uint32_t heads,
    uint32_t kvheads, uint32_t splits, uint32_t max_pages) {
  GroupJob r;
  r.seq = job / (kvheads * splits);
  r.head = job % kvheads;
  r.split = job / kvheads % splits;
  r.error = requested < 0 || uint64_t(requested) > uint64_t(max_pages) * MC_TILE ? 1 : 0;
  r.length = r.error ? 0 : uint32_t(requested);
  const uint32_t tiles = (r.length + MC_TILE - 1) / MC_TILE;
  r.begin = tiles * r.split / splits;
  r.end = tiles * (r.split + 1) / splits;
  r.width = heads / kvheads <= ROWS / 4 ? 2 : 1;
  r.count = (r.end - r.begin + r.width - 1) / r.width;
  return r;
}

__aicore__ inline uint32_t GroupPages(const GroupJob& r, uint32_t group_index) {
  const uint32_t left = r.end - (r.begin + group_index * r.width);
  return left < r.width ? left : r.width;
}

template <typename T>
__aicore__ inline void GroupLoadKey(LocalTensor<T> l0, LocalTensor<T> l1, uint32_t page, bool joined) {
  constexpr uint32_t C0 = 32 / sizeof(T);
  if (joined) {
    LoadData(l0, l1, LoadData2dParams(0, GROUP_TOKENS * DIM * sizeof(T) / 512, 1, 0, 0, false, 0));
  } else {
    for (uint32_t kk = 0; kk < DIM / C0; ++kk) {
      LoadData(l0[kk * MC_TILE * C0], l1[(kk * GROUP_TOKENS + page * MC_TILE) * C0],
               LoadData2dParams(0, MC_TILE / 16, 1, 0, 0, false, 0));
      pipe_barrier(PIPE_MTE1);
    }
  }
}

template <typename T>
__aicore__ inline void GroupLoadValue(LocalTensor<T> l0, LocalTensor<T> l1, uint32_t page, bool joined) {
  constexpr uint32_t C0 = 32 / sizeof(T);
  const uint32_t tokens = joined ? GROUP_TOKENS : MC_TILE;
  const uint32_t start = joined ? 0 : page * MC_TILE * C0;
  if constexpr (std::is_same_v<T, int8_t>) {
    LoadData2dTransposeParams transpose;
    transpose.repeatTimes = DIM / C0;
    transpose.srcStride = GROUP_TOKENS / C0;
    transpose.dstGap = 1;
    transpose.dstFracGap = 0;
    for (uint32_t kk = 0; kk < tokens / C0; ++kk) {
      LoadDataWithTranspose(l0[kk * DIM * C0], l1[start + kk * C0 * C0], transpose);
      pipe_barrier(PIPE_MTE1);
    }
  } else {
    for (uint32_t kk = 0; kk < tokens / C0; ++kk) {
      LoadData(l0[kk * DIM * C0], l1[start + kk * 256],
               LoadData2dParams(0, DIM / C0, GROUP_TOKENS / C0, 0, 0, true, 0));
      pipe_barrier(PIPE_MTE1);
    }
  }
}

template <typename T>
__aicore__ inline void GroupKeyDma(GlobalTensor<T>& source, LocalTensor<T> l1, uint32_t page) {
  constexpr uint32_t C0 = 32 / sizeof(T);
  DataCopy(l1[page * MC_TILE * C0], source,
           Nd2NzParams(1, MC_TILE, DIM, 0, DIM, GROUP_TOKENS, 1, 0));
}

__aicore__ inline void GroupPrefetchKeys(const GroupJob& r, uint32_t index,
    uint32_t max_pages, uint32_t kvheads, uint32_t blocks, uint64_t arena_bytes,
    GlobalTensor<int32_t> bt, GlobalTensor<int32_t> fg, GlobalTensor<int64_t> og,
    GM_ADDR keys, LocalTensor<half> bank, CubePage* prefetched) {
  for (uint32_t p = 0; p < GroupPages(r, index); ++p) {
    prefetched[p] = ReadCubePage(bt, fg, og, r.seq, r.head, r.begin + index * r.width + p,
                                max_pages, kvheads, blocks, arena_bytes);
    if (prefetched[p].valid) {
      if (prefetched[p].format == 1) {
        GlobalTensor<int8_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(keys + prefetched[p].offset));
        GroupKeyDma(source, bank.ReinterpretCast<int8_t>(), p);
      } else {
        GlobalTensor<half> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keys + prefetched[p].offset));
        GroupKeyDma(source, bank, p);
      }
    }
  }
}

template <uint32_t Optimizations>
__aicore__ inline void GroupCubeWorker(GM_ADDR keys, GM_ADDR values, GM_ADDR lengths,
    GM_ADDR scratch, uint32_t batch, uint32_t heads, uint32_t kvheads, uint32_t max_pages,
    uint32_t splits, bool int8_pv, bool inferred_pv, GM_ADDR routes, GM_ADDR tables,
    GM_ADDR formats, GM_ADDR offsets, uint32_t blocks, uint64_t arena_bytes) {
  TPipe pipe;
  TBuf<TPosition::A1> ab;
  TBuf<TPosition::B1> kb0, kb1, vb0, vb1;
  TBuf<TPosition::A2> a2b;
  TBuf<TPosition::B2> b2b;
  TBuf<TPosition::CO1> cb;
  pipe.InitBuffer(ab, ROWS * GROUP_TOKENS * 2);
  pipe.InitBuffer(kb0, GROUP_TOKENS * DIM * 2);
  pipe.InitBuffer(kb1, GROUP_TOKENS * DIM * 2);
  pipe.InitBuffer(vb0, GROUP_TOKENS * DIM * 2);
  pipe.InitBuffer(vb1, GROUP_TOKENS * DIM * 2);
  pipe.InitBuffer(a2b, ROWS * GROUP_TOKENS * 2);
  pipe.InitBuffer(b2b, GROUP_TOKENS * DIM * 2);
  pipe.InitBuffer(cb, ROWS * GROUP_TOKENS * 4);
  auto a1 = ab.Get<half>(), a2 = a2b.Get<half>(), b2 = b2b.Get<half>();
  auto c = cb.Get<float>();
  GlobalTensor<int32_t> lg, bt, fg, scores_i, output_i;
  GlobalTensor<int64_t> og, control;
  GlobalTensor<half> qh, ph, kh, vh;
  GlobalTensor<int8_t> qi, pi, ki, vi;
  GlobalTensor<float> scores, output;
  lg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths));
  bt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables));
  fg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(formats));
  og.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets));
  control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes));
  DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(control);
  const uint32_t core = GetBlockIdx(), group = heads / kvheads;
  auto bridge = scratch + GROUP_CORE_BASE + core * GROUP_CORE_BYTES;
  qh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + GROUP_QH));
  qi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + GROUP_QI));
  ph.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + GROUP_P));
  pi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(bridge + GROUP_P));
  scores.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + GROUP_S));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bridge + GROUP_O));
  scores_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + GROUP_S));
  output_i.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bridge + GROUP_O));
  GlobalTensor<int32_t> counters;
  counters.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch + GROUP_COUNTER_OFF + core * GROUP_COUNTER_STRIDE));
  uint32_t qk_joined = 0, pv_joined = 0, qk_serial = 0, pv_serial = 0, groups = 0, pages = 0;
  struct Pending {
    uint32_t count = 0, mode[2] = {}, valid[2] = {};
    uint64_t offset[2] = {};
    bool value_prefetched[2] = {};
  };
  for (uint32_t job = core; job < batch * kvheads * splits; job += GetBlockNum()) {
    const auto r = GroupGeometry(job, lg.GetValue(job / (kvheads * splits)), heads, kvheads, splits, max_pages);
    CubePage prefetched[2];
    Pending pending[2];
    if (r.count)
      GroupPrefetchKeys(r, 0, max_pages, kvheads, blocks, arena_bytes, bt, fg, og, keys, kb0.Get<half>(), prefetched);
    for (uint32_t step = 0; step < 2 * r.count; ++step) {
      const bool query_stage = step == 0 || ((step & 1) && step + 1 < 2 * r.count);
      const uint32_t index = query_stage ? (step + 1) / 2 : (step & 1) ? r.count - 1 : step / 2 - 1;
      auto key_l1 = (index & 1) ? kb1.Get<half>() : kb0.Get<half>();
      auto value_l1 = (index & 1) ? vb1.Get<half>() : vb0.Get<half>();
      auto& command = pending[index & 1];
      if (query_stage) {
        CrossCoreWaitFlag<2, PIPE_MTE2>(0);
        command.count = GroupPages(r, index);
        ++groups;
        pages += command.count;
        for (uint32_t p = 0; p < command.count; ++p) {
          const uint32_t tile = r.begin + index * r.width + p;
          if constexpr (Optimizations & OPT_GROUP_RELAY) {
            const uint64_t relay = QUERY_RELAY_OFF + (core * 2 + index % 2) * QUERY_RELAY_BYTES +
                                   p * QUERY_RELAY_HEADER;
            control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(scratch + relay));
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
          if (command.mode[p] >= 2) {
            kh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bridge + GROUP_KH + p * MC_TILE * DIM * 2));
            GroupKeyDma(kh, key_l1, p);
          }
        }
        const bool first_int8 = command.mode[0] == 1;
        const bool joined = !(Optimizations & OPT_GROUP_SERIAL) && command.count == 2 &&
                            first_int8 == (command.mode[1] == 1);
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
          const uint32_t rows = group * (integer ? 2 : 1), n = joined ? GROUP_TOKENS : MC_TILE;
          if (integer) {
            DataCopy(a1.ReinterpretCast<int8_t>(), qi[p * 2 * group * DIM],
              Nd2NzParams(1, rows * (joined ? 2 : 1), DIM, 0, DIM, ROWS, 1, 0));
            CubeFence<HardEvent::MTE2_MTE1>();
            LoadData(a2.ReinterpretCast<int8_t>(), a1.ReinterpretCast<int8_t>(), LoadData2dParams(0, DIM / 32, 1, 0, 0, false, 0));
            GroupLoadKey(b2.ReinterpretCast<int8_t>(), key_l1.ReinterpretCast<int8_t>(), p, joined);
            CubeFence<HardEvent::MTE1_M>();
            CubeFence<HardEvent::FIX_M>();
            Mmad(c.ReinterpretCast<int32_t>(), a2.ReinterpretCast<int8_t>(), b2.ReinterpretCast<int8_t>(),
                 MmadParams(ROWS, n, DIM, 0, false, true));
            CubeFence<HardEvent::M_FIX>();
            if ((Optimizations & OPT_GROUP_COMPACT_QK) && joined) {
              // Publish one rectangular result. AIV reads only its two
              // diagonal page blocks using strided DMA; extra columns stay
              // inside the existing score bridge.
              Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(scores_i,
                c.ReinterpretCast<int32_t>(), FixpipeParamsV220(GROUP_TOKENS, 2 * rows, ROWS, GROUP_TOKENS, false));
            } else {
              Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(scores_i[p * ROWS * MC_TILE],
                c.ReinterpretCast<int32_t>(), FixpipeParamsV220(MC_TILE, rows, ROWS, MC_TILE, false));
              if (joined)
                Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(scores_i[ROWS * MC_TILE],
                  c.ReinterpretCast<int32_t>()[MC_TILE * ROWS + rows * 16], FixpipeParamsV220(MC_TILE, rows, ROWS, MC_TILE, false));
            }
          } else {
            DataCopy(a1, qh[p * group * DIM], Nd2NzParams(1, rows * (joined ? 2 : 1), DIM, 0, DIM, ROWS, 1, 0));
            CubeFence<HardEvent::MTE2_MTE1>();
            LoadData(a2, a1, LoadData2dParams(0, DIM / 16, 1, 0, 0, false, 0));
            GroupLoadKey(b2, key_l1, p, joined);
            CubeFence<HardEvent::MTE1_M>();
            CubeFence<HardEvent::FIX_M>();
            Mmad(c, a2, b2, MmadParams(ROWS, n, DIM, 0, false, true));
            CubeFence<HardEvent::M_FIX>();
            if ((Optimizations & OPT_GROUP_COMPACT_QK) && joined) {
              Fixpipe<float, float, CFG_ROW_MAJOR>(scores, c,
                FixpipeParamsV220(GROUP_TOKENS, 2 * rows, ROWS, GROUP_TOKENS, false));
            } else {
              Fixpipe<float, float, CFG_ROW_MAJOR>(scores[p * ROWS * MC_TILE], c,
                FixpipeParamsV220(MC_TILE, rows, ROWS, MC_TILE, false));
              if (joined)
                Fixpipe<float, float, CFG_ROW_MAJOR>(scores[ROWS * MC_TILE], c[MC_TILE * ROWS + rows * 16],
                  FixpipeParamsV220(MC_TILE, rows, ROWS, MC_TILE, false));
            }
          }
          CubeFence<HardEvent::MTE1_MTE2>();
          CubeFence<HardEvent::M_MTE1>();
        }
        CrossCoreSetFlag<2, PIPE_FIX>(1);
        CubeFence<HardEvent::MTE1_MTE2>();
        for (uint32_t p = 0; p < command.count; ++p) {
          command.value_prefetched[p] = false;
          if (!prefetched[p].valid) continue;
          if (prefetched[p].format == 1 && inferred_pv) {
            vi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values + command.offset[p]));
            GroupKeyDma(vi, value_l1.ReinterpretCast<int8_t>(), p);
            command.value_prefetched[p] = true;
          } else if (command.mode[p] == 0 && command.valid[p] == MC_TILE) {
            vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(values + command.offset[p]));
            GroupKeyDma(vh, value_l1, p);
            command.value_prefetched[p] = true;
          }
        }
        if (index + 1 < r.count) {
          auto next = (index & 1) ? kb0.Get<half>() : kb1.Get<half>();
          GroupPrefetchKeys(r, index + 1, max_pages, kvheads, blocks, arena_bytes,
                            bt, fg, og, keys, next, prefetched);
        }
        continue;
      }
      CrossCoreWaitFlag<2, PIPE_MTE2>(2);
      bool integer[2] = {};
      for (uint32_t p = 0; p < command.count; ++p) {
        integer[p] = int8_pv && (command.mode[p] == 1 || command.mode[p] == 2);
        if (integer[p] && !inferred_pv) {
          const uint32_t tile = r.begin + index * r.width + p;
          control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes +
            ((uint64_t(r.seq) * kvheads + r.head) * max_pages + tile) * CONTROL_BYTES));
          DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(control);
          integer[p] = control.GetValue(2) == 1;
        }
        if (!command.value_prefetched[p]) {
          if (integer[p]) {
            vi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values + command.offset[p]));
            GroupKeyDma(vi, value_l1.ReinterpretCast<int8_t>(), p);
          } else {
            vh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(
              command.mode[p] == 0 && command.valid[p] == MC_TILE ? values + command.offset[p]
              : bridge + GROUP_VH + p * MC_TILE * DIM * 2));
            GroupKeyDma(vh, value_l1, p);
          }
        }
      }
      const bool joined = !(Optimizations & OPT_GROUP_SERIAL) && command.count == 2 && integer[0] == integer[1];
      bool staged_value = false;
      for (uint32_t p = 0; p < command.count; ++p)
        staged_value |= !integer[p] && (command.mode[p] != 0 || command.valid[p] < MC_TILE);
      if (joined) ++pv_joined; else ++pv_serial;
      for (uint32_t p = 0; p < (joined ? 1 : command.count); ++p) {
        if constexpr (Optimizations & OPT_GROUP_EVENTS) {
          if (staged_value || !joined) pipe_barrier(PIPE_ALL);
        } else pipe_barrier(PIPE_ALL);
        const uint32_t rows = group * (integer[p] ? 2 : 1), k = joined ? GROUP_TOKENS : MC_TILE;
        if (integer[p]) {
          DataCopy(a1.ReinterpretCast<int8_t>(), pi[p * 2 * group * GROUP_TOKENS + p * MC_TILE],
            Nd2NzParams(1, rows * (joined ? 2 : 1), k, 0, GROUP_TOKENS, ROWS, 1, 0));
          CubeFence<HardEvent::MTE2_MTE1>();
          LoadData(a2.ReinterpretCast<int8_t>(), a1.ReinterpretCast<int8_t>(), LoadData2dParams(0, k / 32, 1, 0, 0, false, 0));
          GroupLoadValue(b2.ReinterpretCast<int8_t>(), value_l1.ReinterpretCast<int8_t>(), p, joined);
          CubeFence<HardEvent::MTE1_M>();
          CubeFence<HardEvent::FIX_M>();
          Mmad(c.ReinterpretCast<int32_t>(), a2.ReinterpretCast<int8_t>(), b2.ReinterpretCast<int8_t>(),
            MmadParams(ROWS, DIM, k, 0, false, true));
          CubeFence<HardEvent::M_FIX>();
          if constexpr (Optimizations & OPT_GROUP_COMPACT_PV) {
            // Joined PV rows are already adjacent in L0C. Publish them with
            // one FIX command, without a padded gap between the two pages.
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(output_i[joined ? 0 : p * ROWS * DIM],
              c.ReinterpretCast<int32_t>(), FixpipeParamsV220(DIM, rows * (joined ? 2 : 1), ROWS, DIM, false));
          } else {
            Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(output_i[p * ROWS * DIM],
              c.ReinterpretCast<int32_t>(), FixpipeParamsV220(DIM, rows, ROWS, DIM, false));
            if (joined)
              Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(output_i[ROWS * DIM],
                c.ReinterpretCast<int32_t>()[rows * 16], FixpipeParamsV220(DIM, rows, ROWS, DIM, false));
          }
        } else {
          DataCopy(a1, ph[p * group * GROUP_TOKENS + p * MC_TILE],
            Nd2NzParams(1, rows * (joined ? 2 : 1), k, 0, GROUP_TOKENS, ROWS, 1, 0));
          CubeFence<HardEvent::MTE2_MTE1>();
          LoadData(a2, a1, LoadData2dParams(0, k / 16, 1, 0, 0, false, 0));
          GroupLoadValue(b2, value_l1, p, joined);
          CubeFence<HardEvent::MTE1_M>();
          CubeFence<HardEvent::FIX_M>();
          Mmad(c, a2, b2, MmadParams(ROWS, DIM, k, 0, false, true));
          CubeFence<HardEvent::M_FIX>();
          if constexpr (Optimizations & OPT_GROUP_COMPACT_PV) {
            Fixpipe<float, float, CFG_ROW_MAJOR>(output[joined ? 0 : p * ROWS * DIM], c,
              FixpipeParamsV220(DIM, rows * (joined ? 2 : 1), ROWS, DIM, false));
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
      CubeFence<HardEvent::FIX_MTE2>();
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
}

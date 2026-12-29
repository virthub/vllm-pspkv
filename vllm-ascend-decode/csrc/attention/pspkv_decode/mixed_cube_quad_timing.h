// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Diagnostic-only Scalar timestamps. Unlike the old stage-isolation helper,
// this does not add PIPE_ALL at timing boundaries. Natural wait durations
// must be calibrated with mixed_cube_wait_probe.asc before interpretation.
constexpr int64_t QUAD_TRACE_MAGIC = 0x5053504b56545244LL;
constexpr uint32_t QUAD_TRACE_SAMPLE_GROUPS = 8;
constexpr uint32_t QUAD_TRACE_EVENT_BASE = 64;
constexpr uint32_t QUAD_TRACE_STAGE_BASE = 8;
constexpr uint32_t QUAD_TRACE_STAGE_STRIDE = 3;
constexpr uint32_t QUAD_TRACE_DETAIL_OFF = QUAD_COUNTER_OFF + CORES * QUAD_COUNTER_STRIDE;
constexpr uint32_t QUAD_TRACE_DETAILS = 3;
constexpr uint32_t QUAD_TRACE_DETAIL_WORDS = QUAD_TRACE_SAMPLE_GROUPS * QUAD_TRACE_DETAILS;
static_assert(QUAD_TRACE_DETAIL_OFF + CORES * 3 * QUAD_TRACE_DETAIL_WORDS * sizeof(int64_t) <= QUAD_CORE_BASE,
              "Quad detail records overlap the working area");
static_assert(QUAD_TRACE_STAGE_BASE + 16 * QUAD_TRACE_STAGE_STRIDE <= QUAD_TRACE_EVENT_BASE,
              "Quad trace stage counters overlap events");
static_assert(QUAD_TRACE_EVENT_BASE + QUAD_TRACE_SAMPLE_GROUPS * 4 <= STAGE_TRACE_WORDS,
              "Quad trace exceeds the existing scratch slots");

template <uint64_t Optimizations>
__aicore__ inline int64_t QuadClock() {
  if constexpr (Optimizations & OPT_STAGE_TRACE) return GetSystemCycle();
  return 0;
}

template <uint64_t Optimizations>
struct QuadTrace {
  GlobalTensor<int64_t> words;
  GlobalTensor<int64_t> details;
  static constexpr bool capture_details = (Optimizations & OPT_STAGE_TRACE) && (Optimizations & OPT_QUAD_Q_ROW_BOUNDS);

  __aicore__ inline void Init(GM_ADDR scratch, uint32_t core, uint32_t role) {
    if constexpr (Optimizations & OPT_STAGE_TRACE) {
      words.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
        scratch + STAGE_TRACE_OFF + (core * 3 + role) * STAGE_TRACE_BYTES));
      for (uint32_t i = 0; i < STAGE_TRACE_WORDS; ++i) words.SetValue(i, int64_t(0));
      words.SetValue(0, QUAD_TRACE_MAGIC);
      words.SetValue(1, int64_t(Optimizations));
      words.SetValue(2, int64_t(role));
      words.SetValue(3, int64_t(core));
      if constexpr (capture_details) {
        words.SetValue(6, int64_t(1));
        details.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
          scratch + QUAD_TRACE_DETAIL_OFF + (core * 3 + role) * QUAD_TRACE_DETAIL_WORDS * sizeof(int64_t)));
        for (uint32_t i = 0; i < QUAD_TRACE_DETAIL_WORDS; ++i) details.SetValue(i, int64_t(0));
      }
      words.SetValue(4, GetSystemCycle());
      const int64_t first = GetSystemCycle(), second = GetSystemCycle();
      Record(15, first, second);
    }
  }

  __aicore__ inline void Record(uint32_t stage, int64_t begin, int64_t end) {
    if constexpr (Optimizations & OPT_STAGE_TRACE) {
      const uint32_t offset = QUAD_TRACE_STAGE_BASE + stage * QUAD_TRACE_STAGE_STRIDE;
      const int64_t elapsed = end - begin;
      words.SetValue(offset, words.GetValue(offset) + 1);
      words.SetValue(offset + 1, words.GetValue(offset + 1) + elapsed);
      const int64_t previous = words.GetValue(offset + 2);
      words.SetValue(offset + 2, previous > elapsed ? previous : elapsed);
    }
  }

  __aicore__ inline void End(uint32_t stage, int64_t begin) {
    if constexpr (Optimizations & OPT_STAGE_TRACE) Record(stage, begin, GetSystemCycle());
  }

  __aicore__ inline void Event(bool first_job, uint32_t group, uint32_t event, int64_t tick) {
    if constexpr (Optimizations & OPT_STAGE_TRACE) {
      if (first_job && group < QUAD_TRACE_SAMPLE_GROUPS)
        words.SetValue(QUAD_TRACE_EVENT_BASE + group * 4 + event, tick);
    }
  }

  __aicore__ inline void Detail(bool first_job, uint32_t group, uint32_t event, int64_t tick) {
    if constexpr (capture_details) {
      if (first_job && group < QUAD_TRACE_SAMPLE_GROUPS)
        details.SetValue(group * QUAD_TRACE_DETAILS + event, tick);
    }
  }

  __aicore__ inline void EndSample(bool first_job, uint32_t group, uint32_t event, uint32_t stage, int64_t begin) {
    if constexpr (Optimizations & OPT_STAGE_TRACE) {
      const int64_t end = GetSystemCycle();
      Detail(first_job, group, event, end);
      Record(stage, begin, end);
    }
  }

  template <uint16_t Flag>
  __aicore__ inline int64_t Wait(uint32_t stage) {
    const int64_t begin = QuadClock<Optimizations>();
    CrossCoreWaitFlag<2, PIPE_MTE2>(Flag);
    if constexpr ((Optimizations & OPT_STAGE_TRACE) && (Optimizations & OPT_QUAD_TRACE_FENCE)) {
      // A separate calibration control, never the natural-timing preset.
      SetFlag<HardEvent::MTE2_S>(0);
      WaitFlag<HardEvent::MTE2_S>(0);
    }
    const int64_t end = QuadClock<Optimizations>();
    Record(stage, begin, end);
    return end;
  }

  __aicore__ inline void Finish() {
    if constexpr (Optimizations & OPT_STAGE_TRACE) {
      words.SetValue(5, GetSystemCycle());
      // Publish each actor's disjoint cached Scalar records only at exit.
      DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(words);
    }
  }
};

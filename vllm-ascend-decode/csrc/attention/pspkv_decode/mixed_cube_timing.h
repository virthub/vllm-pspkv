// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Diagnostic specialization only. Completion barriers perturb the pipeline;
// never report these stage-isolation kernels as uninstrumented performance.
constexpr uint32_t STAGE_TRACE_WORDS = 96, STAGE_TRACE_BYTES = STAGE_TRACE_WORDS * sizeof(int64_t);
constexpr uint32_t STAGE_TRACE_OFF = QUERY_RELAY_END;
constexpr uint32_t STAGE_TRACE_END = STAGE_TRACE_OFF + CORES * 3 * STAGE_TRACE_BYTES;
constexpr int64_t STAGE_TRACE_MAGIC = 0x5053504b56545243LL;
static_assert(STAGE_TRACE_END <= 2 * 1024 * 1024, "Stage counters must fit the existing scratch allocation");

template <uint32_t Optimizations>
__aicore__ inline LocalTensor<int64_t> InitStageTrace(TPipe& pipe,
    TBuf<TPosition::VECCALC>& buffer, uint32_t core, uint32_t role) {
  LocalTensor<int64_t> trace;
  if constexpr (Optimizations & OPT_STAGE_TRACE) {
    pipe.InitBuffer(buffer, STAGE_TRACE_BYTES);
    trace = buffer.Get<int64_t>();
    Duplicate(trace.ReinterpretCast<int32_t>(), int32_t(0), STAGE_TRACE_BYTES / sizeof(int32_t));
    pipe_barrier(PIPE_ALL);
    trace.SetValue(0, STAGE_TRACE_MAGIC);
    trace.SetValue(1, int64_t(Optimizations));
    trace.SetValue(2, int64_t(role));
    trace.SetValue(3, int64_t(core));
    trace.SetValue(4, GetSystemCycle());
    const int64_t first = GetSystemCycle(), second = GetSystemCycle();
    trace.SetValue(8 + 15 * 3, int64_t(1));
    trace.SetValue(9 + 15 * 3, second - first);
    trace.SetValue(10 + 15 * 3, second - first);
  }
  return trace;
}

template <uint32_t Optimizations>
__aicore__ inline int64_t StageBegin() {
  if constexpr (Optimizations & OPT_STAGE_TRACE) {
    pipe_barrier(PIPE_ALL);
    return GetSystemCycle();
  }
  return 0;
}

template <uint32_t Optimizations, typename TraceTensor>
__aicore__ inline int64_t StageRecord(TraceTensor trace, uint32_t stage, int64_t start) {
  if constexpr (Optimizations & OPT_STAGE_TRACE) {
    pipe_barrier(PIPE_ALL);
    const int64_t end = GetSystemCycle(), elapsed = end - start;
    const uint32_t offset = 8 + stage * 3;
    trace.SetValue(offset, trace.GetValue(offset) + 1);
    trace.SetValue(offset + 1, trace.GetValue(offset + 1) + elapsed);
    const int64_t previous = trace.GetValue(offset + 2);
    trace.SetValue(offset + 2, previous > elapsed ? previous : elapsed);
    return end;
  }
  return 0;
}

template <uint32_t Optimizations, typename TraceTensor>
__aicore__ inline void StageEvent(TraceTensor trace, bool first_job,
    uint32_t page, uint32_t event, int64_t time) {
  if constexpr (Optimizations & OPT_STAGE_TRACE) {
    if (first_job && page < 8) trace.SetValue(64 + page * 4 + event, time);
  }
}

template <uint32_t Optimizations, uint16_t Flag, uint32_t Stage, typename TraceTensor>
__aicore__ inline int64_t StageWait(TraceTensor trace) {
  const int64_t start = StageBegin<Optimizations>();
  CrossCoreWaitFlag<2, PIPE_MTE2>(Flag);
  StageRecord<Optimizations>(trace, Stage, start);
  return start;
}

// AIC has no AIV UB. Its diagnostic counters use its own disjoint GM cache
// lines through Scalar DCache; flush only when this actor has finished.
template <uint32_t Optimizations>
__aicore__ inline GlobalTensor<int64_t> InitCubeStageTrace(GM_ADDR scratch, uint32_t core) {
  GlobalTensor<int64_t> trace;
  if constexpr (Optimizations & OPT_STAGE_TRACE) {
    trace.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
      scratch + STAGE_TRACE_OFF + (core * 3 + 2) * STAGE_TRACE_BYTES));
    for (uint32_t i = 0; i < STAGE_TRACE_WORDS; ++i) trace.SetValue(i, int64_t(0));
    trace.SetValue(0, STAGE_TRACE_MAGIC);
    trace.SetValue(1, int64_t(Optimizations));
    trace.SetValue(2, int64_t(2));
    trace.SetValue(3, int64_t(core));
    trace.SetValue(4, GetSystemCycle());
    const int64_t first = GetSystemCycle(), second = GetSystemCycle();
    trace.SetValue(8 + 15 * 3, int64_t(1));
    trace.SetValue(9 + 15 * 3, second - first);
    trace.SetValue(10 + 15 * 3, second - first);
  }
  return trace;
}

template <uint32_t Optimizations>
__aicore__ inline void FlushCubeStageTrace(GlobalTensor<int64_t> trace) {
  if constexpr (Optimizations & OPT_STAGE_TRACE) {
    pipe_barrier(PIPE_ALL);
    trace.SetValue(5, GetSystemCycle());
    DataCacheCleanAndInvalid<int64_t, CacheLine::ENTIRE_DATA_CACHE,
                            DcciDst::CACHELINE_OUT>(trace);
  }
}

template <uint32_t Optimizations>
__aicore__ inline void FlushStageTrace(LocalTensor<int64_t> trace,
    GM_ADDR scratch, uint32_t core, uint32_t role) {
  if constexpr (Optimizations & OPT_STAGE_TRACE) {
    pipe_barrier(PIPE_ALL);
    trace.SetValue(5, GetSystemCycle());
    pipe_barrier(PIPE_ALL);
    GlobalTensor<int64_t> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
      scratch + STAGE_TRACE_OFF + (core * 3 + role) * STAGE_TRACE_BYTES));
    DataCopy(destination, trace, STAGE_TRACE_WORDS);
    pipe_barrier(PIPE_ALL);
  }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Every cached token in a sequence uses the same per-head/channel center.
// softmax(Q (K - center)^T) == softmax(Q K^T); attention need not restore it.
__aicore__ inline void PspkvLoadCenter(AscendC::LocalTensor<float> local,
                                       GM_ADDR centers, uint32_t head) {
  AscendC::GlobalTensor<float> source;
  source.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(centers));
  event_t free = static_cast<event_t>(
      GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
  AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(free);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(free);
  AscendC::DataCopy(local, source[head * 128], 128);
  event_t ready = static_cast<event_t>(
      GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
  AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ready);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ready);
}

__aicore__ inline void PspkvSubtractCenter(AscendC::LocalTensor<float> rows,
                                           AscendC::LocalTensor<float> center,
                                           uint32_t count) {
  for (uint32_t d = 0; d < 128; d += 64)
    AscendC::Sub(rows[d], rows[d], center[d], 64, count, {1, 1, 1, 16, 16, 0});
  pipe_barrier(PIPE_V);
}

__aicore__ inline void PspkvDivideRows(AscendC::LocalTensor<float> rows,
                                       AscendC::LocalTensor<float> scale,
                                       uint32_t count) {
  for (uint32_t d = 0; d < 128; d += 64)
    AscendC::Div(rows[d], rows[d], scale[d], 64, count, {1, 1, 1, 16, 16, 0});
  pipe_barrier(PIPE_V);
}

__aicore__ inline void PspkvMultiplyRows(AscendC::LocalTensor<float> rows,
                                         AscendC::LocalTensor<float> scale,
                                         uint32_t count) {
  for (uint32_t d = 0; d < 128; d += 64)
    AscendC::Mul(rows[d], rows[d], scale[d], 64, count, {1, 1, 1, 16, 16, 0});
  pipe_barrier(PIPE_V);
}

__aicore__ inline void PspkvAddRows(AscendC::LocalTensor<float> rows,
                                    AscendC::LocalTensor<float> center,
                                    uint32_t count) {
  for (uint32_t d = 0; d < 128; d += 64)
    AscendC::Add(rows[d], rows[d], center[d], 64, count, {1, 1, 1, 16, 16, 0});
  pipe_barrier(PIPE_V);
}

__aicore__ inline void PspkvStoreTail(AscendC::LocalTensor<bfloat16_t> row,
                                      GM_ADDR tail, uint32_t head,
                                      uint32_t position,
                                      uint32_t window = 128) {
  if (tail == nullptr) return;
  event_t loaded = static_cast<event_t>(
      GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_MTE3));
  AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(loaded);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(loaded);
  AscendC::GlobalTensor<bfloat16_t> destination;
  destination.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(tail));
  event_t ready = static_cast<event_t>(
      GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
  AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ready);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ready);
  AscendC::DataCopy(destination[(head * window + position % window) * 128], row,
                    128);
  event_t done = static_cast<event_t>(
      GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S));
  AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(done);
  AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(done);
}

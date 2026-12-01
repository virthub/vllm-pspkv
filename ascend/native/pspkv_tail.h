// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Bounded HWD ring with logical positions, including noncontiguous KV pages.
__global__ __vector__ void PspkvCopyTail(GM_ADDR key, GM_ADDR value,
                                         GM_ADDR positions, GM_ADDR keys,
                                         GM_ADDR values, uint32_t tokens,
                                         uint32_t heads, uint32_t window,
                                         uint32_t kt, uint32_t kh, uint32_t vt,
                                         uint32_t vh) {
  AscendC::GlobalTensor<bfloat16_t> k, v, ko, vo;
  AscendC::GlobalTensor<int64_t> position;
  k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key));
  v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));
  ko.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(keys));
  vo.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(values));
  position.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(positions));
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, 256);
  auto raw = buffer.Get<bfloat16_t>();
  for (uint32_t job = AscendC::GetBlockIdx(); job < tokens * heads * 2;
       job += AscendC::GetBlockNum()) {
    const uint32_t stream = job % 2, head = job / 2 % heads,
                   token = job / (heads * 2);
    const int32_t at = position.GetValue(token);
    if (at < 0) continue;
    AscendC::DataCopy(
        raw,
        (stream ? v
                : k)[token * (stream ? vt : kt) + head * (stream ? vh : kh)],
        128);
    pipe_barrier(PIPE_ALL);
    AscendC::DataCopy((stream ? vo : ko)[(head * window + at % window) * 128],
                      raw, 128);
    pipe_barrier(PIPE_ALL);
  }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// One decode token/head per job. Centers follow physical pages so a captured
// batch can change request order and page mappings without stale host state.
__global__ __vector__ void PspkvBatchScatter(
    GM_ADDR key, GM_ADDR value, GM_ADDR keys, GM_ADDR values, GM_ADDR slots,
    GM_ADDR offsets, GM_ADDR scales, GM_ADDR centers, GM_ADDR first_pages,
    uint32_t tokens, uint32_t heads, uint32_t code, uint32_t kt, uint32_t kh,
    uint32_t vt, uint32_t vh) {
  AscendC::GlobalTensor<bfloat16_t> k, v;
  AscendC::GlobalTensor<uint8_t> ko, vo;
  AscendC::GlobalTensor<int64_t> slot;
  AscendC::GlobalTensor<int32_t> offset, first;
  AscendC::GlobalTensor<float> scale;
  k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key));
  v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));
  ko.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(keys));
  vo.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(values));
  slot.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots));
  offset.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(offsets));
  first.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(first_pages));
  scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
  AscendC::TPipe pipe;
  PspkvVectorEncoder encoder;
  encoder.Init(pipe, 128);
  AscendC::TBuf<AscendC::TPosition::VECCALC> rawBuf, centerBuf;
  pipe.InitBuffer(rawBuf, 256);
  pipe.InitBuffer(centerBuf, 512);
  auto raw = rawBuf.Get<bfloat16_t>();
  auto center = centerBuf.Get<float>();
  for (uint32_t job = AscendC::GetBlockIdx(); job < tokens * heads * 2;
       job += AscendC::GetBlockNum()) {
    const uint32_t stream = job % 2, head = job / 2 % heads,
                   token = job / (heads * 2);
    const int64_t position = slot.GetValue(token);
    if (position < 0) continue;
    const uint32_t page = position / 128, within = position % 128;
    AscendC::DataCopy(
        raw,
        (stream ? v
                : k)[token * (stream ? vt : kt) + head * (stream ? vh : kh)],
        128);
    pipe_barrier(PIPE_ALL);
    AscendC::Cast(encoder.real, raw, AscendC::RoundMode::CAST_NONE, 128);
    pipe_barrier(PIPE_V);
    if (!stream) {
      PspkvLoadCenter(center, centers, first.GetValue(token) * heads + head);
      AscendC::Sub(encoder.real, encoder.real, center, 128);
      pipe_barrier(PIPE_V);
    }
    const float current_scale =
        within == 0 ? 1.0f : scale.GetValue(page * heads + head);
    if (within == 0 && stream == 0) scale.SetValue(page * heads + head, 1.0f);
    AscendC::Muls(encoder.real, encoder.real, 1.0f / current_scale, 128);
    pipe_barrier(PIPE_V);
    encoder.Encode(code);
    const uint32_t address =
        offset.GetValue(page) + (head * 128 + within) * 128;
    AscendC::DataCopy((stream ? vo : ko)[address], encoder.bytes, 128);
    pipe_barrier(PIPE_ALL);
  }
}

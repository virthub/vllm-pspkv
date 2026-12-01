// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Power-of-two changes preserve the FP8 significand of normal cached values.
// Each metadata record owns a complete cache line to avoid scalar line races.
__aicore__ inline float PspkvCeilPowerTwo(float needed) {
  union {
    float f;
    uint32_t u;
  } value;
  value.f = needed;
  if (value.u & 0x7fffffU) value.u = (value.u & 0x7f800000U) + 0x800000U;
  return value.f;
}

__aicore__ inline float PspkvQuantScale(float maximum, uint32_t code,
                                        bool power_two = true) {
  if (!(maximum > 0)) return 1.0f;
  float needed = maximum / (code == 2 ? 57344.0f : 240.0f);
  needed = needed > 1.e-12f ? needed : 1.e-12f;
  return power_two ? PspkvCeilPowerTwo(needed) : needed;
}

__global__ __vector__ void PspkvQuantPrefillScales(
    GM_ADDR key, GM_ADDR value, GM_ADDR slots, GM_ADDR scales, GM_ADDR centers,
    uint32_t tokens, uint32_t heads, uint32_t code, uint32_t group_size,
    bool independent, uint32_t kt, uint32_t kh, uint32_t vt, uint32_t vh,
    bool power_two) {
  AscendC::GlobalTensor<bfloat16_t> k, v;
  AscendC::GlobalTensor<int64_t> slot;
  AscendC::GlobalTensor<float> scale;
  k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key));
  v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));
  slot.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots));
  scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> rawBuf, realBuf, workBuf,
      headerBuf, centerBuf;
  pipe.InitBuffer(rawBuf, group_size * 128 * 2);
  pipe.InitBuffer(realBuf, group_size * 128 * 4);
  pipe.InitBuffer(workBuf, 2048);
  pipe.InitBuffer(headerBuf, 64);
  pipe.InitBuffer(centerBuf, 512);
  auto raw = rawBuf.Get<bfloat16_t>();
  auto real = realBuf.Get<float>(), work = workBuf.Get<float>();
  auto header = headerBuf.Get<float>(), center = centerBuf.Get<float>();
  AscendC::Duplicate(header, 0.0f, 16);
  pipe_barrier(PIPE_ALL);
  const uint32_t segments = (tokens + group_size - 1) / group_size;
  const uint32_t groups = 128 / group_size;
  for (uint32_t job = AscendC::GetBlockIdx(); job < segments * heads * 2;
       job += AscendC::GetBlockNum()) {
    const uint32_t output_stream = job % 2, head = job / 2 % heads;
    const uint32_t first = job / (heads * 2) * group_size;
    const int64_t position = slot.GetValue(first);
    if (position < 0) continue;
    const uint32_t valid =
        tokens - first < group_size ? tokens - first : group_size;
    float maximum = 0;
    for (uint32_t stream = independent ? output_stream : 0;
         stream < (independent ? output_stream + 1 : 2); ++stream) {
      const uint32_t stride = stream ? vt : kt;
      AscendC::DataCopyParams copy{static_cast<uint16_t>(valid), 8,
                                   static_cast<uint16_t>((stride - 128) / 16),
                                   0};
      AscendC::DataCopy(
          raw, (stream ? v : k)[first * stride + head * (stream ? vh : kh)],
          copy);
      pipe_barrier(PIPE_ALL);
      AscendC::Cast(real, raw, AscendC::RoundMode::CAST_NONE, valid * 128);
      pipe_barrier(PIPE_V);
      if (!stream) {
        PspkvLoadCenter(center, centers, head);
        PspkvSubtractCenter(real, center, valid);
      }
      AscendC::Abs(real, real, valid * 128);
      pipe_barrier(PIPE_V);
      AscendC::ReduceMax(header, real, work, valid * 128, false);
      pipe_barrier(PIPE_ALL);
      const float current = header.GetValue(0);
      maximum = current > maximum ? current : maximum;
    }
    const uint32_t index =
        (((position / 128 * heads + head) * 2 + output_stream) * groups +
         position % 128 / group_size) *
        16;
    header.SetValue(0, PspkvQuantScale(maximum, code, power_two));
    header.SetValue(1, maximum);
    pipe_barrier(PIPE_ALL);
    AscendC::DataCopy(scale[index], header, 16);
    pipe_barrier(PIPE_ALL);
  }
}

// Recalibrate on the first token and on range growth. Re-encode only the
// already written prefix of the CURRENT group; historical groups are stable.
__global__ __vector__ void PspkvQuantDecodeScatter(
    GM_ADDR key, GM_ADDR value, GM_ADDR keys, GM_ADDR values, GM_ADDR slots,
    GM_ADDR offsets, GM_ADDR scales, GM_ADDR centers, GM_ADDR first_pages,
    GM_ADDR lut, uint32_t tokens, uint32_t heads, uint32_t code,
    uint32_t group_size, bool independent, uint32_t kt, uint32_t kh,
    uint32_t vt, uint32_t vh, bool power_two) {
  AscendC::GlobalTensor<bfloat16_t> k, v;
  AscendC::GlobalTensor<uint8_t> ko, vo;
  AscendC::GlobalTensor<int64_t> slot;
  AscendC::GlobalTensor<int32_t> offset, first;
  AscendC::GlobalTensor<float> scales_g, table_g;
  k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key));
  v.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));
  ko.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(keys));
  vo.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(values));
  slot.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots));
  offset.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(offsets));
  first.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(first_pages));
  scales_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
  table_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lut));
  AscendC::TPipe pipe;
  PspkvVectorEncoder encoder;
  encoder.Init(pipe, 2048);
  AscendC::TBuf<AscendC::TPosition::VECCALC> rawBuf, centerBuf, indexBuf,
      tableBuf, headerBuf;
  pipe.InitBuffer(rawBuf, 4096);
  pipe.InitBuffer(centerBuf, 512);
  pipe.InitBuffer(indexBuf, 8192);
  pipe.InitBuffer(tableBuf, 1024);
  pipe.InitBuffer(headerBuf, 64);
  auto raw = rawBuf.Get<bfloat16_t>();
  auto center = centerBuf.Get<float>(), table = tableBuf.Get<float>();
  auto index = indexBuf.Get<int32_t>();
  auto header = headerBuf.Get<float>();
  AscendC::Duplicate(header, 0.0f, 16);
  AscendC::DataCopy(table, table_g, 256);
  pipe_barrier(PIPE_ALL);
  const uint32_t groups = 128 / group_size;
  for (uint32_t job = AscendC::GetBlockIdx(); job < tokens * heads * 2;
       job += AscendC::GetBlockNum()) {
    const uint32_t stream = job % 2, head = job / 2 % heads,
                   token = job / (heads * 2);
    const int64_t position = slot.GetValue(token);
    if (position < 0) continue;
    const uint32_t page = position / 128, within = position % 128;
    const uint32_t index_s =
        (((page * heads + head) * 2 + stream) * groups + within / group_size) *
        16;
    float maximum = 0;
    for (uint32_t part = independent ? stream : 0;
         part < (independent ? stream + 1 : 2); ++part) {
      AscendC::DataCopy(
          raw,
          (part ? v : k)[token * (part ? vt : kt) + head * (part ? vh : kh)],
          128);
      pipe_barrier(PIPE_ALL);
      AscendC::Cast(encoder.real, raw, AscendC::RoundMode::CAST_NONE, 128);
      pipe_barrier(PIPE_V);
      if (!part) {
        PspkvLoadCenter(center, centers, first.GetValue(token) * heads + head);
        AscendC::Sub(encoder.real, encoder.real, center, 128);
        pipe_barrier(PIPE_V);
      }
      AscendC::Abs(index.ReinterpretCast<float>(), encoder.real, 128);
      pipe_barrier(PIPE_V);
      AscendC::ReduceMax(header, index.ReinterpretCast<float>(),
                         index[128].ReinterpretCast<float>(), 128, false);
      pipe_barrier(PIPE_ALL);
      const float current = header.GetValue(0);
      maximum = current > maximum ? current : maximum;
    }
    const float old_scale =
        within % group_size == 0 ? 0 : scales_g.GetValue(index_s);
    float new_scale = old_scale;
    if (!(old_scale > 0))
      new_scale = PspkvQuantScale(maximum, code, power_two);
    else if (maximum > old_scale * (code == 2 ? 57344.f : 448.f))
      new_scale = old_scale *
                  PspkvCeilPowerTwo(PspkvQuantScale(maximum, code, power_two) /
                                    old_scale);
    auto cache = stream ? vo : ko;
    const uint32_t base = offset.GetValue(page) + head * 128 * 128;
    if (old_scale > 0 && new_scale != old_scale) {
      const uint32_t beginning = within / group_size * group_size;
      for (uint32_t row = beginning; row < within; row += 16) {
        const uint32_t count = (within - row < 16 ? within - row : 16) * 128;
        AscendC::DataCopy(encoder.bytes, cache[base + row * 128], count);
        pipe_barrier(PIPE_ALL);
        AscendC::Cast(raw.ReinterpretCast<half>(), encoder.bytes,
                      AscendC::RoundMode::CAST_NONE, count);
        pipe_barrier(PIPE_V);
        AscendC::Cast(index, raw.ReinterpretCast<half>(),
                      AscendC::RoundMode::CAST_RINT, count);
        pipe_barrier(PIPE_V);
        AscendC::ShiftLeft(index.ReinterpretCast<uint32_t>(),
                           index.ReinterpretCast<uint32_t>(), 2U, count);
        pipe_barrier(PIPE_V);
        AscendC::Gather(encoder.real, table, index.ReinterpretCast<uint32_t>(),
                        0, count);
        pipe_barrier(PIPE_V);
        AscendC::Muls(encoder.real, encoder.real, old_scale / new_scale, count);
        pipe_barrier(PIPE_V);
        encoder.EncodeCount(code, count);
        AscendC::DataCopy(cache[base + row * 128], encoder.bytes, count);
        pipe_barrier(PIPE_ALL);
      }
    }
    // Reuse the projection row already loaded for maxabs in the common case.
    if (!independent || (old_scale > 0 && new_scale != old_scale)) {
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
    }
    AscendC::Muls(encoder.real, encoder.real, 1.0f / new_scale, 128);
    pipe_barrier(PIPE_V);
    encoder.EncodeCount(code, 128);
    AscendC::DataCopy(cache[base + within * 128], encoder.bytes, 128);
    pipe_barrier(PIPE_ALL);
    if (new_scale != old_scale) {
      header.SetValue(0, new_scale);
      header.SetValue(1, maximum);
      pipe_barrier(PIPE_ALL);
      AscendC::DataCopy(scales_g[index_s], header, 16);
      pipe_barrier(PIPE_ALL);
    }
  }
}

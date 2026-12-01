// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Shared arithmetic for legacy sealing and fresh-prefill direct encoding.
__aicore__ inline bool EvaluateMixedPage(LocalTensor<half> raw, LocalTensor<float> f,
    LocalTensor<float> w, LocalTensor<int8_t> packed, LocalTensor<float> m,
    LocalTensor<float> stats, uint32_t policy, float tolerance) {
  Duplicate(m, 0.0f, 2 * DIM);
  Duplicate(m[3 * DIM], 1.0f, DIM);
  pipe_barrier(PIPE_V);
  for (uint32_t which = 0; which < 2; ++which) {
    for (uint32_t start = 0; start < PAGE; start += TILE) {
      Cast(f, raw[which * PAGE * DIM + start * DIM], RoundMode::CAST_NONE, TILE * DIM);
      pipe_barrier(PIPE_V);
      Abs(w, f, TILE * DIM);
      pipe_barrier(PIPE_V);
      for (uint32_t span = TILE / 2; span > 0; span /= 2) {
        Max(w, w, w[span * DIM], span * DIM);
        pipe_barrier(PIPE_V);
      }
      Max(m[which * DIM], m[which * DIM], w, DIM);
      pipe_barrier(PIPE_V);
    }
    Muls(m[which * DIM], m[which * DIM], 1.0f / 127.0f, DIM);
    pipe_barrier(PIPE_V);
    Maxs(m[which * DIM], m[which * DIM], 1.0e-8f, DIM);
    pipe_barrier(PIPE_V);
  }
  float sse[2] = {0.0f, 0.0f}, energy[2] = {0.0f, 0.0f};
  auto wi = w.ReinterpretCast<int32_t>();
  for (uint32_t which = 0; which < 2; ++which) {
    Div(m[2 * DIM], m[3 * DIM], m[which * DIM], DIM);
    pipe_barrier(PIPE_V);
    for (uint32_t start = 0; start < PAGE; start += TILE) {
      auto qr = raw[which * PAGE * DIM + start * DIM];
      Cast(f, qr, RoundMode::CAST_NONE, TILE * DIM);
      pipe_barrier(PIPE_V);
      for (uint32_t d = 0; d < DIM; d += 64) Mul(w[d], f[d], m[2 * DIM + d], 64, TILE, {1, 1, 1, 16, 16, 0});
      pipe_barrier(PIPE_V);
      Mins(w, w, 127.0f, TILE * DIM);
      pipe_barrier(PIPE_V);
      Maxs(w, w, -127.0f, TILE * DIM);
      pipe_barrier(PIPE_V);
      Cast(wi, w, RoundMode::CAST_RINT, TILE * DIM);
      pipe_barrier(PIPE_V);
      SetDeqScale(static_cast<half>(1.0f));
      Cast(qr, wi, RoundMode::CAST_NONE, TILE * DIM);
      pipe_barrier(PIPE_V);
      Cast(packed[which * PAGE * DIM + start * DIM], qr, RoundMode::CAST_TRUNC, TILE * DIM);
      pipe_barrier(PIPE_V);
      Cast(w, qr, RoundMode::CAST_NONE, TILE * DIM);
      pipe_barrier(PIPE_V);
      for (uint32_t d = 0; d < DIM; d += 64) Mul(w[d], w[d], m[which * DIM + d], 64, TILE, {1, 1, 1, 16, 16, 0});
      pipe_barrier(PIPE_V);
      Sub(w, w, f, TILE * DIM);
      pipe_barrier(PIPE_V);
      Mul(w, w, w, TILE * DIM);
      pipe_barrier(PIPE_V);
      sse[which] += SumTile(w, stats[128]);
      Mul(w, f, f, TILE * DIM);
      pipe_barrier(PIPE_V);
      energy[which] += SumTile(w, stats[128]);
    }
  }
  const float ek = sse[0] / (energy[0] + 1.0e-20f), ev = sse[1] / (energy[1] + 1.0e-20f);
  const bool finite = ek == ek && ev == ev && ek < 1.0e30f && ev < 1.0e30f;
  stats.SetValue(0, ek);
  stats.SetValue(1, ev);
  stats.SetValue(2, energy[0]);
  stats.SetValue(3, energy[1]);
  stats.SetValue(4, sse[0]);
  stats.SetValue(5, sse[1]);
  return finite && (policy == 1 || (ek <= tolerance && ev <= tolerance));
}

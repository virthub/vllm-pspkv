// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Both encoders keep two INT8 components. For a binary high scale
// S=2^(floor(log2(max(abs(x))))-5), |x/S|<64 and each reconstruction
// error is at most S/256. With D=128, NMSE <= 128/(32*256)^2 < 1.91e-6.
// The original max/127 encoder has a smaller ideal bound. A 4e-6
// certificate includes a margin for FP32 normalization/reconstruction.
// Normal scale exponents and a nonnegative absolute sum guard exclude
// overflow, nonfinite inputs and the scale-floor regime. Strict budgets
// and inputs outside this domain retain the original measured guard.
constexpr float PAIR_ANALYTIC_BOUND = 4.0e-6f;
constexpr float PAIR_ANALYTIC_MIN_BUDGET = 1.0e-5f;
constexpr float PAIR_ANALYTIC_MINIMUM = 0x1p-48f;
constexpr float PAIR_ANALYTIC_MAXIMUM = 0x1p48f;
constexpr float PAIR_ANALYTIC_SUM_LIMIT = 0x1p56f;

// The caller must already prove that every source element is finite and
// that supplied stats[h] is its absolute row maximum. In attention this
// proof comes from bounded INT32 QK restoration and stable softmax, rather
// than rescanning P. Keep scale-floor and strict-budget cases measured.
__aicore__ inline bool PairProvenSourceDomain(LocalTensor<float> stats,
    uint32_t group, float budget, float single_budget, bool supplied_max) {
  if (!supplied_max || budget < PAIR_ANALYTIC_MIN_BUDGET || single_budget >= 0.0f) return false;
  for (uint32_t h = 0; h < group; ++h) {
    const float maximum = stats.GetValue(h);
    if (maximum != 0.0f && !(maximum >= PAIR_ANALYTIC_MINIMUM && maximum <= PAIR_ANALYTIC_MAXIMUM))
      return false;
  }
  return true;
}

__aicore__ inline bool PairCertificateDomain(LocalTensor<float> source,
    LocalTensor<float> residual, LocalTensor<float> work, LocalTensor<float> stats,
    uint32_t group, float budget, float single_budget, bool supplied_max, bool binary) {
  if (budget < PAIR_ANALYTIC_MIN_BUDGET || single_budget >= 0.0f) return false;
  Abs(residual, source, group * DIM);
  pipe_barrier(PIPE_V);
  Add(work, residual, residual[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceSum(stats[96], work, 64, group, 1, 1, 16);
  pipe_barrier(PIPE_V);
  Max(work, residual, residual[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceMax(stats[64], work, 64, group, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
  pipe_barrier(PIPE_ALL);
  for (uint32_t h = 0; h < group; ++h) {
    const float maximum = stats.GetValue(64 + h), sum = stats.GetValue(96 + h);
    if (!(sum >= 0.0f && sum <= PAIR_ANALYTIC_SUM_LIMIT)) return false;
    if (maximum == 0.0f) {
      if (sum != 0.0f) return false;
    } else if (!(maximum >= PAIR_ANALYTIC_MINIMUM && maximum <= PAIR_ANALYTIC_MAXIMUM)) return false;
    if (supplied_max && !binary) {
      const float supplied = stats.GetValue(h);
      if (!(supplied >= maximum * 0.999999f && supplied <= maximum * 1.000001f)) return false;
    }
  }
  if (!supplied_max || binary) {
    for (uint32_t h = 0; h < group; ++h) stats.SetValue(h, stats.GetValue(64 + h));
    pipe_barrier(PIPE_ALL);
  }
  return true;
}

__aicore__ inline void PairBinaryScales(LocalTensor<float> stats, uint32_t group) {
  auto bits = stats.ReinterpretCast<uint32_t>();
  for (uint32_t h = 0; h < group; ++h) {
    const uint32_t maximum = bits.GetValue(h), exponent = (maximum >> 23) & 255;
    const uint32_t high = maximum == 0 ? 127 : exponent - 5;
    bits.SetValue(32 + h, high << 23);
    bits.SetValue(160 + h, (high - 7) << 23);
    bits.SetValue(64 + h, (254 - high) << 23);
  }
  pipe_barrier(PIPE_ALL);
}

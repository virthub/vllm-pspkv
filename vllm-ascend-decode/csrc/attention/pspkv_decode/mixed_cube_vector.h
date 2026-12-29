// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include "mixed_cube_pair_guard.h"

// Query quantization is a SECOND decision, independent of the sealed KV
// page's reconstruction criterion. A failed Q criterion uses FP16 QK while
// retaining exactly the same selected KV representation.
__aicore__ inline float QuantizeQuery(LocalTensor<float> q, LocalTensor<float> work,
    LocalTensor<int32_t> integers, LocalTensor<half> halfq, LocalTensor<int8_t> bytes,
    LocalTensor<float> stats, LocalTensor<float> broadcast, uint32_t group) {
  using namespace AscendC;
  Abs(work, q, group * DIM);
  pipe_barrier(PIPE_V);
  Max(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceMax(stats, work, 64, group, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
  pipe_barrier(PIPE_V);
  Muls(stats[32], stats, 1.0f / 127.0f, group);
  pipe_barrier(PIPE_V);
  Maxs(stats[32], stats[32], 1.0e-8f, group);
  pipe_barrier(PIPE_V);
  Brcb(broadcast, stats[32], (group + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  for (uint32_t d = 0; d < DIM; d += 64)
    Div(work[d], q[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  Mins(work, work, 127.0f, group * DIM);
  pipe_barrier(PIPE_V);
  Maxs(work, work, -127.0f, group * DIM);
  pipe_barrier(PIPE_V);
  Cast(integers, work, RoundMode::CAST_RINT, group * DIM);
  pipe_barrier(PIPE_V);
  // int32 -> half is a dequantizing conversion on A2, even for Cast.
  SetDeqScale(static_cast<half>(1.0f));
  Cast(halfq, integers, RoundMode::CAST_NONE, group * DIM);
  pipe_barrier(PIPE_V);
  Cast(bytes, halfq, RoundMode::CAST_TRUNC, group * DIM);
  pipe_barrier(PIPE_V);
  Cast(work, integers, RoundMode::CAST_NONE, group * DIM);
  pipe_barrier(PIPE_V);
  for (uint32_t d = 0; d < DIM; d += 64)
    Mul(work[d], work[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  Sub(work, work, q, group * DIM);
  pipe_barrier(PIPE_V);
  Mul(work, work, work, group * DIM);
  pipe_barrier(PIPE_V);
  Add(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceSum(stats[64], work, 64, group, 1, 1, 16);
  Mul(work, q, q, group * DIM);
  pipe_barrier(PIPE_V);
  Add(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceSum(stats[96], work, 64, group, 1, 1, 16);
  pipe_barrier(PIPE_ALL);
  float maximum = 0.0f;
  for (uint32_t h = 0; h < group; ++h) {
    const float error = stats.GetValue(64 + h) / (stats.GetValue(96 + h) + 1.0e-20f);
    maximum = error >= 0 && error < 1.0e30f ? (error > maximum ? error : maximum) : 1.0e30f;
  }
  return maximum;
}

// Exploit otherwise padded M rows: [high GQA rows, residual GQA rows] fit
// the same fixed 16-row Mmad for every supported GQA group (<= 8).
// KV still has ONE INT8 component; only the small Q/P operand is expanded.
__aicore__ inline float MaximumMeasuredNmse(LocalTensor<float> stats, uint32_t group) {
  float maximum = 0.0f;
  for (uint32_t h = 0; h < group; ++h) {
    const float error = stats.GetValue(64 + h) / (stats.GetValue(96 + h) + 1.0e-20f);
    maximum = error >= 0 && error < 1.0e30f ? (error > maximum ? error : maximum) : 1.0e30f;
  }
  return maximum;
}

template <bool VectorCertificate = false, bool AnalyticCertificate = false, bool BinaryScale = false,
          bool ProvenSourceCertificate = false, bool StoreScalarRowBounds = false>
__aicore__ inline float QuantizePair(LocalTensor<float> source, LocalTensor<float> residual,
    LocalTensor<float> work, LocalTensor<int32_t> integers, LocalTensor<half> halfq,
    LocalTensor<int8_t> bytes, LocalTensor<float> stats, LocalTensor<float> broadcast, uint32_t group,
    float certificate_budget, float single_budget, bool& single_component, bool supplied_max,
    bool source_domain_proven = false) {
  static_assert(!BinaryScale || AnalyticCertificate, "Binary scales require the analytical guard");
  single_component = false;
  bool certified = false;
  if constexpr (ProvenSourceCertificate)
    certified = source_domain_proven && PairProvenSourceDomain(stats, group, certificate_budget, single_budget, supplied_max);
  if constexpr (AnalyticCertificate)
    certified = PairCertificateDomain(source, residual, work, stats, group, certificate_budget, single_budget, supplied_max, BinaryScale);
  if (!supplied_max && !certified) {
    Abs(work, source, group * DIM);
    pipe_barrier(PIPE_V);
    Max(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
    pipe_barrier(PIPE_V);
    WholeReduceMax(stats, work, 64, group, 1, 1, 16, ReduceOrder::ORDER_ONLY_VALUE);
    pipe_barrier(PIPE_V);
  }
  if (BinaryScale && certified) {
    PairBinaryScales(stats, group);
    Brcb(broadcast, stats[64], (group + 7) / 8, {1, 8});
    pipe_barrier(PIPE_V);
    for (uint32_t d = 0; d < DIM; d += 64)
      Mul(work[d], source[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
    pipe_barrier(PIPE_V);
  } else {
    Muls(stats[32], stats, 1.0f / 127.0f, group);
    pipe_barrier(PIPE_V);
    // Q/P scales remain FP32; preserve the original encoder on fallback.
    Maxs(stats[32], stats[32], 1.0e-30f, group);
    pipe_barrier(PIPE_V);
    Muls(stats[160], stats[32], 1.0f / 128.0f, group);
    Brcb(broadcast, stats[32], (group + 7) / 8, {1, 8});
    pipe_barrier(PIPE_V);
    for (uint32_t d = 0; d < DIM; d += 64)
      Div(work[d], source[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
    pipe_barrier(PIPE_V);
    Mins(work, work, 127.0f, group * DIM);
    pipe_barrier(PIPE_V);
    Maxs(work, work, -127.0f, group * DIM);
    pipe_barrier(PIPE_V);
  }
  Cast(integers, work, RoundMode::CAST_RINT, group * DIM);
  pipe_barrier(PIPE_V);
  SetDeqScale(static_cast<half>(1.0f));
  Cast(halfq, integers, RoundMode::CAST_NONE, group * DIM);
  Cast(residual, integers, RoundMode::CAST_NONE, group * DIM);
  pipe_barrier(PIPE_V);
  Cast(bytes, halfq, RoundMode::CAST_TRUNC, group * DIM);
  Sub(residual, work, residual, group * DIM);
  pipe_barrier(PIPE_V);
  if (single_budget >= 0.0f) {
    // Measure the ACTUAL high-component reconstruction. Keep normalized
    // residuals intact so a rejection can continue encoding without repeating
    // max/div/round. A successful decision omits low encoding and restoration.
    Cast(work, halfq, RoundMode::CAST_NONE, group * DIM);
    pipe_barrier(PIPE_V);
    for (uint32_t d = 0; d < DIM; d += 64)
      Mul(work[d], work[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
    pipe_barrier(PIPE_V);
    Sub(work, work, source, group * DIM);
    pipe_barrier(PIPE_V);
    Mul(work, work, work, group * DIM);
    pipe_barrier(PIPE_V);
    Add(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
    pipe_barrier(PIPE_V);
    WholeReduceSum(stats[64], work, 64, group, 1, 1, 16);
    Mul(work, source, source, group * DIM);
    pipe_barrier(PIPE_V);
    Add(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
    pipe_barrier(PIPE_V);
    WholeReduceSum(stats[96], work, 64, group, 1, 1, 16);
    pipe_barrier(PIPE_ALL);
    const float measured = MaximumMeasuredNmse(stats, group);
    if (measured <= single_budget) {
      single_component = true;
      return measured;
    }
  }
  // Fixed power-of-two residual scale removes the second max reduction/div.
  Muls(residual, residual, 128.0f, group * DIM);
  pipe_barrier(PIPE_V);
  Cast(integers, residual, RoundMode::CAST_RINT, group * DIM);
  pipe_barrier(PIPE_V);
  SetDeqScale(static_cast<half>(1.0f));
  Cast(halfq[group * DIM], integers, RoundMode::CAST_NONE, group * DIM);
  if (!certified) {
    Cast(work, integers, RoundMode::CAST_NONE, group * DIM);
    Cast(residual, halfq, RoundMode::CAST_NONE, group * DIM);
  }
  pipe_barrier(PIPE_V);
  Cast(bytes[group * DIM], halfq[group * DIM], RoundMode::CAST_TRUNC, group * DIM);
  pipe_barrier(PIPE_V);
  if (certified) {
    Duplicate(stats[224], PAIR_ANALYTIC_BOUND, group);
    pipe_barrier(PIPE_ALL);
    return -PAIR_ANALYTIC_BOUND;
  }
  Muls(work, work, 1.0f / 128.0f, group * DIM);
  pipe_barrier(PIPE_V);
  Add(work, work, residual, group * DIM);
  pipe_barrier(PIPE_V);
  for (uint32_t d = 0; d < DIM; d += 64)
    Mul(work[d], work[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  Sub(work, work, source, group * DIM);
  pipe_barrier(PIPE_V);
  if (certificate_budget >= 1.0e-5f) {
    // Use the ACTUAL FP32 reconstruction error, not the ideal quantizer's
    // bound. ||e||_2^2 <= ||e||_1^2 and ||x||_2^2 >= ||x||_inf^2.
    // Nonnegative L1 reduction propagates nonfinite errors to the scalar
    // check. A 1% margin exceeds FP32 reduction/scalar rounding error.
    // A failed certificate still evaluates the original NMSE below.
    Abs(residual, work, group * DIM);
    pipe_barrier(PIPE_V);
    Add(residual, residual, residual[64], 64, group, {1, 1, 1, 16, 16, 16});
    pipe_barrier(PIPE_V);
    WholeReduceSum(stats[192], residual, 64, group, 1, 1, 16);
    pipe_barrier(PIPE_ALL);
    if constexpr (VectorCertificate) {
      // The broadcast buffer is dead after reconstruction. Keep work intact:
      // failed certificates still need its original pointwise error values.
      Mul(broadcast, stats, stats, group);
      Mul(broadcast[32], stats[192], stats[192], group);
      pipe_barrier(PIPE_V);
      Adds(broadcast, broadcast, 1.0e-20f, group);
      pipe_barrier(PIPE_V);
      Div(stats[224], broadcast[32], broadcast, group);
      pipe_barrier(PIPE_V);
      Muls(stats[224], stats[224], 1.01f, group);
      pipe_barrier(PIPE_ALL);
    }
    float upper = 1.0e-30f;
    for (uint32_t h = 0; h < group; ++h) {
      const float maximum = stats.GetValue(h), l1 = stats.GetValue(192 + h);
      float bound = 1.0e30f;
      if (maximum >= 0.0f && maximum <= 1.0e18f && l1 >= 0.0f && l1 <= 1.0e18f) {
        if constexpr (VectorCertificate) {
          bound = stats.GetValue(224 + h);
          // Retain the original Scalar decision near the threshold. The
          // payload encoder and 1.01 certificate formula are unchanged.
          const float distance = bound >= certificate_budget ? bound - certificate_budget : certificate_budget - bound;
          if (distance <= certificate_budget * 1.0e-3f)
            bound = 1.01f * (l1 * l1 / (maximum * maximum + 1.0e-20f));
        } else bound = 1.01f * (l1 * l1 / (maximum * maximum + 1.0e-20f));
      }
      if constexpr (VectorCertificate || AnalyticCertificate || ProvenSourceCertificate || StoreScalarRowBounds)
        stats.SetValue(224 + h, bound);
      upper = bound > upper ? bound : upper;
    }
    if constexpr (VectorCertificate || AnalyticCertificate || ProvenSourceCertificate) pipe_barrier(PIPE_ALL);
    // Internal negative encoding distinguishes a certificate from observed
    // NMSE; callers store it in separate diagnostics fields.
    if (upper <= certificate_budget) return -upper;
  }
  Mul(work, work, work, group * DIM);
  pipe_barrier(PIPE_V);
  Add(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
  pipe_barrier(PIPE_V);
  WholeReduceSum(stats[64], work, 64, group, 1, 1, 16);
  if (single_budget < 0.0f) {
    Mul(work, source, source, group * DIM);
    pipe_barrier(PIPE_V);
    Add(work, work, work[64], 64, group, {1, 1, 1, 16, 16, 16});
    pipe_barrier(PIPE_V);
    WholeReduceSum(stats[96], work, 64, group, 1, 1, 16);
  }
  pipe_barrier(PIPE_ALL);
  // The grouped Q caller reads the individual guards from stats. The
  // stored Scalar bounds use the same expression as GroupPairError.
  if constexpr (StoreScalarRowBounds) return 0.0f;
  return MaximumMeasuredNmse(stats, group);
}

__aicore__ inline void RestorePair(LocalTensor<float> output, LocalTensor<float> matrix,
    LocalTensor<float> stats, LocalTensor<float> broadcast, uint32_t group) {
  Brcb(broadcast, stats[32], (group + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  for (uint32_t d = 0; d < DIM; d += 64)
    Mul(output[d], matrix[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  Brcb(broadcast, stats[160], (group + 7) / 8, {1, 8});
  pipe_barrier(PIPE_V);
  for (uint32_t d = 0; d < DIM; d += 64)
    Mul(matrix[group * DIM + d], matrix[group * DIM + d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
  pipe_barrier(PIPE_V);
  Add(output, output, matrix[group * DIM], group * DIM);
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void StageValue(GlobalTensor<half>& halfarena, GlobalTensor<int8_t>& bytearena,
    GlobalTensor<half>& destination, uint64_t offset, uint32_t valid, uint32_t format,
    LocalTensor<int8_t> raw, LocalTensor<half> halfkv, LocalTensor<float> f,
    LocalTensor<float> scale, bool zero) {
  using namespace AscendC;
  if (zero) {
    Duplicate(halfkv.ReinterpretCast<uint16_t>(), uint16_t(0), MC_TILE * DIM);
    pipe_barrier(PIPE_ALL);
  } else {
    if (format == 1) {
      DataCopy(raw, bytearena[offset], valid * DIM);
      pipe_barrier(PIPE_ALL);
      Cast(halfkv, raw, RoundMode::CAST_NONE, valid * DIM);
      pipe_barrier(PIPE_V);
      Cast(f, halfkv, RoundMode::CAST_NONE, valid * DIM);
      pipe_barrier(PIPE_V);
      for (uint32_t d = 0; d < DIM; d += 64)
        Mul(f[d], f[d], scale[d], 64, valid, {1, 1, 1, 16, 16, 0});
      pipe_barrier(PIPE_V);
      Cast(halfkv, f, RoundMode::CAST_NONE, valid * DIM);
    } else {
      DataCopy(halfkv, halfarena[offset / 2], valid * DIM);
    }
    pipe_barrier(PIPE_ALL);
    if (valid < MC_TILE) {
      Duplicate(halfkv[valid * DIM].ReinterpretCast<uint16_t>(), uint16_t(0), (MC_TILE - valid) * DIM);
      pipe_barrier(PIPE_ALL);
    }
  }
  DataCopy(destination, halfkv, MC_TILE * DIM);
  pipe_barrier(PIPE_ALL);
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// QuantizePair can process rows belonging to both pages together. Each row
// still has its own scale, reduction and exact reconstruction error. Recover
// the SAME per-page certificate/guard decision after the batched instructions.
__aicore__ inline float GroupPairError(LocalTensor<float> stats, uint32_t group, float budget, bool cached_certificate = false) {
  if (budget >= 1.0e-5f) {
    float upper = 1.0e-30f;
    for (uint32_t h = 0; h < group; ++h) {
      float bound;
      if (cached_certificate) bound = stats.GetValue(224 + h);
      else {
        const float maximum = stats.GetValue(h), l1 = stats.GetValue(192 + h);
        bound = 1.0e30f;
        if (maximum >= 0.0f && maximum <= 1.0e18f && l1 >= 0.0f && l1 <= 1.0e18f)
          bound = 1.01f * (l1 * l1 / (maximum * maximum + 1.0e-20f));
      }
      upper = bound > upper ? bound : upper;
    }
    if (upper <= budget) return -upper;
  }
  return MaximumMeasuredNmse(stats, group);
}

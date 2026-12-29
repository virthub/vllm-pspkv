// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Retain the invariant off-diagonal zeros in Cube L1. The changing high/low
// operands still arrive from GM; this is not a direct UB-to-L1 exchange.
template <bool Batch, bool KeepZeros>
__aicore__ inline void QuadLoadCompactP(LocalTensor<int8_t> destination,
    GlobalTensor<int8_t> source, uint32_t rows, uint32_t count, bool& clean) {
  if (!KeepZeros || !clean) {
    Fill(destination.ReinterpretCast<uint16_t>(),
         InitConstValueParams<uint16_t>(1, ROWS * QUAD_TOKENS / 32, 0, uint16_t(0)));
    pipe_barrier(PIPE_MTE2);
  }
  if constexpr (Batch) {
    // Each page starts at (page*128, page*rows) in the NZ matrix.
    // A single strided descriptor replaces count independent ND->NZ calls.
    DataCopy(destination, source, Nd2NzParams(count, rows, MC_TILE,
      rows * MC_TILE, MC_TILE, ROWS, 1, MC_TILE * ROWS + rows * 32));
  } else {
    for (uint32_t page = 0; page < count; ++page)
      DataCopy(destination[page * MC_TILE * ROWS + page * rows * 32],
        source[page * rows * MC_TILE], Nd2NzParams(1, rows, MC_TILE, 0, MC_TILE, ROWS, 1, 0));
  }
  if constexpr (KeepZeros) clean = true;
}

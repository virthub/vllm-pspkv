Times are milliseconds. Positive reduction means lower latency.

kernel-profile.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.7101 | +20.21% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8900 | +0.00% | -25.33% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_all | 0.6697 | +24.76% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_all | 0.8542 | +4.03% | -27.55% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.5995 | +32.64% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.7865 | +11.62% | -31.21% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_codec | 0.5970 | +32.92% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_codec | 0.7757 | +12.84% | -29.93% | 2041 | 2041 | 20 | 2041 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 51.932 | 51.936 | 239.527 | 290.291 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 52.551 | 52.553 | 169.186 | 221.770 | +23.60% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 53.153 | 53.156 | 171.441 | 224.647 | +22.61% | -1.33% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 51.591 | 51.592 | 165.607 | 218.124 | +24.86% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 54.605 | 54.608 | 171.391 | 225.999 | +22.15% | -3.49% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1514.082 | 1514.086 | 291.167 | 1805.254 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1526.810 | 1526.812 | 648.866 | 2175.678 | -20.52% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1538.346 | 1538.348 | 837.143 | 2375.358 | -31.58% | -29.02% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1531.643 | 1531.646 | 726.188 | 2257.921 | -25.08% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1536.354 | 1536.357 | 902.194 | 2438.210 | -35.06% | -24.24% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 81.726 | 81.734 | 261.699 | 343.433 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 80.994 | 81.002 | 267.983 | 348.985 | -1.62% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 82.693 | 82.701 | 292.964 | 375.425 | -9.32% | -9.32% | 3/3 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 81.270 | 81.279 | 277.268 | 359.497 | -4.68% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 83.725 | 83.734 | 303.143 | 387.316 | -12.78% | -9.33% | 3/3 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12591.804 | 12591.814 | 1405.289 | 13997.103 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12747.970 | 12747.981 | 3471.753 | 16215.704 | -15.85% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12909.770 | 12909.781 | 4725.233 | 17638.878 | -26.02% | -36.11% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12859.500 | 12859.512 | 4000.518 | 16861.878 | -20.47% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12918.656 | 12918.667 | 5178.736 | 18093.977 | -29.27% | -29.45% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

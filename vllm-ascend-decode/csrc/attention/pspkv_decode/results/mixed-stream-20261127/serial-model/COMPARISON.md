Times are milliseconds. Positive reduction means lower latency.

kernel-profile.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.7164 | +18.29% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8768 | +0.00% | -22.39% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.5998 | +31.59% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.7981 | +8.97% | -33.06% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream | 0.4459 | +49.15% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream | 0.6359 | +27.48% | -42.61% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.4147 | +52.70% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.6359 | +27.48% | -53.32% | 2041 | 2041 | 2041 | 2041 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 52.361 | 52.365 | 223.069 | 274.729 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 48.043 | 48.045 | 166.650 | 215.374 | +21.60% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 53.490 | 53.492 | 169.820 | 223.198 | +18.76% | -1.90% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 53.029 | 53.031 | 166.378 | 219.850 | +19.98% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 53.974 | 53.976 | 172.962 | 228.851 | +16.70% | -3.96% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1516.835 | 1516.840 | 292.371 | 1809.210 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1532.986 | 1532.988 | 517.887 | 2050.875 | -13.36% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1537.989 | 1537.993 | 711.263 | 2247.620 | -24.23% | -37.34% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1528.407 | 1528.410 | 648.823 | 2176.723 | -20.31% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1540.336 | 1540.338 | 847.346 | 2377.677 | -31.42% | -30.60% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 81.304 | 81.311 | 282.061 | 363.623 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 82.706 | 82.715 | 246.034 | 330.226 | +9.18% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 117.871 | 117.878 | 502.103 | 614.996 | -69.13% | -104.08% | 3/3 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 81.259 | 81.267 | 268.963 | 356.311 | +2.01% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 82.796 | 82.805 | 292.808 | 375.530 | -3.27% | -8.87% | 3/3 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12688.582 | 12688.592 | 1411.892 | 14098.366 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12901.551 | 12901.565 | 2603.040 | 15497.944 | -9.93% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12965.660 | 12965.671 | 3837.689 | 16807.423 | -19.22% | -47.43% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12868.013 | 12868.022 | 3492.840 | 16433.260 | -16.56% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12926.206 | 12926.216 | 4702.055 | 17645.993 | -25.16% | -34.62% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

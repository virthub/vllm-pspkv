Times are milliseconds. Positive reduction means lower latency.

kernel-profile.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.7033 | +19.68% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8756 | +0.00% | -24.50% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.4146 | +52.65% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.6258 | +28.53% | -50.94% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_dual | 0.4046 | +53.80% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_dual | 0.5260 | +39.93% | -30.01% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_dual_resident | 0.4015 | +54.15% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_dual_resident | 0.5298 | +39.50% | -31.96% | 2041 | 2041 | 2041 | 2041 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 51.043 | 51.046 | 232.627 | 283.511 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 49.714 | 49.716 | 166.256 | 215.972 | +23.82% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 47.944 | 47.947 | 171.011 | 218.997 | +22.76% | -2.86% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 46.741 | 46.743 | 169.870 | 218.902 | +22.79% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 53.451 | 53.453 | 169.765 | 223.801 | +21.06% | +0.06% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1514.003 | 1514.006 | 291.387 | 1811.137 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1532.345 | 1532.348 | 503.359 | 2035.614 | -12.39% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1539.592 | 1539.595 | 615.814 | 2156.521 | -19.07% | -22.34% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1530.993 | 1530.996 | 515.884 | 2047.521 | -13.05% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1559.756 | 1559.758 | 710.086 | 2308.683 | -27.47% | -37.64% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.381 | 80.389 | 256.574 | 337.618 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 81.432 | 81.441 | 254.775 | 336.345 | +0.38% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 82.605 | 82.613 | 271.822 | 354.571 | -5.02% | -6.69% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 81.198 | 81.206 | 245.581 | 327.633 | +2.96% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 83.585 | 83.594 | 272.310 | 355.904 | -5.42% | -10.88% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12598.773 | 12598.784 | 1403.185 | 14018.718 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12868.148 | 12868.160 | 2514.061 | 15377.547 | -9.69% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12946.152 | 12946.162 | 3242.188 | 16184.926 | -15.45% | -28.96% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12859.278 | 12859.289 | 2585.782 | 15440.640 | -10.14% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12930.035 | 12930.047 | 3849.147 | 16779.871 | -19.70% | -48.86% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

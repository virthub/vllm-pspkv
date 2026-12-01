Times are milliseconds. Positive reduction means lower latency.

kernel-profile.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.5932 | +18.67% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.7294 | +0.00% | -22.95% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_deep | 0.3343 | +54.17% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_deep | 0.4214 | +42.22% | -26.08% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_vscale | 0.3306 | +54.67% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_vscale | 0.4163 | +42.92% | -25.92% | 2041 | 2041 | 2041 | 2041 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 57.201 | 57.203 | 255.152 | 312.355 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 46.135 | 46.137 | 164.408 | 210.457 | +32.62% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 52.539 | 52.541 | 168.173 | 220.714 | +29.34% | -2.29% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 52.498 | 52.499 | 168.667 | 219.363 | +29.77% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 50.219 | 50.221 | 169.129 | 219.311 | +29.79% | -0.27% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1471.468 | 1471.471 | 289.983 | 1763.884 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1464.728 | 1464.730 | 437.075 | 1901.805 | -7.82% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1471.072 | 1471.074 | 510.633 | 1983.952 | -12.48% | -16.83% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1462.459 | 1462.464 | 440.956 | 1902.147 | -7.84% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1465.186 | 1465.189 | 505.642 | 1970.836 | -11.73% | -14.67% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 81.638 | 81.646 | 270.330 | 351.755 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 76.385 | 76.394 | 243.399 | 321.210 | +8.68% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 78.167 | 78.175 | 259.806 | 337.959 | +3.92% | -6.74% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 75.691 | 75.699 | 251.112 | 326.900 | +7.07% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 78.377 | 78.385 | 263.392 | 342.204 | +2.72% | -4.89% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12188.494 | 12188.506 | 1395.700 | 13597.636 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12194.686 | 12194.697 | 2508.614 | 14703.311 | -8.13% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12262.988 | 12262.996 | 3111.600 | 15367.010 | -13.01% | -24.04% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12170.321 | 12170.335 | 2516.701 | 14677.131 | -7.94% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12215.415 | 12215.426 | 3053.868 | 15269.294 | -12.29% | -21.34% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

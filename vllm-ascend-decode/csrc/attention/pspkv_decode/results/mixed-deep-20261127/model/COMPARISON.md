Times are milliseconds. Positive reduction means lower latency.

kernel-profile.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.7220 | +20.41% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.9071 | +0.00% | -25.64% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_dual_resident | 0.4075 | +55.07% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_dual_resident | 0.5261 | +42.00% | -29.11% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_deep | 0.4044 | +55.42% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_deep | 0.5259 | +42.02% | -30.05% | 2041 | 2041 | 2041 | 2041 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 52.380 | 52.382 | 247.741 | 301.995 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 54.426 | 54.428 | 164.056 | 218.539 | +27.63% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 47.157 | 47.159 | 168.355 | 215.801 | +28.54% | -2.62% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 46.005 | 46.006 | 165.104 | 211.406 | +30.00% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 45.935 | 45.936 | 170.860 | 217.073 | +28.12% | -3.49% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1512.652 | 1512.656 | 291.804 | 1810.774 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1532.552 | 1532.555 | 503.508 | 2036.062 | -12.44% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1540.557 | 1540.562 | 586.497 | 2128.270 | -17.53% | -16.48% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1532.464 | 1532.467 | 505.457 | 2038.105 | -12.55% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1543.210 | 1543.212 | 615.289 | 2159.540 | -19.26% | -21.73% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.390 | 80.398 | 238.565 | 320.687 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 81.121 | 81.129 | 246.615 | 327.748 | -2.20% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 82.912 | 82.921 | 261.216 | 344.117 | -7.31% | -5.92% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 81.004 | 81.013 | 252.115 | 333.229 | -3.91% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 83.302 | 83.310 | 270.873 | 354.037 | -10.40% | -7.44% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12591.167 | 12591.180 | 1402.624 | 13989.686 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12903.623 | 12903.635 | 2510.082 | 15408.339 | -10.14% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12992.391 | 12992.402 | 3054.868 | 16082.456 | -14.96% | -21.70% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12843.006 | 12843.018 | 2531.323 | 15366.149 | -9.84% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12949.699 | 12949.711 | 3228.715 | 16176.539 | -15.63% | -27.55% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

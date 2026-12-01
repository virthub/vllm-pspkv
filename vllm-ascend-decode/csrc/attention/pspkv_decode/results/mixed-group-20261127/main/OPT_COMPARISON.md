Times are milliseconds. Positive reduction means lower latency.

kernel-s5.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0409 | +8.14% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0445 | +0.00% | -8.86% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_vscale_warm | 0.0391 | +12.07% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_vscale_warm | 0.0403 | +9.43% | -3.00% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_group2_serial | 0.0407 | +8.58% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_group2_serial | 0.0437 | +1.95% | -7.25% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_group2 | 0.0395 | +11.22% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_group2 | 0.0406 | +8.73% | -2.81% | 32 | 32 | 32 | 32 |
| 1 | 32768 | same_cube_fp16 | 0.5914 | +18.87% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.7290 | +0.00% | -23.26% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_vscale_warm | 0.3302 | +54.71% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_vscale_warm | 0.4214 | +42.20% | -27.63% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_group2_serial | 0.3442 | +52.79% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_group2_serial | 0.3759 | +48.43% | -9.23% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_group2 | 0.3022 | +58.55% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_group2 | 0.3496 | +52.04% | -15.70% | 2041 | 2041 | 2041 | 2041 |
| 1 | 131072 | same_cube_fp16 | 2.4735 | +19.19% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.0610 | +0.00% | -23.75% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_vscale_warm | 1.3307 | +56.53% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_vscale_warm | 1.6051 | +47.56% | -20.62% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_group2_serial | 1.4365 | +53.07% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_group2_serial | 1.3656 | +55.39% | +4.94% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_group2 | 1.1944 | +60.98% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_group2 | 1.2950 | +57.69% | -8.42% | 8175 | 8175 | 8175 | 8175 |
| 8 | 512 | same_cube_fp16 | 0.1449 | +13.88% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv | 0.1682 | +0.00% | -16.12% | 255 | 255 | 0 | 0 |
| 8 | 512 | same_cube_fp16_vscale_warm | 0.1226 | +27.11% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_vscale_warm | 0.1432 | +14.86% | -16.80% | 255 | 255 | 255 | 255 |
| 8 | 512 | same_cube_fp16_group2_serial | 0.1314 | +21.92% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_group2_serial | 0.1498 | +10.94% | -14.05% | 255 | 255 | 255 | 255 |
| 8 | 512 | same_cube_fp16_group2 | 0.1258 | +25.26% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_group2 | 0.1490 | +11.47% | -18.45% | 255 | 255 | 255 | 255 |
| 8 | 32768 | same_cube_fp16 | 4.8709 | +20.14% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.0992 | +0.00% | -25.22% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_vscale_warm | 2.5883 | +57.56% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_vscale_warm | 3.2231 | +47.16% | -24.53% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_group2_serial | 2.8603 | +53.10% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_group2_serial | 2.8219 | +53.73% | +1.34% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_group2 | 2.4301 | +60.16% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_group2 | 2.6738 | +56.16% | -10.03% | 16345 | 16345 | 16345 | 16345 |
| 8 | 131072 | same_cube_fp16 | 19.3143 | +21.40% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.5714 | +0.00% | -27.22% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_vscale_warm | 10.4901 | +57.31% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_vscale_warm | 12.5583 | +48.89% | -19.72% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_group2_serial | 11.4204 | +53.52% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_group2_serial | 10.7273 | +56.34% | +6.07% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_group2 | 9.6903 | +60.56% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_group2 | 10.1638 | +58.64% | -4.89% | 65394 | 65394 | 65394 | 65394 |

kernel-s8.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0446 | +2.49% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0458 | +0.00% | -2.56% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_vscale_warm | 0.0405 | +11.62% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_vscale_warm | 0.0422 | +7.90% | -4.21% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_group2_serial | 0.0420 | +8.19% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_group2_serial | 0.0447 | +2.34% | -6.37% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_group2 | 0.0424 | +7.31% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_group2 | 0.0454 | +0.76% | -7.06% | 32 | 32 | 32 | 32 |
| 1 | 32768 | same_cube_fp16 | 0.7060 | +20.85% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8920 | +0.00% | -26.35% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_vscale_warm | 0.3991 | +55.26% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_vscale_warm | 0.4977 | +44.21% | -24.70% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_group2_serial | 0.4308 | +51.70% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_group2_serial | 0.4641 | +47.97% | -7.74% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_group2 | 0.3668 | +58.88% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_group2 | 0.4318 | +51.59% | -17.73% | 2041 | 2041 | 2041 | 2041 |
| 1 | 131072 | same_cube_fp16 | 2.9008 | +21.71% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.7053 | +0.00% | -27.73% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_vscale_warm | 1.5894 | +57.11% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_vscale_warm | 1.9290 | +47.94% | -21.37% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_group2_serial | 1.7183 | +53.63% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_group2_serial | 1.6899 | +54.39% | +1.65% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_group2 | 1.4828 | +59.98% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_group2 | 1.6021 | +56.76% | -8.04% | 8175 | 8175 | 8175 | 8175 |
| 8 | 512 | same_cube_fp16 | 0.1445 | +12.64% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv | 0.1654 | +0.00% | -14.47% | 255 | 255 | 0 | 0 |
| 8 | 512 | same_cube_fp16_vscale_warm | 0.1241 | +24.99% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_vscale_warm | 0.1396 | +15.56% | -12.56% | 255 | 255 | 255 | 255 |
| 8 | 512 | same_cube_fp16_group2_serial | 0.1316 | +20.44% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_group2_serial | 0.1435 | +13.23% | -9.06% | 255 | 255 | 255 | 255 |
| 8 | 512 | same_cube_fp16_group2 | 0.1282 | +22.51% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_group2 | 0.1438 | +13.07% | -12.17% | 255 | 255 | 255 | 255 |
| 8 | 32768 | same_cube_fp16 | 4.8288 | +20.16% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.0480 | +0.00% | -25.25% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_vscale_warm | 2.6651 | +55.93% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_vscale_warm | 3.2964 | +45.50% | -23.69% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_group2_serial | 2.8386 | +53.07% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_group2_serial | 2.8916 | +52.19% | -1.87% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_group2 | 2.4235 | +59.93% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_group2 | 2.7384 | +54.72% | -12.99% | 16345 | 16345 | 16345 | 16345 |
| 8 | 131072 | same_cube_fp16 | 20.7113 | +16.27% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.7364 | +0.00% | -19.43% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_vscale_warm | 10.5195 | +57.47% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_vscale_warm | 12.8608 | +48.01% | -22.26% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_group2_serial | 11.6750 | +52.80% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_group2_serial | 10.9491 | +55.74% | +6.22% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_group2 | 9.8627 | +60.13% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_group2 | 10.2477 | +58.57% | -3.90% | 65394 | 65394 | 65394 | 65394 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 56.912 | 56.915 | 251.079 | 307.994 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 52.452 | 52.454 | 167.835 | 220.289 | +28.48% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 51.989 | 51.990 | 170.553 | 229.399 | +25.52% | -1.62% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 47.710 | 47.712 | 166.102 | 213.983 | +30.52% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 53.953 | 53.955 | 177.646 | 228.690 | +25.75% | -6.95% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1471.167 | 1471.172 | 287.966 | 1759.204 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1471.952 | 1471.957 | 413.842 | 1886.614 | -7.24% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1469.943 | 1469.947 | 439.999 | 1909.877 | -8.56% | -6.32% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1462.893 | 1462.896 | 438.548 | 1901.778 | -8.10% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1468.459 | 1468.463 | 505.097 | 1972.101 | -12.10% | -15.17% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.165 | 80.173 | 238.529 | 318.660 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 78.069 | 78.078 | 254.927 | 333.464 | -4.65% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 78.185 | 78.193 | 275.429 | 353.219 | -10.85% | -8.04% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 76.448 | 76.456 | 249.807 | 327.004 | -2.62% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 78.294 | 78.302 | 268.590 | 346.892 | -8.86% | -7.52% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12185.090 | 12185.101 | 1395.659 | 13575.485 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12182.448 | 12182.461 | 2304.678 | 14487.139 | -6.72% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12277.101 | 12277.112 | 2548.443 | 14825.554 | -9.21% | -10.58% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12170.263 | 12170.275 | 2505.615 | 14675.890 | -8.11% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12234.371 | 12234.383 | 3021.202 | 15261.475 | -12.42% | -20.58% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

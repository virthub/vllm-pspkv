Times are milliseconds. Positive reduction means lower latency.

kernel-split1.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 1.3963 | +20.27% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 1.7513 | +0.00% | -25.42% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 1.1969 | +31.65% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 1.5435 | +11.86% | -28.96% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.7833 | +55.27% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 1.2497 | +28.64% | -59.53% | 2041 | 2041 | 2041 | 2041 |
| 8 | 32768 | same_cube_fp16 | 6.1026 | +19.99% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 7.6273 | +0.00% | -24.99% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_rows_pmax | 4.6260 | +39.35% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 6.5541 | +14.07% | -41.68% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_stream_resident | 3.3306 | +56.33% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 5.0453 | +33.85% | -51.48% | 16345 | 16345 | 16345 | 16345 |

kernel-split10.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.6040 | +19.76% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.7528 | +0.00% | -24.63% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.5026 | +33.24% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.6562 | +12.83% | -30.57% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.3582 | +52.42% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.5430 | +27.87% | -51.60% | 2041 | 2041 | 2041 | 2041 |
| 8 | 32768 | same_cube_fp16 | 5.0064 | +18.58% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.1491 | +0.00% | -22.83% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_rows_pmax | 3.8847 | +36.82% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 5.2223 | +15.07% | -34.43% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_stream_resident | 2.8090 | +54.32% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 4.2003 | +31.69% | -49.53% | 16345 | 16345 | 16345 | 16345 |

kernel-split16.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.6591 | +16.73% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.7915 | +0.00% | -20.09% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.5379 | +32.04% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.7032 | +11.16% | -30.73% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.3879 | +50.99% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.5802 | +26.70% | -49.57% | 2041 | 2041 | 2041 | 2041 |
| 8 | 32768 | same_cube_fp16 | 4.8776 | +21.07% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.1796 | +0.00% | -26.69% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_rows_pmax | 3.8926 | +37.01% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 5.2723 | +14.68% | -35.44% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_stream_resident | 2.8422 | +54.01% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 4.2370 | +31.44% | -49.07% | 16345 | 16345 | 16345 | 16345 |

kernel-split2.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.7363 | +18.79% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.9067 | +0.00% | -23.14% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.6089 | +32.85% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.8089 | +10.78% | -32.86% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.4208 | +53.58% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.6431 | +29.07% | -52.81% | 2041 | 2041 | 2041 | 2041 |
| 8 | 32768 | same_cube_fp16 | 5.3364 | +17.98% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.5060 | +0.00% | -21.92% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_rows_pmax | 4.0820 | +37.26% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 5.7687 | +11.33% | -41.32% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_stream_resident | 2.9191 | +55.13% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 4.4923 | +30.95% | -53.89% | 16345 | 16345 | 16345 | 16345 |

kernel-split4.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.7287 | +18.52% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8943 | +0.00% | -22.72% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.6111 | +31.67% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.8215 | +8.14% | -34.43% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.4238 | +52.61% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.6499 | +27.33% | -53.37% | 2041 | 2041 | 2041 | 2041 |
| 8 | 32768 | same_cube_fp16 | 4.9863 | +20.74% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.2911 | +0.00% | -26.17% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_rows_pmax | 3.9216 | +37.66% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 5.3760 | +14.55% | -37.09% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_stream_resident | 2.7985 | +55.52% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 4.1933 | +33.35% | -49.84% | 16345 | 16345 | 16345 | 16345 |

kernel-split5.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.5951 | +17.51% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.7215 | +0.00% | -21.23% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.4968 | +31.14% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.6553 | +9.18% | -31.90% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.3436 | +52.37% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.5290 | +26.67% | -53.96% | 2041 | 2041 | 2041 | 2041 |
| 8 | 32768 | same_cube_fp16 | 4.9073 | +19.07% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.0637 | +0.00% | -23.56% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_rows_pmax | 3.7855 | +37.57% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 5.2340 | +13.68% | -38.26% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_stream_resident | 2.7111 | +55.29% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 4.1404 | +31.72% | -52.72% | 16345 | 16345 | 16345 | 16345 |

kernel-split8.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.7138 | +20.55% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8985 | +0.00% | -25.87% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.5959 | +33.68% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.7988 | +11.09% | -34.06% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.4100 | +54.37% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.6471 | +27.97% | -57.85% | 2041 | 2041 | 2041 | 2041 |
| 8 | 32768 | same_cube_fp16 | 4.9558 | +19.91% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 6.1881 | +0.00% | -24.86% | 16345 | 16345 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_rows_pmax | 3.9450 | +36.25% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 5.4554 | +11.84% | -38.29% | 16345 | 16345 | 16345 | 16345 |
| 8 | 32768 | same_cube_fp16_stream_resident | 2.7834 | +55.02% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 4.3253 | +30.10% | -55.39% | 16345 | 16345 | 16345 | 16345 |

('/models/Qwen3-1.7B', 1, 2048, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 52.349 | 52.351 | 226.408 | 279.174 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 57.698 | 57.700 | 185.078 | 242.778 | +13.04% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 54.539 | 54.540 | 198.795 | 253.335 | +9.26% | -7.41% | 3/3 | int8_compute_active | 93.3% | 3554 | 3554 | verified |

('/models/Qwen3-1.7B', 1, 4096, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 89.587 | 89.589 | 229.216 | 317.730 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 89.496 | 89.498 | 205.778 | 295.460 | +7.01% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 91.649 | 91.651 | 231.592 | 323.387 | -1.78% | -12.54% | 3/3 | int8_compute_active | 96.6% | 7139 | 7139 | verified |

('/models/Qwen3-1.7B', 1, 8192, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 195.728 | 195.730 | 242.138 | 437.329 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 200.693 | 200.696 | 250.930 | 451.530 | -3.25% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 204.129 | 204.132 | 296.118 | 511.117 | -16.87% | -18.01% | 3/3 | int8_compute_active | 98.3% | 14307 | 14307 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

Times are milliseconds. Positive reduction means lower latency.

kernel-gqa7-split5.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.3193 | +24.42% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.4224 | +0.00% | -32.30% | 1023 | 1023 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.1978 | +53.18% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.3386 | +19.84% | -71.19% | 1023 | 1023 | 1023 | 1023 |
| 1 | 32768 | same_cube_fp16_dual | 0.1944 | +53.99% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_dual | 0.2737 | +35.21% | -40.80% | 1023 | 1023 | 1023 | 1023 |
| 1 | 32768 | same_cube_fp16_dual_resident | 0.1910 | +54.78% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_dual_resident | 0.2723 | +35.52% | -42.57% | 1023 | 1023 | 1023 | 1023 |
| 8 | 32768 | same_cube_fp16 | 2.5252 | +26.67% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 3.4438 | +0.00% | -36.38% | 8175 | 8175 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_stream_resident | 1.4285 | +58.52% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 2.5662 | +25.48% | -79.64% | 8175 | 8175 | 8175 | 8175 |
| 8 | 32768 | same_cube_fp16_dual | 1.4816 | +56.98% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_dual | 2.0119 | +41.58% | -35.79% | 8175 | 8175 | 8175 | 8175 |
| 8 | 32768 | same_cube_fp16_dual_resident | 1.3799 | +59.93% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_dual_resident | 2.0424 | +40.69% | -48.02% | 8175 | 8175 | 8175 | 8175 |

kernel-gqa7-split8.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32768 | same_cube_fp16 | 0.3897 | +26.03% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.5269 | +0.00% | -35.18% | 1023 | 1023 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_stream_resident | 0.2410 | +54.26% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_stream_resident | 0.4153 | +21.17% | -72.34% | 1023 | 1023 | 1023 | 1023 |
| 1 | 32768 | same_cube_fp16_dual | 0.2409 | +54.28% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_dual | 0.3356 | +36.30% | -39.33% | 1023 | 1023 | 1023 | 1023 |
| 1 | 32768 | same_cube_fp16_dual_resident | 0.2327 | +55.84% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_dual_resident | 0.3350 | +36.41% | -43.98% | 1023 | 1023 | 1023 | 1023 |
| 8 | 32768 | same_cube_fp16 | 2.6250 | +25.09% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv | 3.5043 | +0.00% | -33.50% | 8175 | 8175 | 0 | 0 |
| 8 | 32768 | same_cube_fp16_stream_resident | 1.4997 | +57.20% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_stream_resident | 2.6146 | +25.39% | -74.35% | 8175 | 8175 | 8175 | 8175 |
| 8 | 32768 | same_cube_fp16_dual | 1.5202 | +56.62% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_dual | 2.0607 | +41.20% | -35.56% | 8175 | 8175 | 8175 | 8175 |
| 8 | 32768 | same_cube_fp16_dual_resident | 1.4343 | +59.07% | n/a | 0 | 0 | 0 | 0 |
| 8 | 32768 | selected_int8_pair_qk_pv_dual_resident | 2.0783 | +40.69% | -44.90% | 8175 | 8175 | 8175 | 8175 |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1517.826 | 1517.828 | 290.449 | 1807.903 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1532.599 | 1532.601 | 438.464 | 1971.374 | -9.04% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1542.260 | 1542.265 | 531.213 | 2073.956 | -14.72% | -21.15% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1527.049 | 1527.052 | 462.262 | 1985.087 | -9.80% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1540.687 | 1540.690 | 605.234 | 2144.939 | -18.64% | -30.93% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

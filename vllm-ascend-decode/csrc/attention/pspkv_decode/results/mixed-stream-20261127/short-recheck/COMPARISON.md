Times are milliseconds. Positive reduction means lower latency.

kernel-mixed.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 512 | same_cube_fp16 | 0.1216 | +7.73% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv | 0.1318 | +0.00% | -8.38% | 64 | 64 | 0 | 0 |
| 8 | 512 | same_cube_fp16_rows_pmax | 0.1089 | +17.40% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_rows_pmax | 0.1199 | +9.01% | -10.16% | 64 | 64 | 64 | 64 |
| 8 | 512 | same_cube_fp16_stream | 0.0875 | +33.65% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_stream | 0.0992 | +24.74% | -13.42% | 64 | 64 | 64 | 64 |
| 8 | 512 | same_cube_fp16_stream_resident | 0.0867 | +34.21% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_stream_resident | 0.1033 | +21.60% | -19.16% | 64 | 64 | 64 | 64 |

kernel-random.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 512 | same_cube_fp16 | 0.1200 | +13.87% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv | 0.1393 | +0.00% | -16.10% | 255 | 255 | 0 | 0 |
| 8 | 512 | same_cube_fp16_rows_pmax | 0.1067 | +23.43% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_rows_pmax | 0.1294 | +7.09% | -21.34% | 255 | 255 | 255 | 255 |
| 8 | 512 | same_cube_fp16_stream | 0.0872 | +37.40% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_stream | 0.1129 | +18.95% | -29.47% | 255 | 255 | 255 | 255 |
| 8 | 512 | same_cube_fp16_stream_resident | 0.0841 | +39.66% | n/a | 0 | 0 | 0 | 0 |
| 8 | 512 | selected_int8_pair_qk_pv_stream_resident | 0.1147 | +17.67% | -36.44% | 255 | 255 | 255 | 255 |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.796 | 80.804 | 256.919 | 337.362 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 81.272 | 81.281 | 246.826 | 328.107 | +2.74% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 83.289 | 83.297 | 272.941 | 356.239 | -5.60% | -10.58% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 81.790 | 81.798 | 267.541 | 349.499 | -3.60% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 83.065 | 83.073 | 295.302 | 378.550 | -12.21% | -10.38% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

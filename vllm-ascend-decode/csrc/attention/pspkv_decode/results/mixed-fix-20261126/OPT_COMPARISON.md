Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 53.468 | 53.470 | 223.190 | 276.126 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 53.526 | 53.528 | 169.377 | 222.905 | +19.27% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 52.984 | 52.987 | 170.745 | 223.732 | +18.97% | -0.81% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1519.059 | 1519.062 | 290.443 | 1809.505 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1534.974 | 1534.976 | 724.848 | 2260.620 | -24.93% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1544.398 | 1544.401 | 904.304 | 2449.079 | -35.35% | -24.76% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.190 | 80.197 | 258.057 | 338.226 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 80.858 | 80.865 | 276.720 | 357.672 | -5.75% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 82.385 | 82.393 | 300.636 | 383.222 | -13.30% | -8.64% | 3/3 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12634.454 | 12634.464 | 1404.282 | 14038.746 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12856.435 | 12856.446 | 4004.856 | 16854.832 | -20.06% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12882.460 | 12882.470 | 5188.615 | 18077.057 | -28.77% | -29.56% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

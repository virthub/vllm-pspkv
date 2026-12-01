Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1491.506 | 1491.512 | 290.289 | 1781.511 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1476.435 | 1476.439 | 439.757 | 1916.196 | -7.56% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1482.453 | 1482.456 | 502.710 | 1984.662 | -11.40% | -14.32% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_int8 | 1478.354 | 1478.357 | 505.318 | 1983.674 | -11.35% | n/a | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12539.013 | 12539.025 | 1406.781 | 13934.476 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12511.313 | 12511.324 | 2507.031 | 15018.355 | -7.78% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12630.131 | 12630.140 | 3028.875 | 15659.015 | -12.38% | -20.82% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_int8 | 12635.244 | 12635.254 | 3065.016 | 15704.143 | -12.70% | n/a | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

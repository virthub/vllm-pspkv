Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1494.169 | 1494.172 | 293.907 | 1789.480 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_int8 | 1495.242 | 1495.246 | 334.416 | 1830.048 | -2.27% | n/a | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_int8 | 1494.608 | 1494.612 | 340.928 | 1836.551 | -2.63% | n/a | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12749.985 | 12749.998 | 1417.687 | 14167.117 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_int8 | 12631.637 | 12631.648 | 1651.042 | 14282.690 | -0.82% | n/a | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_int8 | 12680.582 | 12680.593 | 1693.378 | 14372.509 | -1.45% | n/a | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

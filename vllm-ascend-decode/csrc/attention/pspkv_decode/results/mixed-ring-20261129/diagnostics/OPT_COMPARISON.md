Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1478.567 | 1478.570 | 291.980 | 1769.698 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1470.511 | 1470.513 | 398.413 | 1868.716 | -5.60% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1477.650 | 1477.654 | 340.259 | 1817.913 | -2.72% | +14.60% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_int8 | 1474.191 | 1474.194 | 344.691 | 1818.884 | -2.78% | n/a | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12471.376 | 12471.387 | 1403.799 | 13875.186 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12464.279 | 12464.292 | 2173.360 | 14636.764 | -5.49% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12614.379 | 12614.410 | 1694.498 | 14306.773 | -3.11% | +22.03% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_int8 | 12518.163 | 12518.178 | 1730.127 | 14247.689 | -2.68% | n/a | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

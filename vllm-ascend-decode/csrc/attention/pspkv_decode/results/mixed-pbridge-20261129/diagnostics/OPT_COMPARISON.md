Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1485.437 | 1485.440 | 292.225 | 1775.649 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1474.974 | 1474.977 | 401.836 | 1877.739 | -5.75% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1480.682 | 1480.685 | 342.421 | 1822.997 | -2.67% | +14.79% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_int8 | 1481.527 | 1481.530 | 374.731 | 1856.261 | -4.54% | n/a | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12677.271 | 12677.281 | 1393.424 | 14070.705 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12547.822 | 12547.834 | 2187.944 | 14722.137 | -4.63% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12626.993 | 12627.007 | 1728.062 | 14352.646 | -2.00% | +21.02% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_int8 | 12580.466 | 12580.481 | 1974.811 | 14553.689 | -3.43% | n/a | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

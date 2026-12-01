Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1496.190 | 1496.193 | 289.930 | 1786.122 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1492.815 | 1492.818 | 399.737 | 1893.203 | -6.00% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1493.422 | 1493.424 | 326.699 | 1819.891 | -1.89% | +18.27% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_int8 | 1491.432 | 1491.434 | 340.057 | 1831.185 | -2.52% | n/a | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12738.451 | 12738.462 | 1411.077 | 14149.539 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12644.341 | 12644.352 | 2186.557 | 14834.133 | -4.84% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12809.204 | 12809.218 | 1586.557 | 14395.774 | -1.74% | +27.44% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_int8 | 12705.758 | 12705.769 | 1692.411 | 14396.703 | -1.75% | n/a | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

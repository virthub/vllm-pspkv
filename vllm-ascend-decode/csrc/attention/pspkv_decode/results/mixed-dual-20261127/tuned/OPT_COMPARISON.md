Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1517.826 | 1517.828 | 290.449 | 1807.903 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1532.599 | 1532.601 | 438.464 | 1971.374 | -9.04% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1542.260 | 1542.265 | 531.213 | 2073.956 | -14.72% | -21.15% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1527.049 | 1527.052 | 462.262 | 1985.087 | -9.80% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1540.687 | 1540.690 | 605.234 | 2144.939 | -18.64% | -30.93% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

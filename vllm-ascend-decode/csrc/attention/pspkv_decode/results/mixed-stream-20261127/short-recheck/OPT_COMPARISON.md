Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.796 | 80.804 | 256.919 | 337.362 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 81.272 | 81.281 | 246.826 | 328.107 | +2.74% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 83.289 | 83.297 | 272.941 | 356.239 | -5.60% | -10.58% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 81.790 | 81.798 | 267.541 | 349.499 | -3.60% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 83.065 | 83.073 | 295.302 | 378.550 | -12.21% | -10.38% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

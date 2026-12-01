Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 4096, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 90.006 | 90.007 | 245.819 | 335.826 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 90.144 | 90.147 | 205.446 | 295.541 | +12.00% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 92.410 | 92.413 | 222.558 | 315.044 | +6.19% | -8.33% | 3/3 | int8_compute_active | 96.6% | 7139 | 7139 | verified |

('/models/Qwen3-1.7B', 1, 8192, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 195.623 | 195.625 | 230.801 | 426.628 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 199.679 | 199.681 | 246.840 | 446.356 | -4.62% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 203.969 | 203.971 | 276.431 | 479.725 | -12.45% | -11.99% | 3/3 | int8_compute_active | 98.3% | 14307 | 14307 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

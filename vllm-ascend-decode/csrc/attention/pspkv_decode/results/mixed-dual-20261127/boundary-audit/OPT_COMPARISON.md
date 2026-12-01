Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 4096, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 89.462 | 89.465 | 263.332 | 352.454 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 89.858 | 89.860 | 205.680 | 296.051 | +16.00% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 91.423 | 91.425 | 223.146 | 314.369 | +10.81% | -8.49% | 5/5 | int8_compute_active | 96.6% | 7139 | 7139 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

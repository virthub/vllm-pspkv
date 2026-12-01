Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 2048, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 52.349 | 52.351 | 226.408 | 279.174 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 57.698 | 57.700 | 185.078 | 242.778 | +13.04% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 54.539 | 54.540 | 198.795 | 253.335 | +9.26% | -7.41% | 3/3 | int8_compute_active | 93.3% | 3554 | 3554 | verified |

('/models/Qwen3-1.7B', 1, 4096, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 89.587 | 89.589 | 229.216 | 317.730 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 89.496 | 89.498 | 205.778 | 295.460 | +7.01% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 91.649 | 91.651 | 231.592 | 323.387 | -1.78% | -12.54% | 3/3 | int8_compute_active | 96.6% | 7139 | 7139 | verified |

('/models/Qwen3-1.7B', 1, 8192, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 195.728 | 195.730 | 242.138 | 437.329 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 200.693 | 200.696 | 250.930 | 451.530 | -3.25% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 204.129 | 204.132 | 296.118 | 511.117 | -16.87% | -18.01% | 3/3 | int8_compute_active | 98.3% | 14307 | 14307 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

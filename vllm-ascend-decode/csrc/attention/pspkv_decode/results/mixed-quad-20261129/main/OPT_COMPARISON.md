Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 58.221 | 58.223 | 245.753 | 303.976 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_int8 | 53.888 | 53.890 | 175.782 | 229.650 | +24.45% | n/a | 5/5 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_int8 | 54.681 | 54.683 | 174.755 | 229.837 | +24.39% | n/a | 5/5 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1481.130 | 1481.134 | 291.173 | 1772.307 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1470.719 | 1470.726 | 401.761 | 1875.036 | -5.80% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1481.269 | 1481.271 | 375.688 | 1856.959 | -4.78% | +6.49% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1472.199 | 1472.202 | 402.458 | 1874.660 | -5.78% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1478.547 | 1478.549 | 415.067 | 1893.975 | -6.86% | -3.13% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 81.625 | 81.633 | 254.920 | 336.345 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_int8 | 78.623 | 78.631 | 266.062 | 344.994 | -2.57% | n/a | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_int8 | 78.861 | 78.870 | 264.592 | 343.501 | -2.13% | n/a | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12609.452 | 12609.464 | 1428.433 | 14019.440 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12736.971 | 12736.984 | 2176.295 | 14915.735 | -6.39% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12669.016 | 12669.028 | 1977.136 | 14641.038 | -4.43% | +9.15% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12520.974 | 12520.987 | 2194.553 | 14712.324 | -4.94% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12665.554 | 12665.568 | 2337.254 | 15019.281 | -7.13% | -6.50% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

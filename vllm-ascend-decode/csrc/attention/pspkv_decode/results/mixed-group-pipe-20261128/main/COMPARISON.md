Times are milliseconds. Positive reduction means lower latency.

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 51.912 | 51.914 | 228.721 | 280.635 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 49.804 | 49.805 | 169.414 | 219.195 | +21.89% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 50.980 | 50.982 | 172.806 | 223.788 | +20.26% | -2.00% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 53.198 | 53.201 | 167.167 | 220.047 | +21.59% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 53.729 | 53.731 | 168.033 | 221.764 | +20.98% | -0.52% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1469.784 | 1469.789 | 289.409 | 1758.631 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1464.575 | 1464.577 | 416.292 | 1882.639 | -7.05% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1472.001 | 1472.006 | 429.945 | 1904.200 | -8.28% | -3.28% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1459.082 | 1459.085 | 412.780 | 1871.865 | -6.44% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1467.625 | 1467.628 | 438.188 | 1906.093 | -8.38% | -6.16% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.214 | 80.222 | 236.691 | 316.965 | +0.00% | n/a | 5/5 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 75.710 | 75.719 | 249.521 | 325.240 | -2.61% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 77.928 | 77.935 | 260.332 | 338.585 | -6.82% | -4.33% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 75.830 | 75.838 | 254.402 | 340.069 | -7.29% | +0.00% | 5/5 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 78.000 | 78.009 | 265.740 | 343.890 | -8.49% | -4.46% | 5/5 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12182.834 | 12182.899 | 1394.626 | 13574.860 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12175.115 | 12175.125 | 2315.232 | 14490.358 | -6.74% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12254.478 | 12254.489 | 2457.952 | 14712.441 | -8.38% | -6.16% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12194.333 | 12194.342 | 2309.958 | 14504.301 | -6.85% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12232.188 | 12232.202 | 2545.354 | 14779.607 | -8.87% | -10.19% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

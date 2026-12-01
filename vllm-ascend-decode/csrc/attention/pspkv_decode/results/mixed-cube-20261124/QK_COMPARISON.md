Times are milliseconds. Positive reduction means lower latency; medians of measured rounds.

Matched custom FP16 controls isolate quantization cost. Stock controls measure the complete attention path. TTFT is the first request's CPU-visible token; prefill is the all-first-token barrier. Separate medians of phases need not sum to the total median.

matched-cube-g2.json (old Cube; FP16 math in both paths)

| B | Input | FP16 KV | INT8 KV | Reduction |
| --- | --- | --- | --- | --- |
| 1 | 512 | 0.0341 | 0.0377 | -10.45% |
| 1 | 32768 | 0.3124 | 0.3180 | -1.78% |
| 1 | 131072 | 1.1636 | 1.1567 | +0.59% |
| 1 | 262144 | 2.2575 | 2.2705 | -0.58% |
| 16 | 512 | 0.1416 | 0.1616 | -14.14% |
| 64 | 512 | 0.4722 | 0.5458 | -15.58% |
| 16 | 32768 | 3.8343 | 3.8183 | +0.42% |
| 8 | 131072 | 7.3438 | 7.3582 | -0.20% |

matched-cube-g7.json (old Cube; FP16 math in both paths)

| B | Input | FP16 KV | INT8 KV | Reduction |
| --- | --- | --- | --- | --- |
| 1 | 512 | 0.0349 | 0.0392 | -12.28% |
| 1 | 32768 | 0.1799 | 0.1853 | -2.95% |
| 1 | 131072 | 0.6182 | 0.6207 | -0.41% |
| 1 | 262144 | 1.2032 | 1.2097 | -0.54% |
| 16 | 512 | 0.1083 | 0.1237 | -14.25% |
| 64 | 512 | 0.3357 | 0.3846 | -14.55% |
| 16 | 32768 | 2.0302 | 2.0519 | -1.07% |
| 8 | 131072 | 3.8699 | 3.8872 | -0.45% |

final-mixed-kernel-g2.json (attention only; synthetic page mixture)

| B | Input | FP16 Cube | Selected / FP16 QK | Selected / INT8 QK(+PV), paired if enabled | Stock FP16 | vs FP16 Cube | vs FP16 QK | INT8 pages/heads | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0407 | 0.0415 | 0.0416 | 0.0279 | -2.24% | -0.35% | 8 | 8 | 0 |
| 1 | 32768 | 0.7058 | 0.7524 | 0.7343 | 0.1166 | -4.03% | +2.41% | 512 | 512 | 0 |
| 1 | 131072 | 2.9664 | 3.0610 | 3.0371 | 0.6149 | -2.38% | +0.78% | 2048 | 2048 | 0 |
| 1 | 262144 | 5.7644 | 6.1078 | 5.8167 | 1.1266 | -0.91% | +4.77% | 4096 | 4096 | 0 |
| 16 | 512 | 0.2446 | 0.2579 | 0.2490 | 0.0569 | -1.76% | +3.46% | 128 | 128 | 0 |
| 64 | 512 | 0.8933 | 0.9140 | 0.8942 | 0.1060 | -0.10% | +2.16% | 512 | 506 | 0 |
| 16 | 32768 | 9.4531 | 10.3277 | 9.8317 | 2.2085 | -4.01% | +4.80% | 8192 | 8192 | 0 |
| 8 | 131072 | 19.4861 | 20.4310 | 19.8801 | 4.5257 | -2.02% | +2.70% | 16384 | 16384 | 0 |

final-mixed-kernel-g7.json (attention only; synthetic page mixture)

| B | Input | FP16 Cube | Selected / FP16 QK | Selected / INT8 QK(+PV), paired if enabled | Stock FP16 | vs FP16 Cube | vs FP16 QK | INT8 pages/heads | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0421 | 0.0432 | 0.0430 | 0.0237 | -2.22% | +0.43% | 4 | 4 | 0 |
| 1 | 32768 | 0.3850 | 0.4141 | 0.4138 | 0.0834 | -7.47% | +0.08% | 256 | 256 | 0 |
| 1 | 131072 | 1.5213 | 1.6266 | 1.5657 | 0.3399 | -2.92% | +3.74% | 1024 | 1024 | 0 |
| 1 | 262144 | 3.0294 | 3.2373 | 3.2091 | 0.5954 | -5.93% | +0.87% | 2048 | 2048 | 0 |
| 16 | 512 | 0.1874 | 0.1939 | 0.1912 | 0.0475 | -2.01% | +1.39% | 64 | 64 | 0 |
| 64 | 512 | 0.6401 | 0.6538 | 0.6613 | 0.0789 | -3.32% | -1.16% | 256 | 252 | 0 |
| 16 | 32768 | 5.1234 | 5.3967 | 5.2950 | 1.1458 | -3.35% | +1.88% | 4096 | 4096 | 0 |
| 8 | 131072 | 10.2747 | 10.9745 | 10.7595 | 2.2431 | -4.72% | +1.96% | 8192 | 8192 | 0 |

('/models/Qwen3-1.7B', 512, 1, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 47.606 | 47.609 | 167.179 | 216.416 | +32.36% | +29.32% | -1.80% |
| cube_int8 | 52.796 | 52.799 | 168.093 | 237.189 | +31.99% | +22.54% | -2.36% |
| cube_plain_fp16 | 53.103 | 53.105 | 164.225 | 217.455 | +33.56% | +28.99% | +0.00% |
| native | 59.036 | 59.038 | 247.174 | 306.212 | +0.00% | +0.00% | -50.51% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 254 | 866 | 0 | 0 | 0 | 3/3 | True |
| cube_int8 | 254 | 866 | 35 | 831 | 0 | 3/3 | True |
| cube_plain_fp16 | 1120 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 512, 8, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 95.055 | 95.063 | 298.375 | 393.439 | -22.95% | -21.52% | -4.04% |
| cube_int8 | 96.647 | 96.657 | 303.189 | 399.406 | -24.93% | -23.36% | -5.72% |
| cube_plain_fp16 | 93.721 | 93.728 | 286.793 | 380.514 | -18.18% | -17.52% | +0.00% |
| native | 81.032 | 81.039 | 242.683 | 323.773 | +0.00% | +0.00% | +15.38% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 2024 | 6936 | 0 | 0 | 0 | 3/3 | True |
| cube_int8 | 2024 | 6936 | 288 | 6648 | 0 | 3/3 | True |
| cube_plain_fp16 | 8960 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 32768, 1, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 1588.124 | 1588.127 | 856.714 | 2444.841 | -201.38% | -39.31% | -10.92% |
| cube_int8 | 1590.080 | 1590.085 | 906.484 | 2497.621 | -218.89% | -42.31% | -17.36% |
| cube_plain_fp16 | 1578.300 | 1578.303 | 772.399 | 2351.512 | -171.72% | -33.99% | +0.00% |
| native | 1471.034 | 1471.036 | 284.262 | 1754.998 | +0.00% | +0.00% | +63.20% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 253 | 57315 | 0 | 0 | 0 | 3/3 | True |
| cube_int8 | 253 | 57315 | 227 | 57088 | 0 | 3/3 | True |
| cube_plain_fp16 | 57568 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 32768, 8, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 13424.660 | 13424.675 | 4969.055 | 18398.093 | -236.58% | -35.09% | -12.15% |
| cube_int8 | 13423.947 | 13423.962 | 5322.594 | 18746.556 | -260.52% | -37.65% | -20.13% |
| cube_plain_fp16 | 13312.794 | 13312.807 | 4430.794 | 17748.589 | -200.12% | -30.32% | +0.00% |
| native | 12215.355 | 12215.366 | 1476.348 | 13618.753 | +0.00% | +0.00% | +66.68% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 2024 | 458520 | 0 | 0 | 0 | 3/3 | True |
| cube_int8 | 2024 | 458520 | 1816 | 456704 | 0 | 3/3 | True |
| cube_plain_fp16 | 460544 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

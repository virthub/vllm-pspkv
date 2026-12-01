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

fixed-pair-kernel-g2.json (attention only; Gaussian K/V)

| B | Input | FP16 Cube | Selected / FP16 QK | Selected / INT8 QK(+PV), paired if enabled | Stock FP16 | vs FP16 Cube | vs FP16 QK | INT8 pages/heads | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0394 | 0.0419 | 0.0418 | 0.0265 | -6.04% | +0.31% | 32 | 32 | 32 |
| 1 | 32768 | 0.7046 | 0.7903 | 0.8668 | 0.1130 | -23.01% | -9.67% | 2041 | 2041 | 2041 |
| 1 | 131072 | 2.8609 | 3.3031 | 3.6420 | 0.6132 | -27.30% | -10.26% | 8175 | 8175 | 8175 |
| 16 | 512 | 0.2425 | 0.2634 | 0.2752 | 0.0522 | -13.50% | -4.47% | 510 | 510 | 510 |
| 16 | 32768 | 9.5812 | 11.1087 | 12.0908 | 2.2029 | -26.19% | -8.84% | 32692 | 32692 | 32692 |
| 8 | 131072 | 19.9026 | 22.2235 | 24.8184 | 4.4913 | -24.70% | -11.68% | 65394 | 65394 | 65394 |

| B | Input | Single QK | Single QK+PV | Paired QK | Paired QK+PV |
| --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0394 | 0.0452 | 0.0420 | 0.0418 |
| 1 | 32768 | 0.7724 | 1.0022 | 0.7977 | 0.8668 |
| 1 | 131072 | 3.1426 | 4.1995 | 3.2203 | 3.6420 |
| 16 | 512 | 0.2554 | 0.3050 | 0.2648 | 0.2752 |
| 16 | 32768 | 10.2522 | 13.6615 | 10.8099 | 12.0908 |
| 8 | 131072 | 20.6341 | 27.8096 | 22.1678 | 24.8184 |

('/models/Qwen3-1.7B', 512, 1, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 55.666 | 55.668 | 171.184 | 227.485 | +27.22% | +20.59% | -2.18% |
| cube_int8_pair_pv | 53.598 | 53.600 | 170.705 | 224.211 | +27.42% | +21.73% | -1.89% |
| cube_plain_fp16 | 51.315 | 51.317 | 167.530 | 218.848 | +28.77% | +23.60% | +0.00% |
| native | 51.901 | 51.903 | 235.209 | 286.467 | +0.00% | +0.00% | -40.40% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 254 | 866 | 35 | 831 | 0 | 3/3 | True |
| cube_int8_pair_pv | 254 | 866 | 866 | 0 | 866 | 3/3 | True |
| cube_plain_fp16 | 1120 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 512, 8, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 95.147 | 95.155 | 308.558 | 403.713 | -16.29% | -16.37% | -8.76% |
| cube_int8_pair_pv | 96.434 | 96.443 | 306.840 | 403.283 | -15.64% | -16.25% | -8.15% |
| cube_plain_fp16 | 93.913 | 93.922 | 283.715 | 377.648 | -6.93% | -8.86% | +0.00% |
| native | 81.572 | 81.580 | 265.335 | 346.915 | +0.00% | +0.00% | +6.48% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 2024 | 6936 | 288 | 6648 | 0 | 3/3 | True |
| cube_int8_pair_pv | 2024 | 6936 | 6936 | 0 | 6936 | 3/3 | True |
| cube_plain_fp16 | 8960 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 32768, 1, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 1597.108 | 1597.114 | 913.405 | 2513.761 | -214.21% | -42.43% | -16.18% |
| cube_int8_pair_pv | 1597.641 | 1597.646 | 945.142 | 2540.855 | -225.13% | -43.97% | -20.22% |
| cube_plain_fp16 | 1582.961 | 1582.966 | 786.198 | 2366.307 | -170.45% | -34.08% | +0.00% |
| native | 1474.196 | 1474.199 | 290.698 | 1764.898 | +0.00% | +0.00% | +63.02% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 253 | 57315 | 227 | 57088 | 0 | 3/3 | True |
| cube_int8_pair_pv | 253 | 57315 | 57315 | 0 | 57315 | 3/3 | True |
| cube_plain_fp16 | 57568 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 32768, 8, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 13756.632 | 13756.644 | 5387.010 | 19136.236 | -283.14% | -35.68% | -22.22% |
| cube_int8_pair_pv | 13853.598 | 13853.609 | 5451.361 | 19304.751 | -287.72% | -36.88% | -23.68% |
| cube_plain_fp16 | 13729.504 | 13729.514 | 4407.643 | 18136.620 | -213.49% | -28.60% | +0.00% |
| native | 12641.563 | 12641.577 | 1406.000 | 14103.512 | +0.00% | +0.00% | +68.10% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8 | 2024 | 458520 | 1816 | 456704 | 0 | 3/3 | True |
| cube_int8_pair_pv | 2024 | 458520 | 458520 | 0 | 458520 | 3/3 | True |
| cube_plain_fp16 | 460544 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

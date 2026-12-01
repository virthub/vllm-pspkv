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

pair-kernel-g2.json (attention only; Gaussian K/V)

| B | Input | FP16 Cube | Selected / FP16 QK | Selected / INT8 QK(+PV), paired if enabled | Stock FP16 | vs FP16 Cube | vs FP16 QK | INT8 pages/heads | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0400 | 0.0427 | 0.0441 | 0.0283 | -10.32% | -3.34% | 32 | 32 | 32 |
| 1 | 32768 | 0.7161 | 0.8071 | 0.9810 | 0.1189 | -36.99% | -21.54% | 2041 | 2041 | 2041 |
| 1 | 131072 | 2.8889 | 3.3226 | 3.9609 | 0.6223 | -37.11% | -19.21% | 8175 | 8175 | 8175 |
| 16 | 512 | 0.2455 | 0.2619 | 0.2947 | 0.0552 | -20.00% | -12.52% | 510 | 510 | 510 |
| 16 | 32768 | 9.7709 | 11.1535 | 13.2742 | 2.2097 | -35.85% | -19.01% | 32692 | 32692 | 32692 |
| 8 | 131072 | 19.8906 | 22.2964 | 26.3489 | 4.5174 | -32.47% | -18.18% | 65394 | 65394 | 65394 |

| B | Input | Single QK | Single QK+PV | Paired QK | Paired QK+PV |
| --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0413 | 0.0467 | 0.0421 | 0.0441 |
| 1 | 32768 | 0.7952 | 1.0016 | 0.8377 | 0.9810 |
| 1 | 131072 | 3.1979 | 4.1522 | 3.3621 | 3.9609 |
| 16 | 512 | 0.2583 | 0.3067 | 0.2667 | 0.2947 |
| 16 | 32768 | 10.4845 | 13.9629 | 11.3750 | 13.2742 |
| 8 | 131072 | 21.4611 | 27.5609 | 22.1154 | 26.3489 |

pair-kernel-g7.json (attention only; Gaussian K/V)

| B | Input | FP16 Cube | Selected / FP16 QK | Selected / INT8 QK(+PV), paired if enabled | Stock FP16 | vs FP16 Cube | vs FP16 QK | INT8 pages/heads | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0375 | 0.0381 | 0.0398 | 0.0231 | -6.24% | -4.66% | 16 | 16 | 16 |
| 1 | 32768 | 0.3881 | 0.4392 | 0.5613 | 0.0802 | -44.62% | -27.81% | 1023 | 1023 | 1023 |
| 1 | 131072 | 1.5624 | 1.6313 | 2.1886 | 0.3355 | -40.08% | -34.16% | 4086 | 4086 | 4086 |
| 16 | 512 | 0.1786 | 0.1913 | 0.2178 | 0.0453 | -21.94% | -13.84% | 256 | 256 | 256 |
| 16 | 32768 | 5.0349 | 5.6999 | 7.4274 | 1.1401 | -47.52% | -30.31% | 16351 | 16351 | 16351 |
| 8 | 131072 | 9.7631 | 11.1253 | 15.2015 | 2.2526 | -55.70% | -36.64% | 32696 | 32696 | 32696 |

| B | Input | Single QK | Single QK+PV | Paired QK | Paired QK+PV |
| --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0376 | 0.0403 | 0.0412 | 0.0398 |
| 1 | 32768 | 0.4287 | 0.5727 | 0.4770 | 0.5613 |
| 1 | 131072 | 1.6872 | 2.2473 | 1.7764 | 2.1886 |
| 16 | 512 | 0.1912 | 0.2209 | 0.2002 | 0.2178 |
| 16 | 32768 | 5.6882 | 7.6822 | 6.1422 | 7.4274 |
| 8 | 131072 | 11.4796 | 15.1569 | 12.0208 | 15.2015 |

('/models/Qwen3-1.7B', 32768, 1, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 1594.462 | 1594.467 | 869.248 | 2462.251 | -200.79% | -39.53% | -9.35% |
| cube_int8 | 1598.999 | 1599.001 | 928.730 | 2527.731 | -221.37% | -43.24% | -16.83% |
| cube_int8_pair | 1591.230 | 1591.236 | 886.832 | 2477.223 | -206.87% | -40.38% | -11.56% |
| cube_int8_pair_pv | 1596.141 | 1596.145 | 1044.953 | 2636.939 | -261.59% | -49.43% | -31.45% |
| cube_plain_fp16 | 1585.590 | 1585.594 | 794.928 | 2379.735 | -175.07% | -34.86% | +0.00% |
| native | 1472.656 | 1472.659 | 288.991 | 1764.621 | +0.00% | +0.00% | +63.65% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_fp16 | 253 | 57315 | 0 | 0 | 0 | 3/3 | True |
| cube_int8 | 253 | 57315 | 227 | 57088 | 0 | 3/3 | True |
| cube_int8_pair | 253 | 57315 | 57315 | 0 | 0 | 3/3 | True |
| cube_int8_pair_pv | 253 | 57315 | 57315 | 0 | 54774 | 3/3 | True |
| cube_plain_fp16 | 57568 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

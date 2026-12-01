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

pv-mixed-kernel-g2.json (attention only; synthetic page mixture)

| B | Input | FP16 Cube | Selected / FP16 QK | Selected / INT8 QK(+PV), paired if enabled | Stock FP16 | vs FP16 Cube | vs FP16 QK | INT8 pages/heads | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0393 | 0.0399 | 0.0397 | 0.0271 | -0.85% | +0.64% | 8 | 8 | 8 |
| 1 | 32768 | 0.7145 | 0.7613 | 0.7713 | 0.1181 | -7.95% | -1.32% | 512 | 512 | 512 |
| 1 | 131072 | 2.9771 | 3.0852 | 3.2635 | 0.6146 | -9.62% | -5.78% | 2048 | 2048 | 2048 |
| 1 | 262144 | 5.9690 | 6.3620 | 6.5181 | 1.1220 | -9.20% | -2.45% | 4096 | 4096 | 4096 |
| 16 | 512 | 0.2435 | 0.2535 | 0.2609 | 0.0553 | -7.17% | -2.94% | 128 | 128 | 128 |
| 64 | 512 | 0.9098 | 0.9323 | 0.9507 | 0.1061 | -4.50% | -1.97% | 512 | 506 | 512 |
| 16 | 32768 | 9.9050 | 10.6589 | 10.9350 | 2.2032 | -10.40% | -2.59% | 8192 | 8192 | 8192 |
| 8 | 131072 | 21.0983 | 21.8323 | 22.1662 | 4.5193 | -5.06% | -1.53% | 16384 | 16384 | 16384 |

pv-mixed-kernel-g7.json (attention only; synthetic page mixture)

| B | Input | FP16 Cube | Selected / FP16 QK | Selected / INT8 QK(+PV), paired if enabled | Stock FP16 | vs FP16 Cube | vs FP16 QK | INT8 pages/heads | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0382 | 0.0396 | 0.0409 | 0.0236 | -7.11% | -3.17% | 4 | 4 | 4 |
| 1 | 32768 | 0.3823 | 0.4181 | 0.4309 | 0.0787 | -12.72% | -3.08% | 256 | 256 | 256 |
| 1 | 131072 | 1.5385 | 1.6300 | 1.7577 | 0.3314 | -14.25% | -7.84% | 1024 | 1024 | 1024 |
| 1 | 262144 | 3.0325 | 3.2414 | 3.4641 | 0.5912 | -14.23% | -6.87% | 2048 | 2048 | 2048 |
| 16 | 512 | 0.1841 | 0.1915 | 0.1963 | 0.0484 | -6.63% | -2.52% | 64 | 64 | 64 |
| 64 | 512 | 0.6447 | 0.6784 | 0.6974 | 0.0787 | -8.17% | -2.80% | 256 | 252 | 256 |
| 16 | 32768 | 5.0855 | 5.3795 | 5.7293 | 1.1340 | -12.66% | -6.50% | 4096 | 4096 | 4096 |
| 8 | 131072 | 10.1644 | 10.6271 | 11.5022 | 2.2400 | -13.16% | -8.23% | 8192 | 8192 | 8192 |

('/models/Qwen3-1.7B', 512, 1, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 46.767 | 46.769 | 174.036 | 220.984 | +33.44% | +31.16% | -5.47% |
| cube_plain_fp16 | 46.620 | 46.623 | 165.008 | 211.696 | +36.90% | +34.06% | +0.00% |
| native | 59.423 | 59.426 | 261.485 | 321.027 | +0.00% | +0.00% | -58.47% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 254 | 866 | 35 | 831 | 221 | 3/3 | True |
| cube_plain_fp16 | 1120 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 512, 8, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 95.752 | 95.760 | 331.257 | 427.298 | -31.94% | -28.28% | -17.21% |
| cube_plain_fp16 | 93.168 | 93.177 | 282.630 | 376.054 | -12.57% | -12.90% | +0.00% |
| native | 82.012 | 82.021 | 251.075 | 333.096 | +0.00% | +0.00% | +11.16% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 2024 | 6936 | 288 | 6648 | 1792 | 3/3 | True |
| cube_plain_fp16 | 8960 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 32768, 1, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 1627.494 | 1627.497 | 1127.260 | 2756.635 | -294.38% | -52.84% | -42.47% |
| cube_plain_fp16 | 1618.110 | 1618.115 | 791.200 | 2412.432 | -176.81% | -33.75% | +0.00% |
| native | 1517.416 | 1517.420 | 285.829 | 1803.628 | +0.00% | +0.00% | +63.87% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 253 | 57315 | 202 | 57113 | 16149 | 3/3 | True |
| cube_plain_fp16 | 57568 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

('/models/Qwen3-1.7B', 32768, 8, 'repeat', 32)

| Mode | TTFT | Prefill barrier | Decode suffix | Total | Decode vs native | Total vs native | Decode vs FP16 Cube |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 13829.737 | 13829.749 | 6763.528 | 20603.726 | -381.19% | -47.00% | -51.34% |
| cube_plain_fp16 | 13716.081 | 13716.092 | 4469.229 | 18188.949 | -217.96% | -29.77% | +0.00% |
| native | 12608.420 | 12608.432 | 1405.580 | 14016.521 | +0.00% | +0.00% | +68.55% |

Last active decode audit; token equality compares all requests in each round.

| Mode | FP16 page-heads | INT8 page-heads | INT8 QK tiles | Q fallbacks | INT8 PV tiles | Token-equal rounds | No eager decode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cube_int8_pv | 2024 | 458520 | 1616 | 456904 | 129192 | 3/3 | True |
| cube_plain_fp16 | 460544 | 0 | 0 | 0 | 0 | 3/3 | True |
| native | n/a | n/a | n/a | n/a | n/a | control | n/a |

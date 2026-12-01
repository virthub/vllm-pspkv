Times are milliseconds. Positive reduction means lower latency.

kernel-optimized.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0412 | +8.42% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0450 | +0.00% | -9.19% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_certificate | 0.0396 | +11.98% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_certificate | 0.0415 | +7.87% | -4.67% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_controls | 0.0427 | +5.27% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_controls | 0.0450 | +0.05% | -5.51% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_pipeline | 0.0397 | +11.90% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_pipeline | 0.0415 | +7.76% | -4.69% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_cast | 0.0395 | +12.22% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_cast | 0.0421 | +6.42% | -6.61% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_all | 0.0448 | +0.47% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_all | 0.0476 | -5.62% | -6.12% | 32 | 32 | 32 | 32 |
| 1 | 32768 | same_cube_fp16 | 0.6952 | +21.53% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8860 | +0.00% | -27.44% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_certificate | 0.7060 | +20.32% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_certificate | 0.8542 | +3.59% | -21.00% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_controls | 0.6979 | +21.23% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_controls | 0.8766 | +1.06% | -25.61% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_pipeline | 0.6707 | +24.30% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_pipeline | 0.8685 | +1.97% | -29.49% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_cast | 0.7175 | +19.02% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_cast | 0.8853 | +0.08% | -23.38% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_all | 0.6745 | +23.87% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_all | 0.8440 | +4.74% | -25.14% | 2041 | 2041 | 2041 | 2041 |
| 1 | 131072 | same_cube_fp16 | 2.9320 | +20.68% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.6963 | +0.00% | -26.07% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_certificate | 2.9727 | +19.58% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_certificate | 3.6355 | +1.64% | -22.30% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_controls | 2.9708 | +19.63% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_controls | 3.7031 | -0.18% | -24.65% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_pipeline | 2.6771 | +27.57% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_pipeline | 3.4738 | +6.02% | -29.76% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_cast | 2.9665 | +19.74% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_cast | 3.6836 | +0.34% | -24.17% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_all | 2.6473 | +28.38% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_all | 3.4502 | +6.66% | -30.33% | 8175 | 8175 | 8175 | 8175 |
| 16 | 512 | same_cube_fp16 | 0.2466 | +12.08% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv | 0.2805 | +0.00% | -13.74% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_certificate | 0.2407 | +14.20% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_certificate | 0.2773 | +1.16% | -15.19% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_controls | 0.2460 | +12.32% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_controls | 0.2784 | +0.77% | -13.17% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_pipeline | 0.2354 | +16.08% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_pipeline | 0.2741 | +2.27% | -16.45% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_cast | 0.2435 | +13.19% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_cast | 0.2808 | -0.11% | -15.32% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_all | 0.2362 | +15.81% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_all | 0.2759 | +1.66% | -16.81% | 510 | 510 | 510 | 510 |
| 16 | 32768 | same_cube_fp16 | 9.9872 | +16.93% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv | 12.0229 | +0.00% | -20.38% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_certificate | 9.7342 | +19.04% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_certificate | 11.9949 | +0.23% | -23.22% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_controls | 9.5970 | +20.18% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_controls | 11.9815 | +0.34% | -24.85% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_pipeline | 8.5828 | +28.61% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_pipeline | 11.3742 | +5.40% | -32.52% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_cast | 9.7436 | +18.96% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_cast | 12.3064 | -2.36% | -26.30% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_all | 8.6624 | +27.95% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_all | 11.1087 | +7.60% | -28.24% | 32692 | 32692 | 32692 | 32692 |
| 8 | 131072 | same_cube_fp16 | 19.5469 | +20.46% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.5764 | +0.00% | -25.73% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_certificate | 19.6408 | +20.08% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_certificate | 24.9148 | -1.38% | -26.85% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_controls | 19.3349 | +21.33% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_controls | 24.2954 | +1.14% | -25.66% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_pipeline | 17.8031 | +27.56% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_pipeline | 23.0611 | +6.17% | -29.53% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_cast | 20.1863 | +17.86% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_cast | 24.8229 | -1.00% | -22.97% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_all | 17.6525 | +28.17% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_all | 23.1133 | +5.95% | -30.94% | 65394 | 65394 | 65394 | 65394 |

kernel-previous.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0392 | +12.98% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0451 | +0.00% | -14.92% | 32 | 32 | 0 | 0 |
| 1 | 32768 | same_cube_fp16 | 0.6946 | +20.58% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8747 | +0.00% | -25.92% | 2041 | 2041 | 0 | 0 |
| 1 | 131072 | same_cube_fp16 | 2.9654 | +18.90% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.6566 | +0.00% | -23.31% | 8175 | 8175 | 0 | 0 |
| 16 | 512 | same_cube_fp16 | 0.2441 | +13.23% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv | 0.2813 | +0.00% | -15.24% | 510 | 510 | 0 | 0 |
| 16 | 32768 | same_cube_fp16 | 10.0032 | +16.29% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv | 11.9493 | +0.00% | -19.45% | 32692 | 32692 | 0 | 0 |
| 8 | 131072 | same_cube_fp16 | 19.4505 | +20.40% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.4343 | +0.00% | -25.62% | 65394 | 65394 | 0 | 0 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 56.867 | 56.869 | 258.156 | 315.380 | +0.00% | n/a | 3/3 |
| optimized_fp16 | 52.847 | 52.850 | 167.639 | 220.489 | +30.09% | +0.00% | 3/3 |
| optimized_int8 | 50.107 | 50.109 | 173.320 | 224.744 | +28.74% | -3.39% | 3/3 |
| previous_fp16 | 52.692 | 52.694 | 166.926 | 219.609 | +30.37% | +0.00% | 3/3 |
| previous_int8 | 52.972 | 52.974 | 170.620 | 223.594 | +29.10% | -2.21% | 3/3 |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1517.422 | 1517.426 | 289.283 | 1807.474 | +0.00% | n/a | 3/3 |
| optimized_fp16 | 1616.923 | 1616.926 | 728.681 | 2345.606 | -29.77% | +0.00% | 3/3 |
| optimized_int8 | 1629.406 | 1629.409 | 899.626 | 2529.978 | -39.97% | -23.46% | 3/3 |
| previous_fp16 | 1620.800 | 1620.803 | 787.743 | 2408.546 | -33.25% | +0.00% | 3/3 |
| previous_int8 | 1631.059 | 1631.064 | 991.822 | 2622.886 | -45.11% | -25.91% | 3/3 |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 80.982 | 80.990 | 250.075 | 330.941 | +0.00% | n/a | 3/3 |
| optimized_fp16 | 93.951 | 93.959 | 282.317 | 376.276 | -13.70% | +0.00% | 3/3 |
| optimized_int8 | 95.769 | 95.777 | 303.542 | 399.482 | -20.71% | -7.52% | 3/3 |
| previous_fp16 | 93.929 | 93.937 | 282.307 | 376.379 | -13.73% | +0.00% | 3/3 |
| previous_int8 | 96.435 | 96.444 | 304.832 | 400.782 | -21.10% | -7.98% | 3/3 |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12609.309 | 12609.321 | 1404.818 | 14015.102 | +0.00% | n/a | 3/3 |
| optimized_fp16 | 13750.667 | 13750.678 | 4033.311 | 17778.442 | -26.85% | +0.00% | 3/3 |
| optimized_int8 | 13808.735 | 13808.749 | 5175.204 | 18985.866 | -35.47% | -28.31% | 3/3 |
| previous_fp16 | 13776.748 | 13776.759 | 4441.356 | 18217.056 | -29.98% | +0.00% | 3/3 |
| previous_int8 | 13801.942 | 13801.953 | 5457.226 | 19259.179 | -37.42% | -22.87% | 3/3 |

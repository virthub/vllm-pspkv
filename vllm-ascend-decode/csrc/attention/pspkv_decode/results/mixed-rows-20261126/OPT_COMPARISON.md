Times are milliseconds. Positive reduction means lower latency.

kernel-ablation-r2.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0399 | +7.43% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0431 | +0.00% | -8.03% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_all | 0.0360 | +16.30% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_all | 0.0389 | +9.65% | -7.94% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_rows | 0.0375 | +13.02% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_rows | 0.0386 | +10.35% | -3.06% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_query | 0.0398 | +7.66% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_query | 0.0419 | +2.77% | -5.29% | 32 | 32 | 0 | 32 |
| 1 | 512 | same_cube_fp16_rows_query | 0.0400 | +7.12% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_rows_query | 0.0432 | -0.35% | -8.05% | 32 | 32 | 0 | 32 |
| 1 | 512 | same_cube_fp16_pmax | 0.0394 | +8.59% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_pmax | 0.0419 | +2.70% | -6.44% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_rows_pmax | 0.0387 | +10.21% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_rows_pmax | 0.0415 | +3.71% | -7.24% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_codec | 0.0388 | +9.92% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_codec | 0.0421 | +2.17% | -8.60% | 32 | 32 | 0 | 32 |
| 1 | 32768 | same_cube_fp16 | 0.7032 | +18.86% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8666 | +0.00% | -23.25% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_all | 0.6533 | +24.62% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_all | 0.8479 | +2.16% | -29.79% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_rows | 0.5837 | +32.65% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows | 0.7787 | +10.15% | -33.41% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_query | 0.6620 | +23.61% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_query | 0.8234 | +4.99% | -24.39% | 2041 | 2041 | 20 | 2041 |
| 1 | 32768 | same_cube_fp16_rows_query | 0.5905 | +31.86% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_query | 0.7653 | +11.70% | -29.59% | 2041 | 2041 | 20 | 2041 |
| 1 | 32768 | same_cube_fp16_pmax | 0.6592 | +23.93% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_pmax | 0.8442 | +2.58% | -28.07% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_rows_pmax | 0.5861 | +32.37% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 0.7881 | +9.07% | -34.45% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_codec | 0.5834 | +32.68% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_codec | 0.7468 | +13.82% | -28.02% | 2041 | 2041 | 20 | 2041 |
| 1 | 131072 | same_cube_fp16 | 2.9519 | +19.60% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.6714 | +0.00% | -24.37% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_all | 2.6385 | +28.13% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_all | 3.4491 | +6.05% | -30.72% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_rows | 2.3498 | +36.00% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_rows | 3.1395 | +14.49% | -33.61% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_query | 2.6210 | +28.61% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_query | 3.3788 | +7.97% | -28.91% | 8175 | 8175 | 100 | 8175 |
| 1 | 131072 | same_cube_fp16_rows_query | 2.3103 | +37.07% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_rows_query | 3.1086 | +15.33% | -34.55% | 8175 | 8175 | 100 | 8175 |
| 1 | 131072 | same_cube_fp16_pmax | 2.6500 | +27.82% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_pmax | 3.4345 | +6.45% | -29.60% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_rows_pmax | 2.2908 | +37.60% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_rows_pmax | 3.1403 | +14.47% | -37.08% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_codec | 2.2729 | +38.09% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_codec | 3.0325 | +17.40% | -33.42% | 8175 | 8175 | 100 | 8175 |
| 16 | 512 | same_cube_fp16 | 0.2476 | +11.15% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv | 0.2787 | +0.00% | -12.55% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_all | 0.2395 | +14.09% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_all | 0.2742 | +1.62% | -14.51% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_rows | 0.2246 | +19.41% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_rows | 0.2590 | +7.07% | -15.32% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_query | 0.2425 | +12.99% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_query | 0.2754 | +1.18% | -13.58% | 510 | 510 | 9 | 510 |
| 16 | 512 | same_cube_fp16_rows_query | 0.2254 | +19.13% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_rows_query | 0.2659 | +4.60% | -17.97% | 510 | 510 | 9 | 510 |
| 16 | 512 | same_cube_fp16_pmax | 0.2416 | +13.33% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_pmax | 0.2805 | -0.63% | -16.10% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_rows_pmax | 0.2240 | +19.64% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_rows_pmax | 0.2656 | +4.73% | -18.56% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_codec | 0.2207 | +20.81% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_codec | 0.2584 | +7.30% | -17.05% | 510 | 510 | 9 | 510 |
| 16 | 32768 | same_cube_fp16 | 9.8177 | +20.06% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv | 12.2805 | +0.00% | -25.09% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_all | 8.9350 | +27.24% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_all | 11.4735 | +6.57% | -28.41% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_rows | 7.5928 | +38.17% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_rows | 10.4999 | +14.50% | -38.29% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_query | 8.7702 | +28.58% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_query | 10.9879 | +10.53% | -25.29% | 32692 | 32692 | 457 | 32692 |
| 16 | 32768 | same_cube_fp16_rows_query | 7.6405 | +37.78% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_rows_query | 10.3734 | +15.53% | -35.77% | 32692 | 32692 | 457 | 32692 |
| 16 | 32768 | same_cube_fp16_pmax | 8.9414 | +27.19% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_pmax | 11.5461 | +5.98% | -29.13% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_rows_pmax | 7.6481 | +37.72% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_rows_pmax | 10.3303 | +15.88% | -35.07% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_codec | 7.6804 | +37.46% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_codec | 10.1828 | +17.08% | -32.58% | 32692 | 32692 | 457 | 32692 |
| 8 | 131072 | same_cube_fp16 | 20.8026 | +15.90% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.7348 | +0.00% | -18.90% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_all | 18.2305 | +26.30% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_all | 22.9999 | +7.01% | -26.16% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_rows | 15.5835 | +37.00% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_rows | 20.7573 | +16.08% | -33.20% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_query | 18.4172 | +25.54% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_query | 22.8742 | +7.52% | -24.20% | 65394 | 65394 | 768 | 65394 |
| 8 | 131072 | same_cube_fp16_rows_query | 15.5984 | +36.94% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_rows_query | 20.4882 | +17.17% | -31.35% | 65394 | 65394 | 768 | 65394 |
| 8 | 131072 | same_cube_fp16_pmax | 18.4343 | +25.47% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_pmax | 23.4423 | +5.23% | -27.17% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_rows_pmax | 15.1440 | +38.77% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_rows_pmax | 21.0374 | +14.95% | -38.92% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_codec | 15.3854 | +37.80% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_codec | 20.3853 | +17.58% | -32.50% | 65394 | 65394 | 768 | 65394 |

kernel-ablation.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0392 | +0.70% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0394 | +0.00% | -0.70% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_all | 0.0390 | +1.01% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_all | 0.0388 | +1.68% | +0.68% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_rows | 0.0393 | +0.32% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_rows | 0.0413 | -4.75% | -5.09% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_adaptive | 0.0426 | -8.11% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_adaptive | 0.0462 | -17.16% | -8.37% | 32 | 32 | 0 | 29 |
| 1 | 512 | same_cube_fp16_rows_adaptive | 0.0395 | -0.04% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_rows_adaptive | 0.0430 | -9.08% | -9.04% | 32 | 32 | 0 | 29 |
| 1 | 32768 | same_cube_fp16 | 0.7217 | +18.97% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8907 | +0.00% | -23.41% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_all | 0.6839 | +23.21% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_all | 0.8636 | +3.04% | -26.27% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_rows | 0.5921 | +33.52% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows | 0.8005 | +10.12% | -35.20% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_adaptive | 0.6881 | +22.74% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_adaptive | 0.9035 | -1.44% | -31.30% | 2041 | 2041 | 20 | 1838 |
| 1 | 32768 | same_cube_fp16_rows_adaptive | 0.6105 | +31.45% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_rows_adaptive | 0.8262 | +7.23% | -35.33% | 2041 | 2041 | 20 | 1838 |
| 1 | 131072 | same_cube_fp16 | 2.9561 | +20.06% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.6978 | +0.00% | -25.09% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_all | 2.6330 | +28.79% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_all | 3.4702 | +6.15% | -31.80% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_rows | 2.2699 | +38.61% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_rows | 3.1627 | +14.47% | -39.33% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_adaptive | 2.6407 | +28.59% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_adaptive | 3.5084 | +5.12% | -32.86% | 8175 | 8175 | 100 | 7429 |
| 1 | 131072 | same_cube_fp16_rows_adaptive | 2.2448 | +39.29% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_rows_adaptive | 3.2412 | +12.35% | -44.39% | 8175 | 8175 | 100 | 7429 |
| 16 | 512 | same_cube_fp16 | 0.2412 | +13.06% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv | 0.2774 | +0.00% | -15.03% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_all | 0.2399 | +13.54% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_all | 0.2799 | -0.91% | -16.71% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_rows | 0.2226 | +19.77% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_rows | 0.2624 | +5.40% | -17.90% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_adaptive | 0.2424 | +12.63% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_adaptive | 0.2820 | -1.66% | -16.36% | 510 | 510 | 9 | 463 |
| 16 | 512 | same_cube_fp16_rows_adaptive | 0.2212 | +20.26% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_rows_adaptive | 0.2632 | +5.13% | -18.96% | 510 | 510 | 9 | 463 |
| 16 | 32768 | same_cube_fp16 | 9.6682 | +21.11% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv | 12.2550 | +0.00% | -26.76% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_all | 8.6762 | +29.20% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_all | 11.3489 | +7.39% | -30.80% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_rows | 7.6944 | +37.21% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_rows | 10.3492 | +15.55% | -34.50% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_adaptive | 9.0280 | +26.33% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_adaptive | 11.6320 | +5.08% | -28.84% | 32692 | 32692 | 457 | 29637 |
| 16 | 32768 | same_cube_fp16_rows_adaptive | 7.5227 | +38.62% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_rows_adaptive | 10.7143 | +12.57% | -42.43% | 32692 | 32692 | 457 | 29637 |
| 8 | 131072 | same_cube_fp16 | 19.3510 | +21.09% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.5227 | +0.00% | -26.73% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_all | 17.3658 | +29.18% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_all | 22.6889 | +7.48% | -30.65% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_rows | 15.1390 | +38.27% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_rows | 20.5590 | +16.16% | -35.80% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_adaptive | 17.9320 | +26.88% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_adaptive | 23.1831 | +5.46% | -29.28% | 65394 | 65394 | 768 | 59093 |
| 8 | 131072 | same_cube_fp16_rows_adaptive | 14.9123 | +39.19% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_rows_adaptive | 21.0104 | +14.32% | -40.89% | 65394 | 65394 | 768 | 59093 |

('/models/Qwen3-1.7B', 1, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 51.932 | 51.936 | 239.527 | 290.291 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 52.551 | 52.553 | 169.186 | 221.770 | +23.60% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 53.153 | 53.156 | 171.441 | 224.647 | +22.61% | -1.33% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |
| previous_fp16 | 51.591 | 51.592 | 165.607 | 218.124 | +24.86% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 54.605 | 54.608 | 171.391 | 225.999 | +22.15% | -3.49% | 3/3 | int8_compute_active | 77.3% | 866 | 866 | verified |

('/models/Qwen3-1.7B', 1, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 1514.082 | 1514.086 | 291.167 | 1805.254 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 1530.347 | 1530.352 | 645.324 | 2175.676 | -20.52% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 1543.890 | 1543.893 | 869.290 | 2413.183 | -33.68% | -34.71% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |
| previous_fp16 | 1531.643 | 1531.646 | 726.188 | 2257.921 | -25.08% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 1536.354 | 1536.357 | 902.194 | 2438.210 | -35.06% | -24.24% | 3/3 | int8_compute_active | 99.6% | 57315 | 57315 | verified |

('/models/Qwen3-1.7B', 8, 512, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 81.726 | 81.734 | 261.699 | 343.433 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 81.261 | 81.269 | 264.568 | 345.967 | -0.74% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 83.110 | 83.119 | 293.154 | 376.612 | -9.66% | -10.80% | 3/3 | int8_compute_active | 77.4% | 6936 | 6936 | verified |
| previous_fp16 | 81.270 | 81.279 | 277.268 | 359.497 | -4.68% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 83.725 | 83.734 | 303.143 | 387.316 | -12.78% | -9.33% | 3/3 | int8_compute_active | 77.4% | 6936 | 6936 | verified |

('/models/Qwen3-1.7B', 8, 32768, 32, 'repeat')

| Variant | TTFT | Prefill barrier | Decode suffix | Total | Total vs native | Decode vs same-version FP16 | Token equal rounds | Actual path | INT8 page fraction | INT8 QK | INT8 PV | Comparison validity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| native | 12591.804 | 12591.814 | 1405.289 | 13997.103 | +0.00% | n/a | 3/3 | native_fp16 | n/a | 0 | 0 | verified |
| optimized_fp16 | 12860.481 | 12860.491 | 3466.485 | 16331.706 | -16.68% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| optimized_int8 | 12916.113 | 12916.124 | 4934.312 | 17843.094 | -27.48% | -42.34% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |
| previous_fp16 | 12859.500 | 12859.512 | 4000.518 | 16861.878 | -20.47% | +0.00% | 3/3 | fp16_control | 0.0% | 0 | 0 | verified |
| previous_int8 | 12918.656 | 12918.667 | 5178.736 | 18093.977 | -29.27% | -29.45% | 3/3 | int8_compute_active | 99.6% | 458520 | 458520 | verified |

Prefill is an all-first-token barrier, not a pure device prefill timer. Path counts describe the last active decode batch. Queued, unverified or all-FP16 fallback rows retain their timings but have no quantization speedup claim.

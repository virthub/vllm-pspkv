Times are milliseconds. Positive reduction means lower latency.

kernel-optimized.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0413 | +7.66% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0448 | +0.00% | -8.30% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_certificate | 0.0408 | +8.92% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_certificate | 0.0448 | -0.11% | -9.91% | 32 | 32 | 32 | 32 |
| 1 | 512 | same_cube_fp16_controls | 0.0418 | +6.73% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_controls | 0.0464 | -3.73% | -11.22% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_pipeline | 0.0417 | +6.82% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_pipeline | 0.0441 | +1.53% | -5.68% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_cast | 0.0421 | +5.90% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_cast | 0.0447 | +0.13% | -6.14% | 32 | 32 | 0 | 0 |
| 1 | 512 | same_cube_fp16_all | 0.0419 | +6.35% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv_all | 0.0449 | -0.34% | -7.15% | 32 | 32 | 32 | 32 |
| 1 | 32768 | same_cube_fp16 | 0.7120 | +20.96% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.9009 | +0.00% | -26.52% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_certificate | 0.7172 | +20.39% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_certificate | 0.8730 | +3.09% | -21.73% | 2041 | 2041 | 2041 | 2041 |
| 1 | 32768 | same_cube_fp16_controls | 0.7135 | +20.79% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_controls | 0.8979 | +0.33% | -25.84% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_pipeline | 0.6901 | +23.40% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_pipeline | 0.9016 | -0.08% | -30.65% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_cast | 0.7271 | +19.29% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_cast | 0.8954 | +0.61% | -23.14% | 2041 | 2041 | 0 | 0 |
| 1 | 32768 | same_cube_fp16_all | 0.6864 | +23.80% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv_all | 0.8670 | +3.76% | -26.30% | 2041 | 2041 | 2041 | 2041 |
| 1 | 131072 | same_cube_fp16 | 2.9995 | +20.13% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.7553 | +0.00% | -25.20% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_certificate | 3.0364 | +19.15% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_certificate | 3.7418 | +0.36% | -23.23% | 8175 | 8175 | 8175 | 8175 |
| 1 | 131072 | same_cube_fp16_controls | 3.0489 | +18.81% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_controls | 3.7623 | -0.18% | -23.40% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_pipeline | 2.7400 | +27.04% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_pipeline | 3.5914 | +4.37% | -31.07% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_cast | 3.0588 | +18.55% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_cast | 3.7699 | -0.39% | -23.25% | 8175 | 8175 | 0 | 0 |
| 1 | 131072 | same_cube_fp16_all | 2.7522 | +26.71% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv_all | 3.5393 | +5.75% | -28.60% | 8175 | 8175 | 8175 | 8175 |
| 16 | 512 | same_cube_fp16 | 0.2466 | +12.89% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv | 0.2830 | +0.00% | -14.79% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_certificate | 0.2433 | +14.02% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_certificate | 0.2784 | +1.63% | -14.41% | 510 | 510 | 510 | 510 |
| 16 | 512 | same_cube_fp16_controls | 0.2451 | +13.41% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_controls | 0.2918 | -3.10% | -19.07% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_pipeline | 0.2401 | +15.17% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_pipeline | 0.2780 | +1.78% | -15.78% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_cast | 0.2492 | +11.94% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_cast | 0.2849 | -0.68% | -14.32% | 510 | 510 | 0 | 0 |
| 16 | 512 | same_cube_fp16_all | 0.2406 | +15.00% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv_all | 0.2775 | +1.95% | -15.34% | 510 | 510 | 510 | 510 |
| 16 | 32768 | same_cube_fp16 | 9.8315 | +18.73% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv | 12.0974 | +0.00% | -23.05% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_certificate | 9.6942 | +19.87% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_certificate | 12.0571 | +0.33% | -24.37% | 32692 | 32692 | 32692 | 32692 |
| 16 | 32768 | same_cube_fp16_controls | 9.9437 | +17.80% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_controls | 12.1190 | -0.18% | -21.88% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_pipeline | 8.7682 | +27.52% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_pipeline | 11.5616 | +4.43% | -31.86% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_cast | 9.6684 | +20.08% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_cast | 12.3867 | -2.39% | -28.11% | 32692 | 32692 | 0 | 0 |
| 16 | 32768 | same_cube_fp16_all | 8.7379 | +27.77% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv_all | 11.2046 | +7.38% | -28.23% | 32692 | 32692 | 32692 | 32692 |
| 8 | 131072 | same_cube_fp16 | 19.5808 | +20.28% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.5620 | +0.00% | -25.44% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_certificate | 19.5477 | +20.41% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_certificate | 24.2389 | +1.32% | -24.00% | 65394 | 65394 | 65394 | 65394 |
| 8 | 131072 | same_cube_fp16_controls | 19.6722 | +19.91% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_controls | 24.9607 | -1.62% | -26.88% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_pipeline | 17.6004 | +28.34% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_pipeline | 23.1346 | +5.81% | -31.44% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_cast | 19.7697 | +19.51% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_cast | 24.9897 | -1.74% | -26.40% | 65394 | 65394 | 0 | 0 |
| 8 | 131072 | same_cube_fp16_all | 17.4711 | +28.87% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv_all | 22.8876 | +6.82% | -31.00% | 65394 | 65394 | 65394 | 65394 |

kernel-previous.json

| B | Input | Mode | ms | vs same-library pair | vs matched FP16 | INT8 QK | INT8 PV | Q certificates | P certificates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | same_cube_fp16 | 0.0377 | +6.75% | n/a | 0 | 0 | 0 | 0 |
| 1 | 512 | selected_int8_pair_qk_pv | 0.0404 | +0.00% | -7.24% | 32 | 32 | 0 | 0 |
| 1 | 32768 | same_cube_fp16 | 0.6894 | +20.52% | n/a | 0 | 0 | 0 | 0 |
| 1 | 32768 | selected_int8_pair_qk_pv | 0.8674 | +0.00% | -25.81% | 2041 | 2041 | 0 | 0 |
| 1 | 131072 | same_cube_fp16 | 2.8839 | +21.34% | n/a | 0 | 0 | 0 | 0 |
| 1 | 131072 | selected_int8_pair_qk_pv | 3.6663 | +0.00% | -27.13% | 8175 | 8175 | 0 | 0 |
| 16 | 512 | same_cube_fp16 | 0.2386 | +13.49% | n/a | 0 | 0 | 0 | 0 |
| 16 | 512 | selected_int8_pair_qk_pv | 0.2758 | +0.00% | -15.59% | 510 | 510 | 0 | 0 |
| 16 | 32768 | same_cube_fp16 | 9.7274 | +18.28% | n/a | 0 | 0 | 0 | 0 |
| 16 | 32768 | selected_int8_pair_qk_pv | 11.9028 | +0.00% | -22.36% | 32692 | 32692 | 0 | 0 |
| 8 | 131072 | same_cube_fp16 | 19.7893 | +17.98% | n/a | 0 | 0 | 0 | 0 |
| 8 | 131072 | selected_int8_pair_qk_pv | 24.1270 | +0.00% | -21.92% | 65394 | 65394 | 0 | 0 |

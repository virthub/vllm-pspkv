# 最新 develop 6d7ca92 的 _bench_full.py 在 L40 上的结果

- 代码：`origin/develop` = `6d7ca92`（Fix PSP-KV block-size mismatch and add a 4-warp split-K fp8 decode kernel）
- 硬件：Tiger12 L40 46G（GPU0），driver 580.178，CUDA 12.8，torch 2.11.0+cu128
- 构建：arch 8.9，`PSP_KV_BLOCK_SIZE=128 PSP_KV_TOKEN_MAJOR=1`（CMake 编译定义 + CUDAFLAGS/CXXFLAGS）
- 脚本：`scripts/_bench_full.py`（fp16 target、block_size=128、batch=1、512 ctx + 64 output、
  `enable_chunked_prefill=False`、`enable_prefix_caching=False`）
- 模型：Qwen3-0.6B / 1.7B / Qwen2.5-1.5B / Qwen3-4B（本地 /tmp/models）
- **注意**：运行期间 GPU0 被其他用户占用到 100% 利用率，数值可能偏慢；baseline 0.6B 与用户截图基本一致。

## 结果（decode 时间由 64 / decode_tok_s × 1000 换算；total = prefill + decode）

| 模型 | 配置 | KV 容量(blocks) | 容量× | prefill ms | decode(64tok) ms | total ms | greedy match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | baseline | 1814 | 1.0× | 16.1 | 552.2 | 568.3 | 100% |
| | lossless | 1814 | 1.0× | 82.6 | 599.8 | 682.4 | 100% |
| | e4m3 | 3628 | 2.0× | 81.6 | 601.5 | 683.1 | 26.6% |
| | e5m2 | 3628 | 2.0× | 82.6 | 611.9 | 694.5 | 21.9% |
| | fp4 | 7256 | 4.0× | 82.4 | 1921.9 | 2004.3 | 3.1% |
| Qwen3-1.7B | baseline | 1659 | 1.0× | 28.2 | 1066.7 | 1094.9 | 100% |
| | lossless | 1659 | 1.0× | 91.6 | 1099.7 | 1191.3 | 100% |
| | e4m3 | 3319 | 2.0× | 89.0 | 1101.5 | 1190.5 | 68.8% |
| | e5m2 | 3319 | 2.0× | 90.1 | 1113.0 | 1203.1 | 51.6% |
| | fp4 | 6638 | 4.0× | 90.0 | 2277.6 | 2367.6 | 3.1% |
| Qwen2.5-1.5B | baseline | 6729 | 1.0× | 30.1 | 1327.8 | 1357.9 | 100% |
| | lossless | 6729 | 1.0× | 91.2 | 1385.3 | 1476.5 | 100% |
| | e4m3 | 13459 | 2.0× | 90.3 | 1385.3 | 1475.6 | 12.5% |
| | e5m2 | 13459 | 2.0× | 91.5 | 1388.3 | 1479.8 | 14.1% |
| | fp4 | 26918 | 4.0× | 91.6 | 2580.6 | 2672.2 | 4.7% |
| Qwen3-4B | baseline | 1043 | 1.0× | 48.1 | 1963.2 | 2011.3 | 100% |
| | lossless | 1043 | 1.0× | 129.3 | 1987.6 | 2116.9 | 100% |
| | e4m3 | 2086 | 2.0× | 128.9 | 2191.8 | 2320.7 | 56.2% |
| | e5m2 | 2086 | 2.0× | 129.3 | 2191.8 | 2321.1 | 54.7% |
| | fp4 | 4173 | 4.0× | 129.3 | 3657.1 | 3786.4 | 4.7% |

## 与用户截图对比（截图：prefill/decode/total ms）

| 模型 | 截图 baseline total | 本机 L40 baseline total | 截图 e4m3 total | 本机 L40 e4m3 total |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 561 | 568 | 468 | 683 |
| Qwen3-1.7B | 553 | 1095 | 480 | 1191 |
| Qwen2.5-1.5B | 505 | 1358 | 458 | 1476 |
| Qwen3-4B | 662 | 2011 | 634 | 2321 |

- baseline 0.6B 吻合（568 vs 561），说明测量方法一致；
- 模型变大后本机 L40 明显更慢（4B baseline 2011 vs 662，约 3×）→ 截图硬件算力/带宽远高于 L40，
  从 prefill/decode 随模型规模的变化看，**大概率是 H100/SM90**（A100 的 4B prefill 也不可能 11.8ms）；
- 在 L40 上，新 commit 的 PSP-KV **prefill 明显更慢**（0.6B 16→82ms、4B 48→129ms），decode 也没有收益；
- e4m3/e5m2 的 greedy match 很低（12.5%–68.8%），fp4 仅 3–5% — **截图表格没有报告质量指标，不能只看 total 说 PSP 更快**。

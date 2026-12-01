# Tiger11（RTX 4090，SM89）Qwen3-8B 结果（第二个 SM89 数据点）

- 节点 Tiger11，RTX 4090 24G（单卡，GPU7），driver 560.x，CUDA 12.6，torch 2.11.0+cu126
- 代码：develop `f2d13a0`，arch 8.9 构建（`VLLM_OK / OPS_PSPKV True`）
- 服务：`--max-model-len 4096 --gpu-memory-utilization 0.85 --enforce-eager`
- bench：1024 输入/128 输出，16 prompts，并发 4

| 配置 | KV 容量 | 容量× | output tok/s | vs baseline | mean TTFT | mean TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (bf16, FA) | 29,440 | 1.0× | 163.4 | — | 421.7 ms | 21.3 ms |
| **PSP-KV e4m3** | **58,880** | **2.0×** | **166.1** | **+1.7%** | 382.1 ms | 21.2 ms |
| PSP-KV lossless | 29,440 | 1.0× | 125.4 | −23.3% | 418.1 ms | 28.8 ms |

## 结论

- 与 L40 一致：**SM89 上 e4m3 = 容量 2× 且速度不降（4090 +1.7%，L40 +1.9%）**，lossless 反而慢（−23.3%）；
- 与 A100 对照：A100 无 FP8 MMA，e4m3 慢 18%；
- 两个独立 SM89 数据点（L40、4090）相互印证，可作为"性能收益依赖硬件 FP8 MMA"的关键证据。

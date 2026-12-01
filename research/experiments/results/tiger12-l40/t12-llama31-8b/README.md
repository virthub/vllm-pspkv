# Llama-3.1-8B：L40（SM89）单卡结果

- 节点 Tiger12，L40 46G，util 0.70，`max-model-len 4096`，`--enforce-eager`
- bench：1024 输入/128 输出，16 prompts，并发 4

| 配置 | KV 容量 | 容量× | output tok/s | vs baseline | mean TTFT | mean TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (bf16, FlashAttention) | 126,624 | 1.0× | 121.9 | — | 440.0 ms | 29.5 ms |
| **PSP-KV e4m3** | **253,264** | **2.0×** | **120.7** | **−1.0%** | 506.0 ms | 29.3 ms |

## 结论

- 与 A100 对照（同模型）：A100 上 e4m3 容量 2.0× 但吞吐 **−24.1%**；L40 上仅 **−1.0%**。
- 再次验证：**PSP-KV e4m3 的性能代价取决于硬件 FP8 MMA**（SM89 有原生 FP8 MMA，A100 没有）。

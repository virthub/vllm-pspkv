# Tiger12（L40，SM89，原生 FP8 MMA）Qwen3-8B 结果

- 节点：Tiger12（192.168.20.12），L40 46G，driver 580.178.04，CUDA 12.8
- 代码：同一 develop `f2d13a0`（**不需要** sm80 guard；SM89 直接走原生 FP8 MMA 路径）
- 构建：`torch 2.11.0+cu128`、arch 8.9、`VLLM_OK / OPS_PSPKV True`
- 服务：`--enforce-eager --max-model-len 4096 --gpu-memory-utilization 0.70 --dtype bfloat16`（L40 单卡）
- bench：1024 输入 /128 输出，16 prompts，并发 4，单轮（L40 上无其他用户负载，重复性好）

## 结果

| 配置 | KV 容量 tokens | 容量× | output tok/s | vs baseline | mean TTFT | mean TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (bf16, FlashAttention) | 109,872 | 1.0× | 123.7 | — | 510.5 ms | 28.3 ms |
| **PSP-KV e4m3** | **219,744** | **2.0×** | **126.1** | **+1.9%（略快）** | **500.7 ms** | **28.0 ms** |
| PSP-KV lossless | 109,872 | 1.0× | 101.8 | −17.7% | 503.0 ms | 35.6 ms |
| PSP-KV adaptive (E=0.5) | 439,504 | 4.0× | 85.6 | −30.8% | 1120.1 ms | 38.2 ms |

## 关键结论

1. **在 SM89（L40）上，e4m3 首次做到"容量 2×、速度不降反略升"**（+1.9% 吞吐、TTFT/TPOT 持平或略优）。
2. 这与 A100（SM80）形成鲜明对照：A100 上 e4m3 慢 18%，因为 **A100 没有原生 FP8 Tensor Core MMA**，
   FP8 必须反量化到 FP16 才能进 Tensor Core；L40 的 FP8 MMA 让 e4m3 的算力/带宽优势真正体现。
3. **lossless 在 L40 上仍慢 17.7%** → 说明 PSP-KV 自定义 kernel 有固定开销（与精度无关）；e4m3 的 MM​A 加速把这个开销抵消了。
4. adaptive FP4 在 L40 上 4× 容量、慢 30.8%——比 A100 的 −64% 好很多，但质量风险仍需门控。
5. 因此论文/报告应写：**PSP-KV 的性能收益依赖硬件是否支持 FP8 MMA**；在 A100 上只能讲容量，在 L40/SM90 上可讲"容量 2× 且速度不降"。

## 原始数据

`t12-qwen3-8b/{base,pspkv_e4m3,pspkv_lossless,pspkv_adaptive}/{server.log,capacity.txt,bench.json}`。

# Qwen3-32B：L40 TP=2（SM89）结果

- 节点：Tiger12，L40 46G ×2（GPU1+GPU2），driver 580.178
- 代码：develop `f2d13a0`（同一份源码，SM89 构建）；torch 2.11.0+cu128
- 服务：`vllm serve --tensor-parallel-size 2 --max-model-len 4096 --gpu-memory-utilization 0.80 --enforce-eager`
- bench：512 输入 /128 输出，8 prompts，并发 4（比 8B 的 workload 小，因模型更大）

## 结果

| 配置 | KV 容量 tokens | 容量× | output tok/s | vs baseline | mean TTFT | mean TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (bf16, FA) | 35,008 | 1.0× | 67.7 | — | 584.8 ms | 54.8 ms |
| PSP-KV e4m3 | **70,032** | **2.0×** | 64.7 | −4.4% | 842.6 ms | 55.5 ms |
| PSP-KV adaptive (E=0.5) | 70,032 | 2.0× | 53.5 | −21.0% | 762.2 ms | 69.2 ms |

## 说明

1. **TP=2 在 Tiger12（L40）上工作正常**（与 Tiger8 A100 的 NCCL 挂起形成对照）。
2. e4m3 在 32B/TP=2 上容量精确 2.0×，吞吐仅降 4.4%——比 Qwen3-8B 单卡的 +1.9% 略差，但远好于 A100 的 −18%。
3. **adaptive 容量与 e4m3 相同（2.0×，而非 8B 单卡上的 4.0×）**：可能是 TP=2 路径下 page 预算按默认 e4m3 精度计算，
   adaptive 只改变运行时块格式、不改变 arena 大小；需要单独排查（是否 `PSPKV_AVG_BYTES`/adaptive budget 在 TP 下未生效）。
4. TTFT 上升主要来自 TP=2 的两个 rank 同步/调度开销与较小 benchmark 并发，非 e4m3 独有。

## 原始数据

`t12-qwen3-32b/{base,pspkv_e4m3,pspkv_adaptive}/`。

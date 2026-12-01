# Qwen3-8B / Llama-3.1-8B：格式 × 精度 × 容量 × 吞吐矩阵（A100，受控同卡）

- 日期：2026-11-08（UTC）
- 代码：`develop` `f2d13a0` + [sm80-fp8-mma-guard.patch](../../patches/sm80-fp8-mma-guard.patch)（A100 编译保护）
- 节点：Tiger8（192.168.20.8），Qwen3-8B 固定 GPU2、Llama-3.1-8B 固定 GPU3
- 服务：`vllm serve --enforce-eager --max-model-len 4096 --gpu-memory-utilization 0.35 --dtype bfloat16`
- 基准：`vllm bench serve`，random 1024 输入 / 128 输出，16 prompts，并发 4，request-rate inf
- 每个配置为**同一张卡上顺序单独跑**（不是并行），但节点上仍有其他用户负载，绝对值为单次观测

## 结果

### Qwen3-8B（GPU2，util=0.35）

| 配置 | 格式 | 精度 | KV 容量 tokens | 容量× | output 吞吐 tok/s | vs baseline | mean TTFT ms | mean TPOT ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **baseline** | FlashAttention | bf16 (2 B/elem) | 85,584 | 1.0× | **158.6** | — | 394.7 | **22.3** |
| PSP-KV lossless | Enhanced | lossless (2 B) | 85,584 | 1.0× | 59.1 | −62.7% | 753.1 | 62.2 |
| **PSP-KV e4m3** | Enhanced | e4m3 (1 B) | **171,184** | **2.0×** | **130.0** | **−18.0%** | 788.5 | 24.7 |
| PSP-KV e5m2 | Enhanced | e5m2 (1 B) | 171,184 | 2.0× | 116.2 | −26.7% | 953.8 | 27.1 |
| PSP-KV fp4 | Enhanced | fp4 (0.5 B) | **342,368** | **4.0×** | 63.7 | −59.8% | 1002.0 | 55.3 |
| PSP-KV adaptive | Enhanced | E=0.5 派生 | 342,368 | 4.0× | 57.0 | −64.1% | 1913.6 | 54.9 |
| PSP-KV e4m3 | **Basic** | e4m3 (1 B) | 171,184 | 2.0× | **9.9** | −93.8% | 892.3 | 400.6 |

### Llama-3.1-8B（GPU3，util=0.35，单轮）

| 配置 | KV 容量 | 容量× | output 吞吐 | vs baseline | TTFT | TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 99,344 | 1.0× | 148.1 tok/s | — | 415.5 ms | 23.9 ms |
| PSP-KV e4m3 | 198,704 | **2.0×** | 112.4 tok/s | −24.1% | 794.1 ms | 29.5 ms |

## 关键结论

1. **容量与精度严格对应**：lossless=2 B/elem（1.0×）、e4m3/e5m2=1 B/elem（2.0×）、fp4/adaptive=0.5 B/elem（4.0×）；同 `gpu_memory_utilization` 下 KV token 容量按字节比例精确缩放。
2. **PSP-KV lossless 反而比 baseline 慢 63%** → A100 上慢的主因是 **PSP-KV 自定义 kernel/布局本身**，不是 FP8 反量化。精度降低到 e4m3 后读的字节减半，吞吐从 59.1 恢复到 130.0，但仍比 FlashAttention 低 18%。
3. **A100 上没有原生 FP8 Tensor Core MMA**：e4m3 必须反量化/走 FP16 路径，因此无法期待速度收益；**速度结论必须在 SM89（4090/L40，支持 FP8 MMA）或 SM90（H100）上重测**。
4. **Basic 布局不可用**：Enhanced 130 tok/s vs Basic 9.9 tok/s（约 13× 差距），与 Basic 走"解量化 staging + uniform consumer"参考路径一致；在 A100 上应只用 **Enhanced**。
5. **BTKV 无法在当前集群测试**：需要 SM90+ TMA，Tiger 节点最高 SM89（4090/L40）；不能把源码里的参考布局当成已验证。
6. **adaptive/fp4 的 4× 容量伴随严重速度损失（−60%）与质量风险**（此前观察到输出退化），只适合极端显存受限场景，且需质量门控。

## 原始数据

`matrix-qwen3-8b/<config>/{server.log,capacity.txt,bench.json,gen.json}`、`model-llama31-8b/{base,pspkv_e4m3}/`。

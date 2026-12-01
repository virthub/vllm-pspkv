# PSP-KV 评测结果汇总（2026-11-08）

## 结论速览（Qwen3-8B / A100 / 单卡，受控同卡同配置）

| 配置 | KV 容量 | 容量× | output tok/s | 比 baseline 慢 | TTFT | TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline bf16 | 85,584 | 1.0× | 158.6 | — | 394.7 ms | 22.3 ms |
| PSP-KV lossless | 85,584 | 1.0× | 59.1 | 慢 62.7% | 753.1 ms | 62.2 ms |
| **PSP-KV e4m3** | **171,184** | **2.0×** | **130.0** | **慢 18.0%** | 788.5 ms | 24.7 ms |
| PSP-KV e5m2 | 171,184 | 2.0× | 116.2 | 慢 26.7% | 953.8 ms | 27.1 ms |
| PSP-KV fp4 | 342,368 | 4.0× | 63.7 | 慢 59.8% | 1002.0 ms | 55.3 ms |
| PSP-KV adaptive | 342,368 | 4.0× | 57.0 | 慢 64.1% | 1913.6 ms | 54.9 ms |
| PSP-KV e4m3 (Basic) | 171,184 | 2.0× | 9.9 | 慢 93.8% | 892.3 ms | 400.6 ms |

同配置 Llama-3.1-8B：
- A100：baseline 99,344 tokens / 148.1 tok/s → e4m3 198,704 tokens（2.0×）/ 112.4 tok/s（慢 24.1%）
- L40（SM89）：baseline 126,624 / 121.9 tok/s → e4m3 253,264（2.0×）/ 120.7 tok/s（仅慢 1.0%）

**Tiger12 L40（SM89，原生 FP8 MMA）Qwen3-8B：**
base 123.7 tok/s / 109,872 tokens → **e4m3 126.1 tok/s（+1.9%）/ 219,744 tokens（2.0×）**，
lossless 101.8（慢 17.7%），adaptive 85.6（慢 30.8%，4.0×）。详见 [tiger12-l40](tiger12-l40/README.md)。

## 核心发现

1. **A100 上 PSP-KV 全部比 baseline 慢**；慢的主因是 PSP-KV 内核/布局开销（lossless 同精度也慢 63%），叠加 A100 无 FP8 MMA 的反量化成本。
   **L40（SM89，原生 FP8 MMA）上 e4m3 达到 +1.9% 吞吐且容量 2×**，证明性能收益取决于硬件 FP8 能力。
2. **e4m3 是唯一"可用"配置**：2× KV 容量，吞吐代价 18%；Enhanced 布局远优于 Basic（Basic 慢 13×）。
3. **BTKV 无法在当前集群验证**（需 SM90 TMA；集群最高 SM89）。
4. **发现正确性 bug**：e4m3 + chunked prefill 输出乱码（lossless/整段 prefill 正常，见 [chunked-prefill-bug](chunked-prefill-bug/README.md)）。
5. **质量**：e4m3 短输出 5/10 与 base 一致，存在偶发重复退化（decode 实验）；PPL 需绕开 chunk bug。
6. **WikiText-2 PPL（L40，chunked）**：baseline **8.9780**、lossless **8.9766（−0.02%）**；e4m3 因 chunked-prefill bug 无法测量。
   详见 [ppl-wikitext-tf](ppl-wikitext-tf/README.md)。
7. **WikiText decode 质量（L40）**：Qwen3-8B：base 1.524 / lossless 1.556（+2.1%）/ e4m3 1.729（+13.4%，破碎）/
   fp4 1.362 但 uniq4 0.359（重复退化）；Llama-3.1-8B：base 1.761 → e4m3 2.073（+17.7%，破碎）。
   详见 [decode-wt](decode-wt/README.md)、[decode-wt-llama](decode-wt-llama/README.md)。
8. **TP≥2 在 Tiger8 不可用**（NCCL 挂起，见 [environment-blockers](environment-blockers/README.md)），32B/27B/35B 待 Tiger12(L40) 评测。

## 目录

- [matrix-qwen3-8b/](matrix-qwen3-8b/README.md)：格式×精度矩阵 + Llama
- [smoke-qwen3-8b/](smoke-qwen3-8b/README.md)：首张 baseline vs PSP-KV 表（含两轮 bench、PPL、adaptive）
- [decode-quality/](decode-quality/README.md)：decode 阶段质量对照
- [chunked-prefill-bug/](chunked-prefill-bug/README.md)：chunked prefill 正确性 bug
- [environment-blockers/](environment-blockers/README.md)：TP/NCCL、构建问题记录

## 待完成

- Tiger12（L40，SM89）构建中：Qwen3-8B e4m3 原生 FP8 MMA 速度验证
- Qwen3-32B / Qwen3.8-27B / Qwen3.6-35B-A3B：等 Tiger12 构建 + 模型传输（NFS）后 TP=2 评测
- WikiText PPL / 任务级质量（需在无 chunk bug 的路径上做）

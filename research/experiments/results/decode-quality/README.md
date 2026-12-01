# Qwen3-8B decode-phase 质量对照（绕开 chunked prefill bug）

- 环境/commit 同上；GPU2，Qwen3-8B，`max_num_batched_tokens=8192`（**不触发 chunked prefill**）
- 方法：8 个 prompt，贪心生成 64 token，记录每步 chosen-token logprob（decode 阶段读压缩 KV）
- 注意：两个配置的贪心轨迹可能分叉，**NLL 只在轨迹完全一致时可直接比较**；分叉时以人工判读为准

## 结果

| 配置 | mean NLL | PPL(exp) | 生成 token 数 | 与 base 逐字符一致 |
| --- | ---: | ---: | ---: | ---: |
| baseline (bf16 KV) | 0.4441 | 1.5592 | 512 | — |
| PSP-KV e4m3 | 0.4004 | 1.4924 | 512 | **4 / 8** |

- PPL 数字不能直接比较（e4m3 的轨迹不同；且重复退化文本会有高置信度 → NLL 反而低）。
- 轨迹一致的 4 条上：base vs e4m3 的 NLL 分别 44.70/44.23、20.93/21.10、32.63/32.93、48.31/48.52，
  **e4m3 略差（约 +0.1~0.3 NLL）**。

## 重要质量现象

- Prompt 0（"Write a short story about a robot learning to paint."）：e4m3 输出退化为
  "The story should should should should should…"（重复循环），baseline 为正常故事开头。
- 其余 7 条中 3 条轨迹不同但内容正常；1 条（法国大革命）两者接近。
- **结论**：e4m3 在 A100/短 prompt/贪心解码下存在**偶发重复退化**，不能只用 PPL 判断质量；
  需要用任务级评测（GSM8K/MMLU/LongBench）或 repetition 指标做门控。

原始数据：`decode-quality-qwen8b/{base,pspkv_e4m3}.json`。

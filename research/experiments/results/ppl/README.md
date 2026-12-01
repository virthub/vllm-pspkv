# PPL（prefix-cache 读取法，初步）

## 方法

- 目的：绕开 **chunked prefill 正确性 bug**（见 ../chunked-prefill-bug），同时让 PPL 真正读到压缩后的 KV。
- 做法：把 1024-token 文本段切成 prefix(768) + continuation(256)：
  1. 第一次请求只喂 prefix（填充 **前缀缓存**，PSP-KV 写入的是量化/压缩 KV）；
  2. 第二次请求喂 prefix+continuation，`prompt_logprobs=0`，continuation 的 logits 通过读取缓存中的 prefix KV 得到。
- 环境：Tiger12 L40（SM89），Qwen3-8B，`max_model_len=4096`，`enable_prefix_caching=True`，`--enforce-eager`。
- 文本：`benchmarks/sonnet.txt`（约 1800 token，只够 5 段，共 1280 个 continuation token）。

## 结果（初步，样本很小）

| 配置 | PPL | 相对 base |
| --- | ---: | ---: |
| baseline (bf16 KV, FlashAttention) | 3.3552 | — |
| PSP-KV e4m3 | 3.3606 | +0.16% |
| PSP-KV lossless | 3.3606 | +0.16% |

## 注意事项（必须写进论文/报告）

1. 样本只有 1280 token，**不足以作为最终 PPL**。
2. **e4m3 与 lossless 的 PPL 完全相同**（3.3606）——这可能说明该 prefix-cache 路径下 e4m3 与 lossless 的差异未体现，
   或者 PSP-KV 的两种精度在读取缓存时的数值路径相同；需要更大样本 + 更严谨验证（例如直接对比 attention 输出/logits）。
3. 目前只能得出："PSP-KV（e4m3/lossless）相对 FlashAttention 的 PPL 差异 <0.2%（此小样本下）"，**不能作为最终质量结论**。
4. WikiText PPL 待补齐：需下载 parquet + 安装 pyarrow（Tiger12 网络受限，已列入下一步）。

## 后续

- 下载 WikiText-2 raw（parquet + pyarrow），用 16+ 段、8k+ token 重跑；
- 校验方法敏感性：构造极端配置（fp4）应显著改变 PPL；若 e4m3 与 lossless 仍完全相同，需排查 prefix cache 是否真正命中。

## 方法废弃说明（2026-11-08 20:40 UTC）

后续用 WikiText 重跑同一 prefix-cache 方法时发现：**base / e4m3 / lossless / fp4 的 PPL 完全相同**（7.3473），
说明该方法并未读到压缩 KV。原因：vLLM 在 `prompt_logprobs` 非空时会设置
`skip_reading_prefix_cache=True`（见 `vllm/sampling_params.py`），**主动跳过前缀缓存读取**以保证 prompt logprobs 正确。
因此本目录的 prefix-cache PPL **无效**，仅保留作为排查记录；
WikiText 质量改用 **decode 阶段 logprobs + 重复率**（见 ../decode-wt/README.md）。

# WikiText-2 教师强制 PPL（Qwen3-8B，L40，chunked prefill 路径）

## 方法

- 数据：WikiText-2 `test.txt`，16 段 × 1024 token（共 **16,368** 个被评分 token）
- 用 vLLM `prompt_logprobs` 计算教师强制 NLL（`eval_quality.py`）
- **`--max-num-batched-tokens 128`**：强制 chunked prefill，使 prompt 后半段真正读取压缩后的 KV（否则不敏感）
- 环境：Tiger12 L40（SM89），Qwen3-8B，max_model_len 4096

## 结果

| 配置 | WikiText-2 PPL | 相对 baseline | 有效性 |
| --- | ---: | ---: | --- |
| baseline (bf16 KV, FlashAttention) | **8.9780** | — | ✅ |
| PSP-KV lossless | **8.9766** | **−0.02%** | ✅ |
| PSP-KV e4m3 | 313,344 | +3.5M%（无意义） | ❌ 被 **B1 chunked prefill 乱码 bug** 破坏 |

## 结论

1. **baseline 与 lossless 的 WikiText PPL 基本一致**（8.978 vs 8.9766，差 0.02%）→ PSP-KV 后端在 lossless 精度下不损质量。
2. **e4m3 的教师强制 PPL 无法用当前 commit 测量**：chunked prefill 下 e4m3 路径输出乱码（B1），PPL 数值无意义。
   因此 e4m3 质量只能用 decode 指标（见 ../decode-wt、../decode-wt-llama）：长文本生成有明显退化（+13.4% / +17.7% NLL、文本破碎）。
3. 一旦 B1 修复，应在此表补上 e4m3 的教师强制 PPL。

原始数据：`base.json`、`pspkv_lossless.json`、`pspkv_e4m3.json`（后者为 bug 证据）。

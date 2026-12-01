# PSP-KV（develop f2d13a0）chunked prefill 正确性 bug

- 发现日期：2026-11-08
- 环境：Tiger8，A100 80G（SM80），vLLM-PSP-KV `develop` `f2d13a0` + [sm80-fp8-mma-guard.patch](../../patches/sm80-fp8-mma-guard.patch)
- 模型：Qwen3-8B（bf16），Qwen3-8B 在长 prompt（~900 tokens）下强制 chunked prefill
- 配置：`vllm serve --enforce-eager --max-model-len 4096 --gpu-memory-utilization 0.35`
  - base：`--attention-backend FLASH_ATTN --max-num-batched-tokens 128`
  - PSP-KV：`--attention-backend PSP_KV --kv-cache-dtype fp8 --max-num-batched-tokens 128`，
    `PSPKV_CONFIG=conf/pspkv.toml PSPKV_FORMAT=1 PSPKV_PRECISION=e4m3`
- prompt：`benchmarks/sonnet.txt` 前 4000 字符 + "Summarize the above in one sentence:"，`max_tokens=32, temperature=0`

## 现象

| 配置 | chunked prefill | 生成结果 |
| --- | --- | --- |
| baseline | max_num_batched_tokens=128 | ✅ "The poem explores the theme of beauty's impermanence…" |
| **PSP-KV e4m3** | **max_num_batched_tokens=128** | ❌ 乱码/混合语言：".GetResponse auprès contrasts优惠政策不锈年限 Stamford Rimillac制约…" |
| PSP-KV e4m3 | max_num_batched_tokens=4096（整段 prefill，不切块） | ✅ 与 baseline 相同的正常摘要 |

## 影响

1. **不是评测方法问题，是正确性 bug**：PSP-KV 在 chunked prefill（提示词超过一个 chunk）时读取已量化前缀 KV 的路径出错，
   输出退化；整段 prefill（`max_num_batched_tokens` ≥ prompt 长度）正常。
2. 这直接解释了此前 **chunked-prefill PPL 爆表**（qwen_e4m3 PPL 481,453；llama_e4m3 25,311），
   而非 PPL 指标本身不敏感——此前单 chunk PPL 相同是"没读到压缩 KV"，chunked PPL 巨大是"读到了但读错"。
3. **生产含义**：vLLM V1 默认 `enable_chunked_prefill=True`，长 prompt 一定会触发；因此当前 commit 的 PSP-KV 路径
   在长输入 serving 下不可用（除非把 `max_num_batched_tokens` 调到 ≥ 最长 prompt，失去 chunked prefill 的意义）。
4. 与 develop 提交 `c70aa7a`“Batch chunked prefill and fp4 prefix dequant into single fused kernel launches”时间吻合，
   怀疑与该提交的 chunked prefill/前缀解量化改造有关；需要上游确认。

## 复现

```bash
# 远端（Tiger8），prompt.txt 为 4000 字符 sonnet 文本 + 摘要指令
bash ~/longprompt_test.sh     # 脚本已保存在远端 ~/longprompt_test.sh
# 结果：/tmp/pspkv-results/longprompt/{base_chunked,pspkv_chunked,pspkv_nochunk}/result.txt
```

原始结果已保存在本目录 `longprompt/`：`base_chunked`、`pspkv_chunked`、`pspkv_nochunk`。

## 待确认

- 是否只影响 e4m3/Enhanced；lossless / Basic / fp4 是否同样受影响（正在测）；
- 是否与 `enable_prefix_caching=True` 有关（正在测 `--no-enable-prefix-caching`）；
- 在 `00b78e9`（c70aa7a 之前）是否不存在该 bug（需回退重建验证）。

## 变体实验结果（2026-11-08 09:38 UTC）

| 变体 | chunk 大小 | 精度 | prefix caching | 结果 |
| --- | ---: | --- | --- | --- |
| base | 128 | bf16 | 默认开 | ✅ 正常 |
| PSP-KV Enhanced | 128 | **e4m3** | 默认开 | ❌ 乱码 |
| PSP-KV Enhanced | 128 | **e4m3** | **关闭** | ❌ 乱码（与 prefix caching 无关） |
| PSP-KV Enhanced | **256** | **e4m3** | 默认开 | ❌ 乱码（任何 chunk 都触发） |
| PSP-KV Enhanced | 128 | **lossless** | 默认开 | ✅ 正常 |
| PSP-KV Enhanced | 4096（不切块） | e4m3 | 默认开 | ✅ 正常 |

**结论收敛**：bug 出现在 **e4m3（压缩精度） + chunked prefill** 组合；lossless + chunked prefill 正常，
整段 prefill + e4m3 正常，关闭 prefix caching 不能规避 → 问题在"chunked prefill 读取已量化前缀 KV"的解量化/scale 路径
（与 `c70aa7a` 改动的 chunked prefill / fp4 prefix dequant 高度相关）。

## L40（Tiger12，SM89）复现（2026-11-08 19:57 UTC）

同一长 prompt（sonnet 前 4000 字符 + 摘要指令，32 token 贪心），Tiger12 L40 上：

| 配置 | 结果 |
| --- | --- |
| baseline + chunk 128 | ✅ "The poem explores the theme of beauty's impermanence…" |
| PSP-KV e4m3 + chunk 128 | ❌ "contracts feeder瘗быт.frames游戏当中代言人…"（乱码） |
| PSP-KV e4m3 + 整段 prefill（4096） | ✅ "The poem is a sonnet that warns against self-indulgence…" |

结论：**该 bug 与硬件无关**（A100 SM80 与 L40 SM89 均复现），是 develop 分支 PSP-KV chunked prefill 路径的软件缺陷。
原始结果：Tiger12 `/tmp/pspkv-results/t12-chunk/`。

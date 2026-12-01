# Llama-3.1-8B：WikiText decode 质量（L40）

方法同 ../decode-wt（16 段 × 512 token prompt，贪心生成 128 token，L40）。

| 配置 | decode PPL | uniq 4-gram | 样例 | 判读 |
| --- | ---: | ---: | --- | --- |
| baseline | 1.7609 | 0.695 | `1 at the Royal Court Theatre . In 2002 <unk> had a guest rol…` | 正常 |
| PSP-KV e4m3 | 2.0728（**+17.7%**） | 0.705 | `1 at @ Guest� , = @ 200 @inka parerus dom< Her film bil…` | **明显退化** |

结论：Llama-3.1-8B 上 e4m3 的质量退化（+17.7% NLL、输出破碎）与 Qwen3-8B 一致，
说明这是 **e4m3 KV 量化的模型无关退化**，不是 Qwen 特有。

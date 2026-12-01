# WikiText-2 decode 阶段质量（Qwen3-8B，L40）

## 方法

- 文本：WikiText-2 test（`test.txt`，1.25MB，来自 pytorch/examples 镜像）
- 取前 16 段 × 512 token 作为 prompt，贪心生成 128 token（`logprobs=0` 记录每步 chosen-token logprob）
- 指标：
  - **decode PPL** = exp(mean NLL of generated tokens)——只作为相对指标；
  - **uniq 4-gram 比例**（每段生成文本的 4-gram 去重率，越低表示重复退化越严重）；
  - 人工/样例检查。
- 环境：Tiger12 L40（SM89），Qwen3-8B，`max_model_len=4096`，`--enforce-eager`。

## 结果

| 配置 | decode PPL | uniq 4-gram | 样例（前 60 字符） | 判读 |
| --- | ---: | ---: | --- | --- |
| baseline | 1.5240 | 0.679 | `" The Last of the Summer Wine " . This was followed by a st…` | 正常 |
| PSP-KV lossless | 1.5560 | 0.687 | 与 base 几乎一致 | 正常（+2.1% NLL 来自后端数值差异） |
| PSP-KV e4m3 | 1.7287 | 0.760 | `" The courtroom "< " thereafter guest guest "< " , , portra…` | **明显退化**（+13.4% NLL，文本破碎） |
| PSP-KV fp4 | **1.3615** | **0.359** | `" The " " which " " " " " " " " " " in in in in in…` | **严重重复退化**（PPL 反而更低，是重复文本高置信导致的假象） |

## 结论（重要）

1. 在 WikiText 长文本上，**e4m3 的生成质量退化比短 prompt 测试明显**（+13.4% NLL、输出破碎）；
   fp4 出现严重重复循环，PPL 因重复而**虚假降低**——**不能只看 PPL**，必须同时报告重复率/任务指标。
2. lossless 与 base 基本一致（+2.1% NLL），说明 PSP-KV 后端本身可用；质量损失来自**量化精度**。
3. 这与此前 chunked prefill 乱码 bug 是**两个独立问题**：本实验未开 chunked prefill（prompt 512 < 4096），
   仍出现质量退化 → 不能把质量退化归咎于 chunk bug。
4. 论文/报告结论：**e4m3 在 L40 上"容量 2×、速度不降"成立，但需要在任务级评测（GSM8K/MMLU/LongBench）
   上给出质量代价；仅用小样本 PPL 会严重低估 fp4 的问题。**

原始数据：`decode-wt/{base,pspkv_e4m3,pspkv_lossless,pspkv_fp4}.json`。

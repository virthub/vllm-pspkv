# Qwen3-1.7B 混合 INT8/FP16 KV 精度评测（MMLU-Pro / GSM8K / HumanEval）

日期：2026-11-14  
模型：`Qwen3-1.7B`（base，非 instruct）  
硬件：Ascend 910B3，单卡（native 用卡 4，mixed 用卡 7）  
软件：`quay.io/ascend/vllm-ascend:v0.20.2rc1`（vLLM 0.20.2 / vllm-ascend 0.20.2rc1 / CANN 9.0.0）  
混合精度实现：`vllm-ascend-decode` 的 `adaptive_1e-4`（逐 page-head 选择 INT8 或 FP16，自研融合 decode kernel）

## 0. 结论

在本实验条件下，混合 INT8 KV 与原生 FP16 的准确率差异都在统计噪声内：

| 数据集 | 样本数 | 原生 FP16 | 混合 adaptive_1e-4 | 差值 | McNemar p |
|---|---:|---:|---:|---:|---:|
| MMLU-Pro | 500 | 30.20% | 30.20% | **+0.00 pp** | 1.0000 |
| GSM8K | 300 | 65.00% | 66.33% | **+1.33 pp** | 0.2891 |
| HumanEval | 164 | 18.29% | 17.07% | **−1.22 pp** | 0.5000 |

因此，**没有观察到统计显著的精度损失**；但也不能据此宣称“零损失”——HumanEval 只有 164 题、base 模型 pass 率仅 18%，置信区间很宽，需要更大样本/更多模型才能给出更严格的结论。  
准确率审计显示混合模式确实在量化：MMLU/HumanEval 约 44% 的 page-head 用了 INT8，GSM8K 约 67% 用了 INT8。

## 1. 实验目的

回答一个问题：把 KV cache 按 page/head 自适应选择 INT8 或 FP16（`adaptive_1e-4`），相比原生 FP16，模型在标准评测集上的准确率会损失多少？

本次只测**精度**，不改 kernel；速度与端到端收益见：
`vllm-ascend-decode/csrc/attention/pspkv_decode/MIXED_REPORT.zh-CN.md`（四模型 batch1/512+64 完整请求 +11.66%～19.23%）。

## 2. 方法

### 2.1 对比对象

- **native FP16**：vLLM-Ascend 原生路径，KV cache 全部 FP16，未安装混合精度 backend；其余参数与 mixed 完全一致。
- **mixed adaptive_1e-4**：`configure_mixed_attention` 安装混合 backend；已完成的 KV page 按 head/通道做 INT8 量化，按重建误差阈值 `1e-4` 决定该 page-head 用 INT8 还是保留 FP16；INT8 page 由自研 `pspkv_decode` 融合 kernel 读取，FP16 page 走原生路径。

两个模式都使用同一模型权重、同一 tokenizer、同一 prompt、同一采样参数。  
容器内 LLM 关键参数：

```text
model=Qwen3-1.7B
dtype=float16
enforce_eager=True
max_model_len=4096
max_num_seqs=1
block_size=128
enable_prefix_caching=False
enable_chunked_prefill=False
kv_cache_memory_bytes=2GiB
tensor_parallel_size=1
```

### 2.2 数据集与评分

| 数据集 | 使用量 | prompt / 生成 | 评分 |
|---|---:|---|---|
| MMLU-Pro | 500（seed 0 随机） | 题目 + 10 选项，生成选项字母，max_tokens=16 | 与 `answer` 字母精确匹配 |
| GSM8K | 300（seed 0 随机） | 4-shot CoT，max_tokens=192 | 解析最后一个 `####` 数字，与参考答案数值比较 |
| HumanEval | 全 164 | 原始 function prompt，max_tokens=384，stop 为 `\nclass`/`\ndef`/`\nif __name__`/`\n#` | 执行官方测试，pass@1 |

采样：greedy，`temperature=0`，`seed=0`；两个模式使用完全相同的样本 ID。  
MMLU-Pro 的 500 题按类别分布如下（两模式逐题预测完全相同，故两列准确率相同）：

| 类别 | n | native | mixed |
|---|---:|---:|---:|
| biology | 32 | 56.25% | 56.25% |
| business | 36 | 30.56% | 30.56% |
| chemistry | 40 | 22.50% | 22.50% |
| computer science | 20 | 30.00% | 30.00% |
| economics | 29 | 37.93% | 37.93% |
| engineering | 50 | 40.00% | 40.00% |
| health | 34 | 41.18% | 41.18% |
| history | 13 | 46.15% | 46.15% |
| law | 50 | 14.00% | 14.00% |
| math | 49 | 10.20% | 10.20% |
| other | 37 | 40.54% | 40.54% |
| philosophy | 17 | 29.41% | 29.41% |
| physics | 57 | 22.81% | 22.81% |
| psychology | 36 | 30.56% | 30.56% |

### 2.3 精度选择审计

对每个数据集各取 1 个 mixed 样本，读取实际 page-head 精度分布：

| 数据集 | FP16 page-heads | INT8 page-heads | INT8 占比 | valid KV payload | active page span |
|---|---:|---:|---:|---:|---:|
| MMLU-Pro | 249 | 199 | 44.4% | 9,650,176 B | 22,839,296 B |
| GSM8K | 298 | 598 | 66.7% | 28,344,320 B | 39,124,992 B |
| HumanEval | 250 | 198 | 44.2% | 9,338,880 B | 22,872,064 B |

说明：这是 1 个样本的审计，不是全量分布；但足以证明 `adaptive_1e-4` 在这些 prompt 上确实选择了 INT8，并非所有 page 都退回 FP16。  
本次使用 2 GiB KV pool，审计中 `arena_reserved_bytes=2,143,289,344`、`metadata_reserved_bytes=35,843,584`。

## 3. 结果

### 3.1 准确率总表

| Dataset | N | Native FP16 | Mixed adaptive_1e-4 | Δ (pp) | Native 95% CI | Mixed 95% CI | McNemar p |
|---|---:|---:|---:|---:|---|---|---:|
| MMLU-Pro | 500 | 30.20% | 30.20% | +0.00 | [26.3, 34.4] | [26.3, 34.4] | 1.0000 |
| GSM8K | 300 | 65.00% | 66.33% | +1.33 | [59.4, 70.2] | [60.8, 71.4] | 0.2891 |
| HumanEval | 164 | 18.29% | 17.07% | −1.22 | [13.1, 24.9] | [12.1, 23.6] | 0.5000 |

置信区间为 Wilson 95% CI；p 值为配对 McNemar 精确检验（双侧）。

### 3.2 配对差异

| 数据集 | 预测相同 | 输出文本相同 | native-only | mixed-only |
|---|---:|---:|---:|---:|
| MMLU-Pro | 500/500 | 464/500 | 0 | 0 |
| GSM8K | 281/300 | 257/300 | 2 | 6 |
| HumanEval | — | 143/164 | 2 | 0 |

- MMLU-Pro：**500 题预测字母全部相同**；有 36 题生成文本不同，但没有一题的 argmax 发生改变。说明 page/head 级 INT8 带来的 logit 扰动在这些题上没有跨过决策边界。
- GSM8K：mixed 多对 6 题、少对 2 题，净 +4 题；McNemar p=0.289，不能认为真实提升。
- HumanEval：mixed 少对 2 题（`HumanEval/112`、`HumanEval/152`），没有多对的题；p=0.5，样本量下不可区分。
- GSM8K 的 native-only 题为 `4`、`769`；mixed-only 题为 `1033`、`1235`、`316`、`408`、`691`、`893`。

### 3.3 与“全 INT8”旧结果的区别

之前自研 kernel 的“全 KV 单尺度 INT8”版本在 0.6B/1.7B 上出现明显质量下降（0.6B/1.7B 对 FP16 token 一致 0/4，1.7B 重复输出）。本次 `adaptive_1e-4` 不再全局使用单一 `scale=0.0625`，而是逐 page-head 决策并保留 FP16 兜底，因此质量恢复到与 FP16 统计不可区分。  
这也说明：**问题不在“INT8 KV 一定伤精度”，而在“量化粒度/scale 选择”**；按 page/head 自适应是有效的。

## 4. 如何理解这些数字

1. **MMLU-Pro 完全一致**：500 题 argmax 全同，说明在这类短 prompt、选项字母生成的场景，44% page-head 的 INT8 没有改变最终选择。
2. **GSM8K +1.33pp 是噪声**：300 题、仅 8 个不一致样本，McNemar p=0.29；不能声称混合精度提升了数学能力。
3. **HumanEval −1.22pp 是 2 题差异**：164 题、base 模型 pass 率 18%，2 题的变化对应 p=0.5；既不能证明损失，也不能排除 1–2pp 的真实差距。
4. 综合看，**当前证据支持“无显著精度损失”**，但“零损失”需要更大规模评测（例如每数据集 2k+、instruct 模型、多 seed、mixed_fp16 同 kernel 对照）才能下结论。

## 5. 局限

- 只测了 Qwen3-1.7B base；没有测 0.6B、4B、7B 或 instruct 模型。
- MMLU-Pro 只取 500 题、GSM8K 只取 300 题；HumanEval 全量但 base 模型 pass 率低，统计功效有限。
- 只测了一个阈值 `adaptive_1e-4`；未做 `1e-3`/`1e-5` 的敏感性。
- 没有 `mixed_fp16`（同 kernel 但全 FP16）对照，无法完全分离“混合精度”与“kernel 实现”对精度的影响。
- 没有测延迟/吞吐；速度数据在 `MIXED_REPORT.zh-CN.md`，两者不能直接混为一个结论。
- 评测是生成式（MMLU 生成字母、GSM8K 生成 CoT、HumanEval 执行代码），不是 loglikelihood；temperature=0 单次采样。

## 6. 复现

数据与脚本在 `ascend/results/2026-11-14-mixed-eval/`；远端在 `/root/zhang/pspkv-mixed-eval-20261114/`。

```bash
# 本地目录
ascend/results/2026-11-14-mixed-eval/
├── datasets/{mmlupro_test.jsonl,gsm8k_test.jsonl,HumanEval.jsonl.gz}
├── raw/{native_fp16-*.json,adaptive_1e-4-*.json,audit-*.json,all-*.log}
├── summarize_eval.py
└── summary.txt

# 远端运行（卡 4 native，卡 7 mixed）
bash /root/zhang/pspkv-mixed-eval-20261114/run_all.sh native_fp16 4
bash /root/zhang/pspkv-mixed-eval-20261114/run_all.sh adaptive_1e-4 7

# 汇总
python ascend/eval_mixed/summarize_eval.py ascend/results/2026-11-14-mixed-eval/raw
```

评测脚本：`ascend/eval_mixed/eval_pspkv_mixed_accuracy.py`（支持 `--audit` 打印 page-head 精度分布）。  
运行器：`ascend/eval_mixed/run_eval.sh`、`ascend/eval_mixed/run_audit.sh`。  
汇总脚本：`ascend/eval_mixed/summarize_eval.py`。

## 7. 附：关键原始文件

- `raw/native_fp16-{mmlupro,gsm8k,humaneval}.json`
- `raw/adaptive_1e-4-{mmlupro,gsm8k,humaneval}.json`
- `raw/audit-adaptive_1e-4-{mmlupro-m1,gsm8k-g1,humaneval-h1}.json`
- `raw/all-native.log`、`raw/all-mixed.log`
- `summary.txt`（本报告表格的机器生成版本）
- `accuracy.csv`（机器可读的准确率/差值/McNemar 汇总）

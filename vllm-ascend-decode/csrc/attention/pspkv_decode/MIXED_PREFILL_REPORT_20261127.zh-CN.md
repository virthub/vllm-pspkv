# 混合 INT8 推理 prefill 优化实测

Qwen3-1.7B 在同一张 Ascend 910B3 上串行对照。直接 prefill writer 与已有 deep/split 调优组合后，32K 输入的完整请求较 dual 改善约6%（B1）和约3%（B8）；writer 组合在长输入上仍慢于原生 FP16。所有主矩阵及逆序配置的正式输出均与本组原生逐 token 相同。

## 比较条件

模型权重与线性层为 FP16，28层、16个Q head、8个KV head、D=128、page=128、TP=1。全部采用相同的 ACL Graph decode 设置；prefix cache 和 chunked prefill 关闭，所有 prompt 一起 fresh prefill。输出32 token，固定输入，greedy，ignore EOS。短输入正式5轮，长输入正式3轮；每个配置预热1轮。B1短/B1长/B8短/B8长的KV池分别4/8/4/32 GiB。

KV NMSE门限5e-5，Q/P门限1e-4。旧 dual、旧 deep 与新库分别加载归档库，原生不加载自制库。旧路径 B8/512 使用split=1，其余split=8；新版仅将 B1/32K 改成split=5。FP16控制采用相同新版 writer、deep 与split。scheduler仍按FP16跨度分配，不声称KV容量翻倍。

TTFT为CPU可见首token，prefill为全批首token屏障，decode为随后31步。total包括调度、缓存构建与生成，不包括加载、编译、预热、tokenize、HTTP或事后审计。各项独立取中位数，不能把阶段中位数精确相加。

## 完整请求主矩阵

单位秒。最后两列为耗时降低；负值表示更慢。

| 场景 | 原生FP16 | 旧dual | 旧deep | 新版INT8 | 较dual降低 | 较原生降低 |
| --- | --- | --- | --- | --- | --- | --- |
| B1/512 | 0.285883 | 0.224583 | 0.216874 | 0.216636 | +3.54% | +24.22% |
| B1/32768 | 1.801890 | 2.154024 | 2.127741 | 2.020739 | +6.19% | -12.15% |
| B8/512 | 0.331928 | 0.355550 | 0.344918 | 0.339793 | +4.43% | -2.37% |
| B8/32768 | 14.024601 | 16.144244 | 15.980536 | 15.740280 | +2.50% | -12.23% |

B1/512相对旧deep仅持平，且直接writer相对同库legacy有小幅回退；不将新writer设为全场景默认。B1/512快于原生的优势在旧版本已存在，不能全部归因于本轮修改。

## 长输入逆序复测

按新版、旧deep、旧dual、原生的顺序重新运行，各3轮；不与主矩阵挑选较快数字拼接。

| B | 原生 | dual | deep | 新版 | 较dual降低 | 新版范围 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.813604 | 2.151800 | 2.140752 | 2.015413 | +6.34% | 2.015034–2.025075 |
| 8 | 14.118924 | 16.170314 | 15.968208 | 15.668352 | +3.10% | 15.606814–15.732275 |

## 隔离直接 writer 的收益

同一新库、相同deep和split，只改变prefill writer。以下是完整请求的净差。

| 场景 | legacy prefill | direct prefill | total降低 |
| --- | --- | --- | --- |
| B1/512 | 0.046501 | 0.047940 | -0.62% |
| B1/32768 | 1.536456 | 1.516671 | +1.08% |
| B8/512 | 0.082872 | 0.077733 | +1.52% |
| B8/32768 | 12.905040 | 12.690031 | +1.49% |

## 当前主要差距：decode

32K主矩阵，单位秒。prefill已接近原生，剩余差距主要出现在decode；同版FP16控制也明显慢于原生。阶段差额是独立请求中位数的比较，不是严格的设备时间分摊。

| B | 原生prefill | INT8 prefill | 原生decode | 同版自制FP16 decode | INT8 decode |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.513316 | 1.516671 | 0.287271 | 0.437959 | 0.504406 |
| 8 | 12.604581 | 12.690031 | 1.402523 | 2.508495 | 3.055775 |

32K单层、8 KV head、带stride输入的独立writer微基准：adaptive从2.099 ms降到0.619 ms，FP16从1.589 ms降到0.245 ms。它们不包含模型计算，不能将该比例直接外推成整请求增益。

## Prefill 组件与候选接口

独立event诊断中，B1/32K首token约1545 ms，28层attention合计953.61 ms，legacy writer合计68.86 ms。事件与profiler仅用于归因，正式对照使用无插桩请求。

FP16 fusion attention、BNSD FIA、BSH PFA及query切块均已筛选。未中心化的PFA在真实第14层未通过逐元素检查；后续中心化PFA另做完整模型质量与性能对照。

原生全INT8接口的逐tensor量化，在真实第14层Q/K/V输入NMSE分别约0.00264/0.00095/0.08463，attention输出NMSE约0.27677，不能满足当前量化精度要求。约30.7 ms的算子时间未计入有效加速。

## 中心化 PFA 完整模型实验

该候选只改变FP16 prefill接口，并按序列/head减去K均值；精确算术下每个query行的所有有效logit减去同一个常数，softmax不变。浮点差异通过生成和teacher-forced NLL单独检查。缓存与decode继续使用原INT8策略。该组与前面的writer矩阵独立报告。

| 组 | 路径 | prefill | decode | total | 较本组原生降低 | 输出全等轮 |
| --- | --- | --- | --- | --- | --- | --- |
| main | fp16_pfa | 1.453690 | 0.509147 | 2.010824 | -9.86% | 5/5 |
| main | native | 1.537286 | 0.291139 | 1.830271 | +0.00% | 5/5 |
| main | writer_native | 1.530170 | 0.506275 | 2.036600 | -11.27% | 5/5 |
| main | writer_pfa | 1.458189 | 0.505082 | 1.963764 | -7.29% | 5/5 |
| inverse | native | 1.524303 | 0.290185 | 1.819327 | +0.00% | 5/5 |
| inverse | writer_native | 1.524618 | 0.505664 | 2.035593 | -11.89% | 5/5 |
| inverse | writer_pfa | 1.458355 | 0.506500 | 1.966288 | -8.08% | 5/5 |

4096 token Sonnet自然文本，4095个teacher-forced预测位置；不是完整语料PPL。

| 路径 | 平均NLL | 相对原生平均差 | 逐token平均绝对差 | 最大绝对差 |
| --- | --- | --- | --- | --- |
| native | 4.09859010 | +0 | 0 | 0 |
| writer_native | 4.09859010 | +0 | 0 | 0 |
| writer_pfa | 4.09880956 | +0.0002194537 | 0.0094491237 | 0.10301781 |

### 最终准入结果

`qualified=false`。全部实验控制器已退出；`final-exit-code=0`表示最终脚本按条件正常结束。当qualified为false时，脚本主动跳过最终三路五轮复验，因此不能把退出码0解释为候选已准入。

| 质量检查 | 观测最大值 | 预设上限 | 通过 |
| --- | --- | --- | --- |
| 平均NLL差的绝对值 | 0.000219454 | 0.000100 | False |
| 逐token NLL平均绝对差 | 0.009449124 | 0.001000 | False |

同组writer_native与原生的prompt NLL完全一致；变化来自PFA/中心化分支，尚未分离接口计算差异和FP16减均值舍入的贡献。中心化在精确算术下保持softmax不变，FP16实现仍会舍入。固定提示的生成相同不等于完整分布相同。该门限不通过也不能仅凭一个提示推断通用质量严重退化；需要更完整的评测。当前保留native默认，PFA为显式实验选项。

## 正确性与范围

504组NPU writer对照和4类非法映射检查通过；有效payload、格式、scale、NMSE与原路径一致。旧Vector reader验证及768项Cube/Graph quick验证通过。55项CPU单元测试通过。Python Ruff与格式检查通过，未运行整仓pytest；本地整仓测试入口缺少uvloop。

固定提示的输出一致性和有限NLL检查不能代替完整语料PPL、长文QA或通用任务质量评估。不放宽量化门限、不用FP16回退伪装INT8加速。

## 数据与复现

实现及运行参数见 [修改说明](MIXED_PREFILL_20261127.zh-CN.md)。完整矩阵、逐轮范围、路径和token核对见 [CSV](results/prefill-opt-20261127/model-summary.csv)，[汇总JSON](results/prefill-opt-20261127/summary.json)，以及同目录raw原始文件。

在本地uv环境中重算：

```bash
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/prefill-opt-20261127/analyze.py
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/prefill-opt-20261127/render_report.py
```

# 两页 attention 合并写回实测

本轮以归档group2库为旧基线，最终完整模型候选为`group2_direct_exchange`。候选将合并QK/PV结果发布与已有relay、批量编码组合，保留原Q/P编码、逐页scale、误差门限和softmax顺序。改善列正值表示耗时降低，负值表示回退；“慢于原生”列表示耗时增幅。

长输入在主矩阵和逆序复测中均达到预设改善门限，输出概率回归通过。候选可用于本轮验证的长输入配置；全局默认保持原配置。

32K新版total相对原生FP16的耗时增幅：B1 +7.11%、B8 +7.39%。正值表示仍慢于原生。

## 完整模型

Qwen3-1.7B，Ascend 910B3，TP1、FP16权重，28层、16Q/8KV head、D128、page128。NPU3同卡串行比较原生FP16、归档旧/新自制FP16和旧/新INT8。两路自制均为direct writer、native prefill及ACL Graph decode；KV NMSE=5e-5，Q/P NMSE=1e-4。质量任务先结束，随后才开始正式模型性能矩阵。

输入512/32768，输出32，greedy、ignore EOS、预热1轮；正式3轮，B8/512为5轮。B1短/B1长/B8短/B8长split分别8/5/1/8，池4/8/4/32GiB。total不含加载、编译、预热、tokenize、HTTP或事后审计；prefill为全批首token屏障，decode为随后31步。阶段中位数不能精确相加。单位秒。

| 场景 | 旧INT8 total | 新INT8 total | total降低 | decode降低 | 原生total | 新版慢于原生 |
| --- | --- | --- | --- | --- | --- | --- |
| B1/512 | 0.348006 | 0.218789 | +37.13% | +33.14% | 0.322512 | -32.16% |
| B1/32768 | 1.912807 | 1.890045 | +1.19% | +5.19% | 1.764505 | +7.11% |
| B8/512 | 0.348389 | 0.339242 | +2.63% | +3.58% | 0.319656 | +6.13% |
| B8/32768 | 14.873057 | 14.614340 | +1.74% | +8.44% | 13.608949 | +7.39% |

B1/512旧版控制异常偏慢，表中37%的改善未在补测中复现，短输入继续保留group2。B1/512相对原生的优势在此前版本中已存在，不能全部归因于本轮优化。不把不同请求的prefill波动算作decode内核收益。

| 32K场景 | 原生decode | 旧INT8 decode | 新自制FP16 decode | 新INT8 decode |
| --- | --- | --- | --- | --- |
| B1 | 0.290902 | 0.440826 | 0.398896 | 0.417926 |
| B8 | 1.395156 | 2.551411 | 2.194416 | 2.335946 |

## 逆序复测

长输入按新版INT8、旧版INT8顺序，各3轮；独立报告，不与主矩阵挑选较快样本拼接。重复性门限为两种顺序的total均至少降低0.5%，decode均至少降低1%。

| B | 旧decode | 新decode | decode降低 | 旧total | 新total | total降低 | 新decode范围 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.439892 | 0.414583 | +5.75% | 1.932508 | 1.901617 | +1.60% | 0.414371–0.416992 |
| 8 | 2.548696 | 2.334361 | +8.41% | 14.868043 | 14.636794 | +1.56% | 2.333849–2.336454 |

B1/512主矩阵的旧INT8耗时异常偏高，补做新版、旧版顺序的5轮对照。下表独立报告，主矩阵全部样本保留；不将首轮短输入的大差值直接认定为本轮收益。

| B1/512补测 | total | decode | decode样本范围 |
| --- | --- | --- | --- |
| optimized_int8 | 0.219301 | 0.171768 | 0.171271–0.171899 |
| previous_int8 | 0.217259 | 0.171133 | 0.170457–0.182237 |

## 算子与设备采样

同一最终库，固定随机KV，KV门限4.5e-5、Q/P门限1e-4，5轮×10次Graph replay。单位毫秒。算子FP16控制使用选定KV的重建值，完整模型FP16控制保留原始KV。

| B | 路径 | group2 | group2_direct_exchange | 耗时降低 |
| --- | --- | --- | --- | --- |
| 1 | same_cube_fp16 | 0.303520 | 0.268680 | +11.48% |
| 1 | selected_int8_pair_qk_pv | 0.356448 | 0.327784 | +8.04% |
| 8 | same_cube_fp16 | 2.471264 | 2.319761 | +6.13% |
| 8 | selected_int8_pair_qk_pv | 2.751761 | 2.510069 | +8.78% |

设备采样为同卡独立eager调用，每kernel3次取均值，与Graph及完整模型分别测量。不能乘以层数和步数外推完整模型收益，活跃比例也不是峰值利用率。

| B | 路径 | producer/FIA µs | AIC MAC活跃 |
| --- | --- | --- | --- |
| 1 | same_cube_fp16_group2 | 280.61 | 4.00% |
| 1 | same_cube_fp16_group2_direct_exchange | 251.06 | 4.47% |
| 1 | selected_int8_pair_qk_pv_group2 | 333.01 | 1.90% |
| 1 | selected_int8_pair_qk_pv_group2_direct_exchange | 309.16 | 2.10% |
| 1 | stock_fia_fp16 | 92.14 | 18.37% |
| 8 | same_cube_fp16_group2 | 2402.75 | 3.70% |
| 8 | same_cube_fp16_group2_direct_exchange | 2299.47 | 3.90% |
| 8 | selected_int8_pair_qk_pv_group2 | 2702.99 | 1.90% |
| 8 | selected_int8_pair_qk_pv_group2_direct_exchange | 2458.95 | 2.00% |
| 8 | stock_fia_fp16 | 1100.16 | 9.20% |

QK矩形发布多写交叉区；PV紧凑发布不改变有效字节数。两者减少源码中的Fixpipe调用，未统计底层指令或实际HBM流量；未减少物理MAC，也没有消除GM桥接。当前CANN的dav_c220 Fixpipe实现不支持直接L0C到UB，当前结果不代表已经采用这种交换方式。

## 输出与概率回归

NPU4独立质量任务：自然文本4K、算术4K、检索32K，每路2轮、192输出。开启生成token logprobs，比较与旧INT8相同生成上下文下随后191个token的NLL。新版相对旧版的准入要求为token全等、NLL有限、平均NLL差绝对值≤1e-4、逐token平均绝对差≤1e-3。原生列展示已有差异；生成上下文不同时不比较后续NLL。

| 任务 | 路径 | 与原生token相同 | 与旧INT8 token相同 | 最大平均NLL差 | 最大逐token平均绝对差 |
| --- | --- | --- | --- | --- | --- |
| arithmetic | native | 2/2 | 2/2 | 0.0003544298107920759 | 0.0012255976085048348 |
| arithmetic | optimized_int8 | 2/2 | 2/2 | 0.0 | 0.0 |
| arithmetic | previous_int8 | 2/2 | 2/2 | 0.0 | 0.0 |
| natural | native | 2/2 | 0/2 |  |  |
| natural | optimized_int8 | 0/2 | 2/2 | 0.0 | 0.0 |
| natural | previous_int8 | 0/2 | 2/2 | 0.0 | 0.0 |
| retrieval | native | 2/2 | 2/2 | 2.8379138367973116e-05 | 5.756882738646096e-05 |
| retrieval | optimized_int8 | 2/2 | 2/2 | 0.0 | 0.0 |
| retrieval | previous_int8 | 2/2 | 2/2 | 0.0 | 0.0 |

自然文本的新旧INT8输出及生成NLL完全一致，但两者从第19个生成token起与原生续写不同。本轮保留了旧版数值行为，不能据此声称与原生质量等价。这些是固定提示回归，不是完整语料PPL或通用任务评估。性能矩阵不启用logprobs。

## 验证与失败尝试

最终版本通过4992项主NPU验证、720项对同库group2的逐位对照、48项动态重放，其中24项污染旧control。另覆盖writer封页/尾页和scratch边界。56项相关CPU测试、修改Python的Ruff和shell语法检查通过；未运行全仓测试。

倒数编码第一版数值检查失败；两次Newton修正后定向数值与重放通过，但算子回退，已从最终代码移除。第二版通用检查还在旧编码逐位一致断言处中止，最终版本恢复原编码和原断言。失败版本的源码、库哈希与日志保留，不计入最终通过数量。

## 数据与复现

实现见[合并写回说明](MIXED_GROUP_FIX_20261128.zh-CN.md)，[实验目录](results/mixed-group-fix-20261128/README.zh-CN.md)、[汇总JSON](results/mixed-group-fix-20261128/summary.json)、[主矩阵](results/mixed-group-fix-20261128/main/model-summary.csv)、[逆序](results/mixed-group-fix-20261128/main/audit-summary.csv)、[概率回归](results/mixed-group-fix-20261128/quality/quality-summary.csv)。

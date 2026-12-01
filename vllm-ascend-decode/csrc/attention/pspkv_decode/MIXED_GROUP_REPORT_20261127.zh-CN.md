# 两页成组 attention 完整模型实测

两页成组 attention 的实现、真卡验证和完整模型实验已完成。相对上一版
`vscale_warm`，32K 输入的 decode 耗时降低约12%–16%，完整请求降低约3%。
长输入仍慢于原生 FP16；短输入没有稳定增量收益，保留显式 preset。
实现与复现见[修改说明](MIXED_GROUP_20261127.zh-CN.md)。

## 完成状态

服务器 `/root/zhang/pspkv-group-20261127` 的最终 validation、performance、
model 和 quality 均以0退出。模型脚本于2026年11月27日16:02:56 UTC结束，
NPU3/4的本轮 worker 已释放。NPU2原有110MB保活进程保持原状。

此前本地仅同步了中途结果，汇总脚本还将 `grouped_serial_fp16` 错配到
`previous_fp16`，导致报告生成失败。本次已补回最终数据，修正结果目录内的
汇总脚本并成功复算。已测 kernel、模型接口、精度门限及原始结果未改动。

## 比较条件

Qwen3-1.7B，Ascend 910B3，FP16权重，TP=1，28层，16 Q head、8 KV head，
GQA=2，D=128，page=128。主性能实验在NPU3同卡串行运行；NPU4仅作独立质量回归。
旧INT8为归档 `vscale_warm`，新INT8为 `group2`；同时保留旧/新自制FP16与原生FP16控制。

新旧自制路径都采用direct prefill writer和native prefill attention，decode使用ACL Graph。
KV NMSE=5e-5、Q/P NMSE=1e-4。输出32 token，greedy、ignore EOS；预热1轮，
正式3轮，B8/512正式5轮。四类场景split依次为8、5、1、8，KV池为4、8、4、32GiB。

total为完整请求墙钟，不含加载、编译、预热、tokenize和HTTP；prefill为全批首token屏障，
decode为随后31步。各指标独立取中位数，阶段中位数不能精确相加。
以下改善率均为耗时降低，使用本组同卡对照，不拼接此前dual实验的百分比。

## 完整请求结果

单位秒；负改善率表示回退。

| 场景 | 旧INT8 total | 新INT8 total | total降低 | decode降低 | 原生FP16 total |
| --- | --- | --- | --- | --- | --- |
| B1/512 | 0.228690 | 0.229399 | -0.31% | +3.99% | 0.307994 |
| B1/32768 | 1.972101 | 1.909877 | +3.16% | +12.89% | 1.759204 |
| B8/512 | 0.346892 | 0.353219 | -1.82% | -2.55% | 0.318660 |
| B8/32768 | 15.261475 | 14.825554 | +2.86% | +15.65% | 13.575485 |

B1/32K和B8/32K的total分别仍比原生慢8.56%和9.21%。B1/512本组快于原生25.52%，
但优势在旧版及自制FP16中已存在；本轮该场景的total略有回退。
B8/512的新INT8存在单轮decode 0.412s异常高值，其他轮约0.268–0.278s；
全部轮次保留，不据短输入结果声称稳定收益。

| 32K场景 | 原生decode | 旧INT8 decode | 新自制FP16 decode | 新INT8 decode | INT8慢于同版FP16 |
| --- | --- | --- | --- | --- | --- |
| B1 | 0.287966 | 0.505097 | 0.413842 | 0.439999 | +6.32% |
| B8 | 1.395659 | 3.021202 | 2.304678 | 2.548443 | +10.58% |

长输入prefill保持原生计算，剩余差距主要在decode。新INT8依然慢于同版自制FP16，
本轮证明了分页attention实现的增量改善，尚未证明INT8相对FP16的净加速。

## 逆序复测和成组消融

新INT8先运行、旧INT8后运行，各3轮。该组单独报告，不与主实验选择较快数字合并。

| 32K场景 | 旧decode | 新decode | decode降低 | 旧total | 新total | total降低 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.498065 | 0.437353 | +12.19% | 1.973424 | 1.919893 | +2.71% |
| B8 | 3.022481 | 2.544210 | +15.82% | 15.253171 | 14.826592 | +2.80% |

`group2_serial`使用相同成组协议，但分别执行两页的QK/PV，帮助区分成组调度与矩阵合并。
完整模型decode单位秒：

| 32K场景 | 旧vscale_warm | group2_serial | group2 |
| --- | --- | --- | --- |
| B1 | 0.505097 | 0.454716 | 0.439999 |
| B8 | 3.021202 | 2.687453 | 2.548443 |

成组协议已带来部分收益，进一步合并矩阵后仍有改善。两页的物理MAC数没有减少；
全部计时包含Q/P编码、误差检查、softmax、UB打包、GM搬运和同步。

## 算子采样和实现边界

B1/32K、split=5的独立设备采样，每kernel3次，producer均值：旧INT8约401.25µs，
新INT8约336.92µs，新自制FP16约280.65µs，原生FIA约95.11µs。
这是本轮独立采样，不能直接与更早dual实验的producer数字相减。

新INT8的AIC MAC活跃采样约1.9%，旧INT8约2.9%，原生约17.6%。
该比例不是整卡峰值利用率；更快的kernel也不意味着该采样比例一定提高。
当前仍有Q/P编码、GM桥接及跨核交接，未达到原生长输入速度。

每层scratch由2MiB增加到6MiB，28层约多112MiB。原分配器仍预留FP16跨度，
没有扩大可服务KV容量。GQA>4使用一页回退；128K仅做attention-only实验，
本轮完整模型长输入限于32K。初版L0B冲突的失败库及日志保留；
当前通过验证的版本加入了保守完成屏障，其成本已计入结果。

## 正确性与复算

3840项主NPU验证、360项定向验证通过；归档另含48项CPU检查。
24个完整模型配置、4个逆序配置的所有正式输出均与本组原生逐token相同。
4K输入、192输出的算术与检索回归各比较原生、旧INT8、新INT8，每路2轮，输出均相同。
该范围不能代替完整语料PPL或通用任务评估；本轮未运行全仓测试。

本次核对确认当前26个受测源码文件与实验记录哈希一致，服务器新旧库哈希与实验配置一致。
汇总重算和修改脚本的Ruff检查通过，没有新增NPU实验。

数据见[主矩阵CSV](results/mixed-group-20261127/main/model-summary.csv)、
[逆序CSV](results/mixed-group-20261127/main/audit-summary.csv)、
[质量CSV](results/mixed-group-20261127/quality/quality-summary.csv)、
[设备采样JSON](results/mixed-group-20261127/main/profile-summary.json)。
五路主对照见[比较表](results/mixed-group-20261127/main/COMPARISON.md)，
成组串行消融的四个配置另保留在完整24行主矩阵CSV中。

```bash
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/mixed-group-20261127/analyze.py
```

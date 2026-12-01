# 两页 attention 的合并写回

本轮继续优化group2的Cube/Vector数据交换。原生prefill、direct writer、
逐页KV scale、Q/P双分量编码、误差门限和online softmax顺序保持原配置。
所有新增preset均显式选择；最终模型结果见[实测报告](MIXED_GROUP_FIX_REPORT_20261128.zh-CN.md)。

## PV结果紧凑写回

两页PV合并计算后，其有效结果行在L0C中已经相邻。原实现分别发出两次Fixpipe，
向GM的两个带填充间隙的槽写入。新实现用一次Fixpipe写入所有有效行，
AIV按紧凑行偏移读取。有效结果字节数不变，减少一次Fixpipe调用和布局间隙。

仅在原有两页PV合并条件满足时使用紧凑布局。单页、混合算术类型和回退继续使用
原布局；AIC与AIV分别从原有路由状态推导相同的布局，不增加控制消息。

## QK矩形写回消融

两页QK合并结果原来用两次Fixpipe提取对角块。矩形版本用一次Fixpipe写入，
AIV用带stride的DMA读取两个有效对角块。它少发出一次Fixpipe调用，但额外写入了
无用交叉块，因此不保证快于只合并PV的版本。

最大矩形为16行、256列、4字节，恰好位于原有score桥接空间内。
每层GM scratch仍为6MiB，未增加UB、L1或运行时分配。

## 实验选项

| preset | flag | 内容 |
| --- | ---: | --- |
| group2 | 61343 | 原始两页基线 |
| group2_compact | 4255647 | 合并PV写回 |
| group2_direct_compact | 5828511 | 已有relay/批量编码加合并PV写回 |
| group2_exchange | 12644255 | 合并PV及QK写回 |
| group2_direct_exchange | 14217119 | relay/批量编码加合并PV及QK写回 |

新路径保留原有Cube完成屏障、逐页guard和跨核握手。成组计算的物理MAC量不变，
Q/P、score和PV的GM桥接仍存在。常见两页组的Fixpipe API调用从4次变为2次；
本轮未统计底层硬件指令数或实际HBM流量。910B3对应的CANN实现不支持Fixpipe直接从L0C到UB，
本轮没有采用这种跨代设备接口。

## 拒绝的倒数编码实验

初版用Vector Reciprocal替代逐元素Div，其种子精度不足，未通过数值检查。
随后加入两次Newton修正，定向数值和动态重放通过，但INT8算子耗时增加约4%–5%。
该路径已从最终源码和preset中移除，原始量化编码完整保留。
第二版通用验证还因要求修改编码后与旧编码逐位相同而中止；最终版本恢复原编码及原断言。
两次尝试的源码、库哈希和日志保留，未计入最终通过数量。

## 验证与复现

所有最终传输选项按逐位一致检查输出，并保留动态页表、格式、长度、scale、query、
封页、尾页和scratch边界检查。完整模型使用真正归档group2动态库作旧对照，
同时保留原生FP16和同版自制FP16。输出概率诊断单独运行，不参与性能比较。

源码、归档、控制器及原始数据见[实验目录](results/mixed-group-fix-20261128/README.zh-CN.md)。

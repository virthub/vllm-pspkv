# 两页 attention 的控制传输和批量编码优化

本轮在已验证的 `group2` 上减少重复的Q页描述传输，并将两页的Q/P编码作为更多独立行
批量执行。最终模型对照使用 `group2_direct_batch`，旧库保留为对照。
模型权重、native prefill、direct prefill writer、KV表示和精度门限保持原配置。

完整请求的收益未稳定复现，长输入仍未超过原生FP16。当前保留为实验选项，
建议继续维持此前group2配置；详细数据见[实测报告](MIXED_GROUP_PIPE_REPORT_20261128.zh-CN.md)。

## 复用已有 query relay

原AIV1同时向两处GM地址写入页描述：逐页control和两槽query relay。
新preset使AIC在Q-ready后直接读取relay中的offset和mode，省去重复control的
清零、字段设置、64B写入及其完成等待。AIV0仍从同一个relay取得逐页scale和格式信息。

relay槽会在同一次launch内复用，AIC每次读取前都显式失效对应Scalar缓存行。
AIV1只有在AIV0复制完本组header和score后才能复用槽；此时AIC已完成该组QK，
PV所需的mode、offset和有效长度保存在原有pending结构中。

严格P门限下的动态PV选择仍使用原control发布协议。它与已删除的重复Q控制不同：
该选择要等到softmax及P编码完成后才能确定，不能从Q-ready时的页描述推断。
workspace保留原control空间，算子schema与6MiB scratch大小保持一致。

这减少的是代码发出的逻辑GM操作；没有测得相应HBM字节数。
Q/P操作数、score和PV结果的GM桥接仍然存在。

## 批量执行编码并保留逐页决策

两页都为完整INT8页、GQA≤4且Q编码启用时，AIV1分别计算各页的 `Q × Kscale_page`，
将两页视为独立行一次执行 `QuantizePair`。每行仍有独立scale、相同的归约和舍入顺序；
`GroupPairError`恢复各页自己的误差证书或实际NMSE，独立决定INT8或原FP16回退。
高/低分量随后排回原来的逐页矩阵布局。

AIV0仍先处理页0、再处理页1的online softmax，保存各自的alpha与概率最大值。
满足原PV推断条件的两页概率暂存在不同UB行，再批量编码；每页独立保存P scale和误差结果。
PV恢复及两次acc乘加保持原页顺序。严格P门限、混合格式、非法映射和单页组继续走原路径。

短scale数组采用对齐的Vector Gather访问，避免不对齐Vector地址和逐元素Scalar搬运。
新增UB索引空间仅为AIV1的64B及AIV0的96B，没有增加GM scratch或replay时分配。

## 消融选项

所有选项显式选择，默认保持原配置。

| preset | flag | 内容 |
| --- | ---: | --- |
| group2 | 61343 | 原两页完整attention |
| group2_events | 192415 | 常见同类型矩阵使用现有事件依赖；回退/混合/单页保留全等待 |
| group2_pack | 323487 | P打包批量复制；布局未变化时复用非对角零值 |
| group2_pipe | 454559 | events与pack组合 |
| group2_batch | 585631 | 两页Q/P编码批量执行 |
| group2_batch_events | 716703 | batch与events组合 |
| group2_direct | 1109919 | AIC直接读取已有query relay |
| group2_direct_batch | 1634207 | direct与batch组合，最终模型候选 |
| group2_direct_pipe | 1765279 | direct、batch与events组合 |

选择的`group2_direct_batch`保留原Cube完成屏障。精细同步在FP16算子中有收益，
在INT8中收益较小；不把各消融的最好百分比相加。

## 正确性与失败版本

最终库通过4480项主NPU验证、900项对同库group2分支的逐位对照，以及60项动态重放检查。
重放覆盖长度、格式、页表、K/V scale和query变化；其中36项direct检查将旧control区域
填成0xFF，并确认它在常规推断PV路径中保持未写入，输出和有效LSE仍与group2逐位一致。
另保留封页、产生新FP16尾页、超过20核的job调度和scratch边界检查。

初次直接删除全等待在混合回退中出现数值错误及L0A读写冲突，已拒绝并保留日志及库。
编码合并的首版触发UB地址对齐错误，已改为对齐Gather。后续版本的完整测试均包含
这些场景。代码、库、失败日志和逐轮算子结果按版本保存。

## 固定条件下复现

使用空闲卡和新目录；旧库SHA256为
`d88f1e5baf89e4d50a0ef816a383441b6790897bc09ccf585eb44e2920b1a5b5`。
在隔离源码目录运行已有模型矩阵入口：

```bash
bash csrc/attention/pspkv_decode/results/mixed-group-pipe-20261128/reproduce.sh \
  3 /root/zhang/pspkv-group-pipe-reproduce \
  /root/zhang/pspkv-group-20261127/assets/libpspkv-mixed-cube.so
```

完整参数及同卡对照控制器位于`results/mixed-group-pipe-20261128/scripts/`。
B1/32K使用split=5；B1/512和B8/32K使用8，B8/512使用1。
性能使用原生FP16 Graph、旧/新自制FP16和旧/新INT8五路控制，生成32token。
质量回归分别使用4K算术、32K检索提示，生成192token；质量卡不与性能卡拼接计时。

# 下一阶段 decode 优化建议

本文件是下一阶段方案分析，尚未实现或测量以下新方案。
当前已验证版本、原始结果和精度范围仍以
[本轮报告](MIXED_CODEC_REPORT_20261130.zh-CN.md)为准；本文件不改动已封存结果。

## 新核对的 SDK 限制

2026-11-30 在实际使用的镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1`
中只读检查 CANN 9.0 的 2201 路径，没有申请 NPU 或启动模型作业。
关键实现位于：

```text
/usr/local/Ascend/cann-9.0.0/aarch64-linux/asc/impl/basic_api/
  dav_c220/kernel_operator_data_copy_impl.h
```

- `DataCopyUB2L1Impl`：分配 GM workspace，调用 `copy_ubuf_to_gm`，再通过
  `ScmDataCopyMsg` 通知 AIC 从 GM 搬入 L1。
- `DataCopyUB2L1ND2NZImpl`：同样经 GM 中转，再发送 ND→NZ 搬运消息。
- `DataCopyL12UBImpl`：明确报告不支持 A1/B1→VECIN/VECOUT。
- `DataCopyL0C2UBImpl`：明确报告不支持 CO1→CO2。

因此，接口名称中的 UB→L1 不足以证明当前设备上存在直接片上传输。
不能把改成 TSCM 当作删除 GM 中转的方案；这也不等于已经证明所有更底层的
片上交换方式在物理上都不可能。原生 FIA 更快本身也不证明它完全没有 GM 中间结果。

## 优先一：利用 softmax 来源证明，专门优化 P 编码

当前 P 仍走支持任意输入的 paired INT8 通用编码器。
输入重建、误差计算、有限值及范围检查会产生额外 Vector/Scalar 操作。
上一轮通用解析证书还要扫描输入来证明适用域，抵消了部分节省。

下一原型应复用上游已经得到的证明，而不是再扫描一次 P：

1. 只对上游 Q 编码及 QK 恢复具有足够有限性/范围证明的块启用。
2. 结合稳定 softmax 的非负、有界输入及已经计算的 P 最大值，推导保守的
   FP32 paired 编码误差上界。
3. 证明覆盖的正常输入用证书替代重复误差测量；严格预算、下溢和异常输入
   保留原测量与 fallback。单有 `P≤1` 不能无条件推出相对误差足够小。
4. 保留原 high/low payload 和 scale，先要求逐位旧版对照及原精度门限。

这是中等改动、结果较易验证的路线，预计收益需要实测；不能预先称为追平原生的方案。

## 优先二：联合重构 K/V 缩放与块内 P/PV 流水

当前每个 128-token 页拥有独立 K/V scale。
四页虽然批处理，仍需要不同的 Q/P 编码、V 恢复和逐页状态处理。
较大改动可以先研究 512-token 组共享 K/V 的逐通道 scale：

- K scale 共享后，每组可复用一次缩放 Q 及编码。
- V scale 共享后，可以研究跨页合并 PV 输出，再统一应用 V scale，
  减少为独立页输出保留的块对角布局和恢复操作。
- P scale 及 softmax/累加需要配套重构；只让 K 共享、只省 Q，上一轮已经没有净收益。
- 需让任务分块与共享 scale 的组边界匹配，但不扫描或改变当前固定 split 数。

先用真实 28 层 KV 审计这种缩放在**每个原 128-token 页/head**上的 K/V NMSE。
只有各页都满足原预算的组才能走新路径；其余组使用旧编码或 FP16。
P 也须保持现有误差预算，不能只检查整组平均误差来掩盖个别页失败。

随后用不计时的 cache 初始化器测完整 reader，确认收益之后才实现 serving writer。
新增编码和分块会改变数值行为，必须重新通过 greedy、固定上下文 NLL、
物理页复用及 Graph 重放检查。原有 chunk 已有质量门限失败，不能直接推广。

这条路线改动大、潜在空间较大，但通过率、性能和质量均尚未验证。

## 另外两条独立路线

面向 Cube 预排 KV 布局，可把部分 ND/NZ 转换和 V 转置从每个 decode 步骤
移到一次性的 prefill writer。需要同时测 prefill 新增成本和全部 decode 节省，
尤其当前只生成 32 token，不应把一次性编码成本排除。

若目标是 PD 系统 total，独立测真实 INT8 KV 迁移：只发送有效 payload、
格式和 scale，接收端直接消费。当前 allocator 保留 FP16-sized arena，
发送整个 arena 无法兑现压缩的传输收益。应测打包、链路、接收与计算重叠，
不能由单卡 decode 结果推断整个 PD 系统的输赢。

## 验证顺序与收益目标

建议顺序是 P 专用编码的小原型、共享 K/V 缩放的可行性审计及完整 reader 原型，
通过后再改 writer 和完整模型；KV 布局预排作为另一项独立消融。
每步固定 split 和精度预算，计时包含该方案真正增加的工作。

当前新 decode 相对原生仍需整体再降约 12%–14% 才能追平。
只把 decode 拉到原生水平，在本轮 32K/32 输出负载上，对当前 total 的节省约
1.6%–2.5%（按相同 prefill 的反事实计算，不是新实测）。
较大 total 收益还需要处理 prefill 或真实 PD 迁移，或验证更长输出的工作负载。
这些目标不能转换成未经测量的某项内核收益承诺。

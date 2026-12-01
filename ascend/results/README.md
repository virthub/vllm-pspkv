# Ascend 实验结果索引

这些结果对应各报告列出的源码、配置与实验时间，不能视为所有精度和模型的通用结论。
`raw`、`before` 及其他实验目录中的源码快照属于历史证据，运行和修改代码请使用
`ascend/` 与 `vllm/v1/attention/backends/` 中的当前版本。

建议依次阅读：

- [TTFT、128K 长输出与固定输入多 batch 现场对照（10 月 31 日）](2026-10-31-ttft-extended/REPORT.zh-CN.md)：两轮实测，128K 输入、8192 输出的完整请求耗时降低 5.16%、decode 降低 9.48%，两轮输出 token 全部一致；含 TTFT、prefill、batch=1/2/4/8 的负结果、运行脚本与原始表格。
- [FP32 模型 / FP16 KV 完整实验（10月29—30日）](2026-10-29-fp32-fp16/REPORT.zh-CN.md)：128K 输入、512 输出，两轮整模型生成延迟降低 3.12%，计入转换后降低 2.98%；严格 FP32 计算，KV 存储减半。含公平基线修正、短上下文负结果和复现材料；尚未接入 vLLM serving。
- [此前的 FP32 / FP16 KV 硬件通路验收](2026-10-29-fp32/REPORT.zh-CN.md)：历史记录；严格 FP32 矩阵乘检查通过，标准 UB→L1 路径仍需 GM。之后的完整实验采用固定 GM tile 桥接，见上一份报告。
- [量化新增开销优化与 scale / FP4 窗口实验](2026-10-28-quantization/REPORT.zh-CN.md)：16-bit FP8 reader、没有新增输出差异的整模型提速、新页标定与 K/V 独立 scale 消融、FP4 扩窗及更完整质量指标。
- [具体改动](2026-10-28-quantization/CHANGES.zh-CN.md)与[复现命令](2026-10-28-quantization/COMMANDS.zh-CN.md)。
- [Cube 消费端消融与 softmax 优化](2026-10-28-softmax/REPORT.zh-CN.md)：三路 BF16/FP8 消融、UB 向量 softmax、读端 Cast、失败同步实验及整模型复测。
- [本轮修改](2026-10-28-softmax/CHANGES.zh-CN.md)与[复现命令](2026-10-28-softmax/COMMANDS.zh-CN.md)。
- [高并发与长上下文首次实测](2026-10-28-load/REPORT.zh-CN.md)：最高32提交并发、约128K输入、AOT对照与512输出；容量增加，但当前FP8读端未带来吞吐收益。
- [批量适配改动](2026-10-28-load/CHANGES.zh-CN.md)与[复现命令](2026-10-28-load/COMMANDS.zh-CN.md)。
- [最新质量修复与性能复测（10 月 28 日）](2026-10-28-quality/REPORT.zh-CN.md)：FP8 中心化、有限 FP4、BF16 尾窗口、512-token decode 检查，以及仍慢于 BF16 的具体原因。
- [对应代码修改](2026-10-28-quality/CHANGES.zh-CN.md)与[复现命令](2026-10-28-quality/COMMANDS.zh-CN.md)。

此前各阶段报告：

1. [向量编码与 Vector/Cube 流水线](2026-10-27-vector-cube/REPORT.zh-CN.md)：prefill 标量瓶颈、双 Vector 核、V 双缓冲、K 预取，以及整模型同卡消融。
2. [本轮代码修改说明](2026-10-27-vector-cube/CHANGES.zh-CN.md)：实际实现、UB/GM 工作区、动态图及仍未完成的硬件路径。
3. [NVIDIA 策略矩阵与长上下文对照](2026-10-26-nvidia-strategies/REPORT.zh-CN.md)：四精度、独立自适应、8192-token 输入及阶段瓶颈。
4. [策略接线代码修改说明](2026-10-26-nvidia-strategies/CHANGES.zh-CN.md)：新策略路由、编码、RoPE、向量解码和图执行。
5. [前一轮精度策略审计](2026-10-26-precision-audit/REPORT.zh-CN.md)：旧实验策略的完成情况，以及当时与 develop 的差距。
6. [固定 FP8 性能结果](2026-10-26-pipeline/REPORT.zh-CN.md)：直接写入、RoPE 融合、图重放的逐步收益与适用范围。
7. [对应固定 FP8 代码修改说明](2026-10-26-pipeline/CHANGES.zh-CN.md)。
8. [跨层元数据优化](2026-10-25-metadata/REPORT.zh-CN.md)：元数据复用、同步消除与回归验证。
9. [Vector 与融合注意力](2026-10-24-vector-fused/REPORT.zh-CN.md)：较早阶段的算子优化。
10. [Qwen2.5-7B 三格式初始对照](2026-10-23-qwen25-7b/REPORT.zh-CN.md)。
11. [旧版 CUDA 跨平台对照](2026-10-23-cross-platform/REPORT.zh-CN.md)：仅适用于该报告固定的旧版提交。

仓库保留报告、原始请求/输出、配置、测试日志、导出的 profiler CSV 与代码快照。
未提交硬件采集二进制、profiler 数据库、大型 Chrome 时间线和动态库；它们仍在
各报告记录的华为服务器 `/root/zhang/` 原始实验目录中。
构建出的动态库使用报告中的 SHA256 标识，请按源码与工具链重新构建。

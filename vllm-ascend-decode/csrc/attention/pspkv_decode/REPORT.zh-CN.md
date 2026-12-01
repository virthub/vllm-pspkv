# 2026-11-13：Ascend 完整 paged decode kernel 验证

首版完整 attention 已实现并在 910B3 上验证；尚未完成 Cube 流水线、
NVIDIA 三种压缩布局、生产 serving graph 集成或量化质量验收。
本次证明了完整 decode 的功能边界，不证明 INT8 已全面快于原生 FP16。

## 1. 实现与验证边界

算子直接读取分页 INT8/FP16 KV，在 UB 内完成 QK、online softmax、PV，
只把 split 的小型统计量与输出累积量写到 GM，再调用 merge。
没有整份 FP16 KV 临时页；decode 内部没有调用 FIA。
不是 Q/P 也量化为 INT8 的 W8A8 attention。

vLLM adapter 只替换 eager DecodeOnly：同一层的写入、prefill、量化参数
保持原 C8 路径。默认服务和旧 TTFT/CP 测试没有被改为新实现。
完整代码和命令见 [README.zh-CN.md](README.zh-CN.md)。

编译环境为 910B3 / CANN 9.0.0 / torch 与 torch_npu 2.10.0 /
vLLM 0.20.2。Bisheng 编译成功，保留 28 条 host launch cast 上的
`cce_global attribute ignored` 编译告警，原始记录见
[build-final.log](results/build-final.log)。没有将其描述为零告警构建。

## 2. 算子正确性

16 组配置全部通过，与 CPU FP64 attention 比较：

- FP16/INT8 × ND/NZ32 × 4 组形状。
- 长度包含 0、1、63、64、65、127、128、135、255、511、513、769、1025、2049。
- page size 64/128/256，GQA group 1/4/7/8，split 1/4/8/32。
- 随机物理页、共享前缀页、无效填充页指针、非零 K/V offset、逐 channel scale。
- 非法长度/有效页越界保护；图捕获后修改设备长度再重放。

最大绝对输出误差为 **0.000244140625**；FP16 输出采用
`atol=0.002, rtol=0.005`，LSE 采用 `atol=0.002, rtol=0.0002`。
FIA 微基准前，也将同一份缓存的自定义与 vendor 输出做数值比较。

这个误差比较的是“同一份量化 KV 上的 attention 实现”，
没有把量化误差混入算子误差，也没有据此声称原始模型精度不变。

原始数据：[kernel.json](results/final-kernel-results/kernel.json)，
执行记录：[kernel-final.log](results/kernel-final.log)。

## 3. 完整 attention 微基准

每行 Hq=28、Hkv=4、D=128、page=128、split=8。
FP16 与 INT8 均使用相同自定义 attention 模板、ND 布局和相同并行划分。
6 轮交替正反顺序，每轮 30 次，表内为同步 host wall 的每次调用中位数，
包含 Python dispatch 和设备执行，不是 profiler 的纯设备 kernel 时长。
FIA 两列为同形状、同缓存数据的 vendor API 对照，未修改原生实现。

| B | Context | 自定义 FP16 ms | 自定义 INT8 ms | INT8 耗时降低 | FIA FP16 ms | FIA INT8 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 0.02903 | 0.02914 | -0.36% | 0.11196 | 0.11493 |
| 1 | 8192 | 0.13268 | 0.13478 | -1.58% | 0.11235 | 0.11554 |
| 8 | 8192 | 0.88391 | 0.89960 | -1.78% | 0.12743 | 0.16530 |
| 1 | 32768 | 0.49604 | 0.50470 | -1.75% | 0.11406 | 0.11735 |

短输入自定义 kernel API 耗时低于 FIA API；长输入/大 batch 的
Vector 实现明显落后 FIA。相同自定义模板中，INT8 尚未比 FP16 快。
不能拿“自定义 INT8 vs FIA FP16”的短输入差距作为纯量化收益。
初轮观察过约 3.9% 的短输入差距，最终 6 轮复测没有保留该收益。

## 4. 实际 vLLM 请求

Qwen3-0.6B，模型计算 FP16，eager，同一 INT8 C8 参数和 writer，
关闭 prefix caching / chunked prefill，greedy、ignore_eos、固定输出。
使用已有研究 fixture 的静态 scale=0.0625，**未正式校准**。
排除加载模型和 warmup；下表是 `LLM.generate` 的同步 wall time。

| 输入 / 输出 / B | 原 C8/FIA s | 自定义 C8 decode s | 耗时降低 | 轮次 |
| --- | ---: | ---: | ---: | ---: |
| 512 / 64 / 1 | 3.32894 | 3.49624 | -5.03% | 2 轮均值 |
| 135 / 16 / 2 | 0.86703 | 0.81718 | +5.75% | 1 轮接入检查 |

28 层都实际启用新 backend，两个 batch=1 轮次输出 token 完全相等。
batch=1 原始计数每轮为 3528，包含 warmup 与实测两次生成。
最终脚本已经改为只统计实测调用；batch=2 记录为 420 次，
等于 28 层 × 15 个 decode step，两个请求的输出均与 C8/FIA 相同。
batch=2 只有一次正式样本，属于功能检查，不能作为稳定加速结论。

原始记录：[batch=1 JSON](results/results/vllm.json)，
[batch=1 日志](results/vllm-v3.log)，
[batch=2 JSON](results/batch2-results/vllm.json)。

另在物理卡 4 测得未修改的原生 FP16 vLLM 512/64/B1 平均 **3.17298 s**。
C8 对照在物理卡 1，因此这组 FP16 数据仅为参考，不能当作同卡严格对照。
它的生成 token 与未校准的 C8 路径并非完全一致，量化质量仍需验收。
本轮 vLLM 没有返回 request metrics，TTFT/prefill/decode 细分时间没有填造。
数据见 [原生 FP16 JSON](results/baseline-results/vllm.json)。

## 5. 下一步性能工作

当前已经消除了整页反量化回写，但完整 Vector attention 仍有大量
逐 tile、逐 GQA query 的向量乘法和归约，以及 `PIPE_ALL` 同步。
两个 kernel 之间还需要 GM split 累积量交换。
这些是代码可见的候选开销，尚未用 profiler 量化各自占比。

后续应按以下顺序实验，每次保持对照的布局、参数、执行方式一致：

1. 分开测 producer/merge 和 adapter 的 host 开销，按 Hq/Hkv/长度调 split。
2. 检查单 split 的直接输出路径，减少短上下文第二次 launch。
3. 对长上下文开发 Vector/Cube 协作、tile 双缓冲和流水同步，
   不以新增完整 FP16 GM 页为代价。
4. 将设备端 lengths 直接保留在专用 metadata builder 中，
   再完成 serving ACL graph 接入；当前旧接口仍需每 forward 一次 H2D。
5. 单独完成校准、自由生成/NLL/任务集评估，再扩展逐页精度和其他布局。

本次新增文件位于独立 `pspkv-decode-fused` worktree，未替换原服务插件，
未修改旧的 128K dual 测试命令，未停止其他用户的卡上进程。

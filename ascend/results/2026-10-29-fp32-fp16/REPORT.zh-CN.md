# FP32 模型、FP16 KV：融合 Cast 与公平性能对照

在 910B3 上，**128K 输入、单请求、512-token 输出**的完整模型对照中，FP16 KV 的 decode 耗时均值从 **35.447 秒降至 34.342 秒，降低 3.12%**；计入一次性缓存转换后，续写阶段仍降低 **2.98%**。两轮顺序相反，生成的 512 个 token 均与 FP32 对照完全一致。KV 存储从 36.141 GiB 降为 18.070 GiB，计算仍保持严格 FP32。

对应 attention kernel 约 **1.134 ms**，比直接读取 FP32 KV 的最优已测 Cube 对照 **1.267 ms** 降低约 **10.5%**。短上下文尚未普遍提速；本报告不把局部收益外推到所有工作负载。

模型为 Qwen3-4B-Instruct-2507，同一份 BF16 checkpoint 转成 FP32 加载。模型参数、projection、QK、softmax、PV 和输出均为 FP32，关闭 HF32；FP16 只用于 KV 存储。转成 FP32 不会增加 checkpoint 原有权重信息。本轮是 Transformers 控制批量的完整模型实验，尚未接入 vLLM paged allocator 和 HTTP 连续批处理。

## 实验配置与基线

- 物理 NPU4，Ascend 910B3，固件 7.8.0.2.212，CANN 9.0.0。
- Python 3.11.15，PyTorch 2.10.0+cpu 与 torch-npu 2.10.0，Transformers 5.5.3。`+cpu` 是 PyTorch 包标记；实际张量与自定义 kernel 运行在 torch-npu 注册的 NPU 后端。
- Qwen3 配置为 36 层、32 Q head、8 KV head、head dimension 128。相同权重、输入、静态 batch、输出长度；贪心生成，固定长度忽略 EOS。
- 整模型均为 eager。每阶段边界同步 NPU，分别记录 prefill、一次性缓存转换、decode 与总耗时。第一个生成 token 由 prefill 得到，512-token 测试的 decode 计时包含后续 511 步。
- 最终性能预热使用相同实际缓存容量、8K 输入和 8-token 输出，记录为 `warmup=true` 并排除；正式每轮仍重新计算全部 128K prefill。两轮配置顺序相反。
- 长输入由 `raw/text.txt` 的文本 token 重复拼接到目标长度，静态 batch 使用相同文本；它检验缓存容量、访存与计算，不能作为真实 128K 文档理解能力的证明。完整请求计时覆盖设备上的模型计算，不含 HTTP 和结果传输。

主 FP32 对照为同一 Cube 实现的**直接读取路径**：完整 FP32 tile 直接由 Cube 从缓存读取，只有末尾不足 tile 的数据需要补零暂存。额外检查了两条独立基线：

1. FP32 分组 BMM：不展开 GQA K/V，计算完整容量并 mask 未使用尾部，避免长度切片可能导致的内部连续化拷贝。
2. 厂商 `npu_fusion_attention`：FP32 路径通过随机值和 QK/PV 低位敏感检查；FP32 query 与 FP16 K/V 的混合输入被拒绝。在当前形状下它比 BMM 和自定义 Cube 慢。专用 `npu_fused_infer_attention_score` 的 FP16 控制调用成功，FP32 query 被拒绝。

厂商通用 FlashAttention 在本安装组合的图捕获比较中失败，相关 allocator 状态错误保留于原始日志；补充比较统一使用 eager NPU 事件计时，没有混用两种计时方式来制造差距。

## 实现与数据流

最终消费者为 [pspkv_fp32_cube_pipe.asc](../../native/pspkv_fp32_cube_pipe.asc)，其 FP32 完整 tile 直接读取缓存，FP16 路径为：

```mermaid
flowchart LR
  A[GM: FP16 KV] --> B[MTE2: 读取下一个缓冲]
  B --> C[Vector UB: Cast 成 FP32]
  C --> D[MTE3: 固定 GM FP32 tile]
  D --> E[Cube: FP32 QK]
  E --> F[Vector: FP32 online softmax]
  F --> G[Cube: FP32 PV / 输出]
```

FP32→FP16 是有损浮点舍入；FP16 值可由 FP32 精确表示，不需要 FP8/FP4 的缩放或 LUT。Cube 的两个 Matmul 均显式 `SetHF32(false)`，概率也保持 FP32。

关键优化如下：

- **GQA 复用**：一份转换后的 K/V 供同组四个 Q head 使用。
- **双缓冲 Cast**：两份 16 KiB FP16 输入缓冲和两份 32 KiB FP32 输出缓冲，由 TQue 管理依赖，使 MTE2 读取、Vector Cast、MTE3 写出重叠；每个完整 2048-token tile 结束时才完成必要的全阶段交接。
- **两路 Vector 与 Cube 重叠**：分别准备 K、V；V 使用两份 GM tile，异步 PV 期间预取下一块 K。
- **复用 UB**：query 写入 GM 暂存后，其 8 KiB UB 区域改作后续 softmax 广播与输出 scratch，使转换流水线符合 UB 容量限制。跨 tile 的 softmax 状态留在 UB，避免逐 head 读回标量。
- **融合 writer**：[pspkv_fp32_writer.asc](../../native/pspkv_fp32_writer.asc) 将 decode 新 token 的 K/V Cast 和目标槽写入合并。FP32 对照也使用同一 writer 优化。
- **模型接线**：[fp32_model_experiment.py](../../fp32_model_experiment.py) 使用 typed 静态缓存，无 stack/cat、无全上下文 FP32 解码影子。

这不是 UB→L1 直连：转换后的 FP32 tile **仍经过固定 GM 工作区**，softmax 与 Cube 之间也存在 GM 交接。不能声称完全没有 FP32 临时写回，也没有硬件计数器证据证明这些 GM 访问全部命中 L2。消费者工作区为 128 MiB，与上下文长度无关。

## Prefill 与 decode 分离量化

`--quantize-after-prefill` 使用以下流程：

1. prefill 使用 FP32 KV 和相同的 FP32 分块 attention。
2. prefill 完成后逐层把 KV 转成 FP16，释放该层 FP32 缓存。
3. 新 token 使用融合 writer，decode 从 FP16 缓存读取。

转换耗时计入 prefill 与总耗时。这样避免 prefill 中反复把历史 FP16 KV tile 展开成 FP32。代价是 **prefill 峰值仍需容纳 FP32 KV**；不能把最终 KV 存储减半说成整进程显存或最大输入长度已经翻倍。权重仍是 FP32。

## 基线修正与逐步性能结果

所有行均为严格 FP32 算术，精度名称指 KV 存储。下表为 128K×1 的 kernel 耗时；各版本从已测 split 数中选最优配置的多轮中位数，不取某次运行的最小时间。

| 版本 | 主要变化 | FP32 KV（ms） | FP16 KV（ms） | 结论 |
| --- | --- | ---: | ---: | --- |
| Vector v4 | 修复跨 tile UB 复用同步 | 4.625 | 4.689 | Cast 与向量调度遮蔽读取收益 |
| Vector v8 | 转置 V、广播与归约、向量 softmax、128-token tile | 2.317 | 2.245 | 仍慢于 BMM |
| Cube v1 | 2048-token tile；两种精度均经 Vector/GM 暂存 | 1.552 | 1.451 | FP32 仍有可去掉的 KV 复制，不能用来宣布最终胜利 |
| Cube v2 | FP32 完整 tile 直接读取缓存 | 1.267 | 1.438 | 公平对照下，FP16 反而慢约 13.5% |
| Cube v3 | Cast 批次 64→128 token；复用 UB | 1.267 | 1.267 | 基本打平 |
| Cube v4 | 双缓冲队列交叠读取、Cast、写出 | 1.276 | 1.134 | 也优于更快的 v2 FP32 对照，约 10.5% |

v1 的整模型测试曾显示相同转存路径下约 3.8% 的 decode 差距，但它不是最终公平基线，结果只保留为历史消融。发现 FP32 多余复制后已更正，后续整模型重新验证 v4 与直接读取的 FP32 路径。

最终 v4 的统一 eager 微基准为五轮、每轮十次；完整 split 配置与波动保留在 `raw/micro-cube-v4.json`。厂商补充测试见 `raw/micro-vendor-eager.json`。

| 输入×batch | FP32 BMM（ms） | FP32 Cube 直接读取（ms） | FP16 Cube 双缓冲（ms） |
| --- | ---: | ---: | ---: |
| 8192×1 | 0.136 | 0.083 | 0.102 |
| 8192×16 | 1.057 | 1.302 | 1.147 |
| 32768×4 | 1.148 | 1.291 | 1.141 |
| 131072×1 | 1.765 | 1.276 | 1.134 |

短上下文仍未胜过最好的 FP32 对照；8K 大 batch 的 BMM 也更快。本轮不能宣称所有负载或所有量化策略都会提速。

## 最终整模型性能

`raw/perf-cube-v4-128k.json` 已完整结束。正式数据为 131072 输入、静态 batch 1、512-token 输出，两轮反向顺序；排除相同容量的 8K 预热。以下为两轮均值，不使用带 NLL/KL 同步的质量测试时间。

| 指标 | FP32 KV，Cube 直接读取 | FP16 KV，双缓冲 Cast | 结果 |
| --- | ---: | ---: | --- |
| KV 存储 | 36.141 GiB | 18.070 GiB | 减少 50% |
| Decode：后续 511 步 | 35.447 s | 34.342 s | 延迟降低 3.12% |
| 一次性缓存转换 | 约 0 s | 0.04895 s | 已计入总耗时 |
| Decode＋一次性转换 | 35.447 s | 34.391 s | 延迟降低 2.98% |
| Decode 吞吐 | 14.416 token/s | 14.880 token/s | 提高约 3.22% |
| Prefill＋转换 | 460.255 s | 455.900 s | 包含公共 prefill 波动 |
| 完整请求 | 495.702 s | 490.242 s | 本次均值降低 1.10% |
| 峰值已分配内存 | 51.903 GiB | 51.903 GiB | 未降低，prefill 仍为 FP32 |

| 轮次 | FP32 decode | FP16 decode | 生成延迟降低 | FP32 / FP16 完整请求 |
| --- | ---: | ---: | ---: | ---: |
| 0：FP32→FP16 | 35.433 s | 34.362 s | 3.02% | 497.678 / 492.688 s |
| 1：FP16→FP32 | 35.461 s | 34.322 s | 3.21% | 493.726 / 487.796 s |

计入一次性转换后，两轮的续写延迟分别降低 2.88%、3.07%。完整请求的差距包含公共 prefill 波动，不能把 1.10% 全部归因于量化；只有两轮长输入复测，也不足以建立生产环境的稳定性或显著性结论。生成阶段的两轮差距方向一致，且没有给 FP32 完整 tile 增加额外复制。

## 数值与模型质量

最终 v4 的 48 项 CPU FP64 attention 对照全部通过，覆盖 12 组长度、FP32/FP16 存储、1/4 个 split，包括 128K；batch 2 的两个请求长度不同，未使用尾部填 NaN。最大绝对误差 9.303e-7。16 项分块因果 prefill 对照、4 项 writer 检查也通过；writer 同一图重放中修改长度和目标槽，结果与框架转换逐值一致。

严格 FP32 还使用低位敏感检查：BMM、M=1/512 的模型线性路径，以及厂商通用 FP32 attention 的 QK/PV 均保留预期低位，避免把仅有 FP32 输入/输出 dtype 的降精度计算算作 FP32。

最终 v4 与直接读取 FP32 KV 的 Cube 对照进行配对质量回归。3/135/8192 输入各三个文本窗口、每窗口 127 个真实续写位置，总计 **1143 个位置**；所有缓存有限，top-1 全部一致。PPL 是这些续写位置上的后缀指标，KL 每窗口采样四个位置，不是完整 WikiText PPL。

| 输入 token | FP32 后缀 PPL | FP16 后缀 PPL | 相对变化 | Top-1 一致率 | 平均采样 KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 14.063952 | 14.063238 | −0.005079% | 100% | 7.57e-8 |
| 135 | 11.548668 | 11.548606 | −0.000532% | 100% | 1.65e-7 |
| 8192 | 4.550644 | 4.550626 | −0.000407% | 100% | 1.79e-7 |

四个带 chat template 的任务为英文乘法、中文加法、字段查找及 8435-token 验证码检索，两路均 **4/4 正确**，回答依次为 323、42、29、7183。两轮 128K 自由生成各 512 个 token，与各自 FP32 对照逐 token 一致，因此这些样本的重复 4-gram 指标也相同。这些是小型质量回归，不能据此保证所有文本、所有长度都无质量损失。原始记录为 `raw/quality-cube-v4.json` 与 `raw/task-quality-cube-v4.json`；旧 v1 质量结果仅作为历史数据保留。

## 失败尝试与适用范围

- 初版 Vector 在跨 tile 时，后续 GQA head 被下一次 DMA 覆盖；把标量状态改成 UB 未能修复，补 `V_MTE2` 依赖后通过。另修复了非对齐 Duplicate 的硬件异常，失败数据不计入性能。
- 整份 FP16 KV 展开为 FP32 GM 张量再做 BMM 的诊断路径更慢，未采用。
- FP32-A / FP16-B 的直接 Matmul 编译探针在当前 SDK 的 ND→NZ DataCopy 类型匹配处失败。它说明已测标准接口不可用，不是所有底层硬件实现都不可能。
- 本实验只验证 Qwen3-4B 所需的 head dimension 128、GQA group 4。缓存是连续 typed tensor，尚未覆盖 vLLM paged allocator、请求抢占、HTTP 连续批处理或多卡。
- 这是 FP32→FP16 新实验；不能将结论外推到原 BF16→FP8/FP4 后端。

## 剩余开销与收益边界

本次主要缩短 decode 的 KV 消费路径。权重读取、projection 等共同计算没有改变；长输入的 FP32 prefill 也没有加速，因此不能期待整次请求取得与 attention kernel 相同的收益。一次性缓存转换必须计入收益，不能将它移到计时外。

消费者仍保留 FP32 tile 的 GM 桥接、online softmax 与 Cube 的交接和跨核同步。真实生成期间还会不断变化有效长度，并出现不足 2048 token 的尾 tile；整模型与固定长度微基准的访存和调度条件不同。本轮没有硬件计数器数据，不能把两者的收益差精确归因到某个流水阶段，也不能声称已经证实 KV 的实际 HBM 流量减半。下一步有价值的工作是测量这些桥接与尾 tile 的时间，再决定是否继续优化，而不是放宽 FP32 算术精度。

## 原始材料与复现

服务器隔离目录 `/root/zhang/pspkv-fp32-run-20261029`，仅使用物理 NPU4。模型位于 `/root/vllm-ascend-smoke-cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507`。

见[复现命令](COMMANDS.zh-CN.md)、[汇总 JSON](summary.json)、[manifest](manifest.json)、`raw/` 日志及 `source/` 源码快照。动态库和模型不进入 Git，以 SHA256 标识。前一份[硬件通路验收报告](../2026-10-29-fp32/REPORT.zh-CN.md)为历史记录。

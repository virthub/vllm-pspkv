# PSP-KV 跨 NVIDIA / Ascend 论文可行性与相关工作复核

日期：2026-11-14。范围是整个 PSP-KV 项目，包括 NVIDIA/CUDA 与 Ascend C 两端。

> 最新用户约束：旧 A100 / L40 / 4090 测试不进入论文证据；NVIDIA 正式实验待在 RTX 5090 重测。
> 当前写作入口是 [OSDI 框架](paper/OSDI_OUTLINE.zh-CN.md) 和 [英文草稿](paper/draft.md)。
> 本文是相关工作与实现审计材料，不是已完成的 OSDI 实验结果。
本次核对本地工作区、缓存的 `origin/develop=c2fb80a`（2026-11-12）、已有原始结果和在线论文。
没有重新拉取远程分支，也没有重新运行模型推理；重新运行了已有任务评测 JSON 的统计汇总。
本文新增，不覆盖此前研究材料；旧材料中的实现状态需要按提交和实验日期解释。

## 1. 现在能否开始写

可以开始写背景、问题定义、系统结构、已实现方法、相关工作和初步实验。
目前适合组织为“精度策略、分页管理与硬件执行协同设计”的系统论文草稿。
不能直接写成“首次提出重要度量化”“首次分别量化 K/V”“首次融合反量化 attention”，
也不能把已有所有优化组合起来便认定具有新的学术贡献。

建议工作标题：

英文题目：**PSP-KV: Precision-Scalable Paged KV Caching across GPUs and NPUs**

中文：**PSP-KV：面向 GPU 与 NPU 的精度可扩展分页 KV 缓存系统**。

标题中的跨平台应指一个共同问题和接口在两种架构上的实现与评估，
不是 NVIDIA 与 Ascend 混合在同一个分布式请求中执行，也不要求两端只能使用同一种数值格式。
目标是相同质量、容量和服务指标下，选择各硬件实际可高效执行的格式与 kernel。
是否达到投稿要求，取决于后续能否建立清楚的差异、因果归因和强基线结果，不能从工程量直接推断。

## 2. 用户提出的四个点，对应什么贡献

| 方向 | 当前实现或证据 | 适合怎样写 | 尚缺什么 |
| --- | --- | --- | --- |
| `f(K,V)` 重要度分析 | 用户确认指当前 K/V 重建 NMSE 联合门限 | 量化重建误差判据；研究其是否能预测 attention/任务损失 | 与简单幅值、随机、attention-aware 等分配的同预算比较；尚非已证明的语义重要度 |
| K/V 分别量化 | CUDA 新 develop 有独立格式编码和 K/V scale；Ascend 新混合路径独立逐通道 scale | 区分分别估计 scale、分别选择位宽、分别选择粒度这三件事 | Ascend 新路径 K/V 仍共用 FP16/INT8 格式，不能声称已实现独立位宽 |
| 不同硬件适配 | NVIDIA 三布局及矩阵路径，Ascend 混合页完整 Vector attention；两端都有历史实验 | 共同精度/分页抽象与不同硬件执行路径的设计取舍 | 同版本、同模型和请求的跨平台协议；格式不完全一致时需说明 |
| 自制 attention kernel | CUDA Enhanced 和 Ascend decode 都包含 QK/softmax/PV；不只做反量化 | 压缩页直接消费、GQA tile 复用、scale 移位处理与执行代价分析 | 对 vendor 路径和同自制 kernel FP16 的消融；证明量化额外收益而非调度差异 |

### 2.1 `f(K,V)` 的准确数学含义

对某一层、物理页、KV head，在候选编码完成后定义：

```text
eK = sum((K - K_hat)^2) / (sum(K^2) + epsilon)
eV = sum((V - V_hat)^2) / (sum(V^2) + epsilon)
f(K,V) = max(eK, eV)
```

当前 Ascend 自适应策略在完整页上要求 K/V 误差均有限且 `f <= tau` 才使用 INT8；
否则保留 FP16。尾页不参与这一压缩决策。`epsilon=1e-20`。
代码是 `vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_kv.asc::SealPages`。
这是 **NMSE，不是 RMSE**，也不是累计 attention 分数。

分别归一化可以避免幅值更大的 K 或 V 支配合并误差，取 max 则避免一路低误差掩盖另一路高误差。
这解释了设计动机，但本身还不是新颖性或任务质量保证。

一个页可以“容易量化但语义重要”，也可以“难量化但几乎不被关注”。
attention 输出扰动还取决于 query、softmax 权重和 V：
一阶分析有 `delta_output ≈ delta_attention × V + attention × delta_V`，
其中 `delta_attention` 又受 `query × delta_K` 和 softmax Jacobian 影响。
因此不能只凭小 KV NMSE 宣称任意未来 query 下输出损失有界。
这类 K/V 敏感性分析已有 [QAQ](https://arxiv.org/abs/2403.04643) 等先例。

可争取的研究问题是：**这种不要求保存完整 attention 分数的页级判据，能否以足够低的在线成本，
在给定预算下达到接近更昂贵判据的质量，并在两个后端兑现收益？** 当前尚未验证。

### 2.2 K/V 分开的三个层次

1. 独立 scale：`scale_K != scale_V`。新 Ascend 版本已实现。
2. 独立位宽：例如 K16/V8、K8/V16。新 Ascend 混合页尚未实现；CUDA 有部分独立格式路径。
3. 独立量化轴：例如 K 按通道、V 按 token。新 Ascend 目前两路均按页内通道缩放，不是完整 KIVI。

论文必须明确贡献是哪一层，不能把独立 scale 写成已经完成非对称位宽分配。

## 3. NVIDIA 和 Ascend 的证据一起组织

### 3.1 NVIDIA 代码不能继续按旧 FP8-only 印象描述

缓存 `origin/develop=c2fb80a` 中：

- `csrc/attention/psp_kv/common/quantization_utils.cuh` 有独立 K/V 格式编码、16维 scale group 和 INT8 格式哨兵。
- `common/quantize_and_scatter_kernel.cu` 的幅值自适应分别处理 K/V，
  但它不是新 Ascend 路径的重建 NMSE 判据；两端的策略语义还未统一。
- `enhanced/paged_attention_enhanced.cu` 包含 FP8、INT8/INT4 Tensor Core decode 分支。
  INT8 分支会在 kernel 内量化 Q 后做整数 QK，V 的处理与 PV 仍需按具体分支说明。
- Basic 是先生成 staging 再消费的路径，可作为实现代价对照。
- BTKV 的 wrapper 仍明确写明 reference kernel 不消费 TMA descriptor。
  不能根据目录名或参数名声称已发挥 TMA 加速。

本地 Ascend 主工作区 `HEAD=14c2fce` 与缓存 develop 不同；关键 NPU 新文件尚在工作区。
论文 artifact 需要固定两端源码、配置、编译架构及结果文件的版本对应关系。

### 3.2 NVIDIA 论文实验全部待 RTX 5090 重测

按用户最新要求，旧 A100、L40、4090 结果全部退出论文证据，
不用于动机图、主结果、参数选择、预期收益、硬件归因或新方法失败判断。
原始日志保留归档；保留不表示可再次引用。新稿不导入其统计表。

RTX 5090 上的正式结果尚未完成。本轮不填入任何 GPU 加速、容量或质量数字。
必须核实新版本的实际 kernel dispatch、原生低精度指令和评测方法。
硬件支持与某一次 kernel 是否使用该能力是两回事；不把旧测试排除原因写成
“L40/4090 没有 FP8”，NVIDIA 的 [Ada 架构说明](https://www.nvidia.com/en-us/technologies/ada-architecture/)
明确包含 FP8 Tensor Core。

### 3.3 新混合路径：目前能支持的性能结论

来源：[混合精度报告](../vllm-ascend-decode/csrc/attention/pspkv_decode/MIXED_REPORT.zh-CN.md)。
910B3、Qwen3-1.7B、B=1、输入512/输出64、eager、两轮均值：

| 路径 | 完整请求秒 | 相对原生耗时降低 | 相对同 kernel FP16 耗时降低 |
| --- | ---: | ---: | ---: |
| 原生 FP16 | 3.337272 | — | — |
| 同自制 kernel FP16 | 2.562079 | 23.23% | — |
| 完整页 INT8、尾页 FP16 | 2.572793 | 22.91% | −0.42% |
| 自适应 FP16/INT8，1e-4 | 2.678578 | 19.74% | −4.55% |

自适应策略有效 KV payload 减少43.28%，但 arena 仍预留528,482,304B。
因此不能写“已令分配器容量增加43.28%”或“量化令推理提速19.74%”。
后一个数字还包含自制 attention 实现差异；量化相对同实现 FP16 暂无额外正收益。
135输入/192输出补充测试验证 decode 新页关闭和尾页生命周期，但不是长上下文性能结果。

更早四模型固定 scale 优化版有11.66%–19.23%的原生相对收益，
属于另一条固定 INT8 路径，不能与这里的自适应质量结果拼成同一个配置。

### 3.4 11月14日任务集质量证据

来源：[任务评测原始报告](../ascend/results/2026-11-14-mixed-eval/REPORT.zh-CN.md)。
已从原始 JSON 重新计算统计汇总，与表格一致：

| 数据集 | 样本数 | 原生 FP16 | 自适应 INT8/FP16 | 差值 |
| --- | ---: | ---: | ---: | ---: |
| MMLU-Pro | 500 | 30.20% | 30.20% | 0.00 pp |
| GSM8K | 300 | 65.00% | 66.33% | +1.33 pp |
| HumanEval | 164 | 18.29% | 17.07% | −1.22 pp |

这是 Qwen3-1.7B 的初步任务证据，已不局限于单条短句。
配对检验未发现显著差异，不等于已证明质量等价或非劣；需要预先定义可接受损失，
报告配对差值置信区间，按功效增加样本并加入同 kernel FP16 对照。
三个审计样本证实发生 INT8 选择，但不能把其 INT8 占比当成完整测试集平均值。

写论文前还需修订评测口径：

- 报告把旧四模型固定 INT8 速度归到新 MIXED_REPORT，需区分配置。
- 报告称 FP16 页走“原生路径”，但代码中混合页都由自制 reader 消费，FP16 页走其中的 FP16 分支。
- MMLU 是生成后解析选项，不是直接对候选答案比较 logits；不能称“500题 argmax 全同”。
- HumanEval harness 会对 completion 调用 `strip()`，需检查是否移除了函数体首行缩进，
  并对齐可靠的标准评测实现；本次只核对统计，没有重新执行生成代码。
- 两模式使用不同物理卡；质量比较仍需控制设备数值差异，性能主表应交换卡并配对运行。

以上不删除已有结果，而是说明其作为正式论文证据的边界。

## 4. 直接相关文献与方法差别

以下为本轮在线核实的原始论文/官方论文页面；没有独立复现对方的性能数字。
预印本只按预印本对待。“可能的差别”需要实验，不构成新颖性保证。

| 工作 | 已有思想或方法 | 与本项目的关系 |
| --- | --- | --- |
| [PagedAttention，2023](https://arxiv.org/abs/2309.06180) | 分页 KV 的动态内存管理与共享 | 我们研究页的精度和执行；分页本身来自已有基础 |
| [KIVI，2024](https://arxiv.org/abs/2402.02750) | K 按通道、V 按 token，低比特量化和高精度残余缓存 | K/V 分开及保留尾部均不是新概念；须比较相同预算下的质量 |
| [KVQuant，2024](https://arxiv.org/abs/2401.18079) | pre-RoPE、通道量化、异常值与灵敏度处理 | 需要说明采用何种误差粒度及为何能降低总执行代价 |
| [MiKV，2024](https://arxiv.org/abs/2402.18096) | 按重要性保留不同精度的 KV | 排除“重要 KV 高精度”作为首创；我们当前指标是重建误差而非语义重要性 |
| [QAQ，2024](https://arxiv.org/abs/2403.04643) | 分析 K/V 不同量化敏感性并设计 attention-aware 策略 | 与 f(K,V) 和 K/V 独立控制直接相关，必须精读对照 |
| [ZipCache，2024](https://arxiv.org/abs/2405.14256) | normalized attention 重要度与兼容快速 attention 的近似 | 对照我们不依赖完整 attention 分数的判据；不能只声称兼容融合 attention |
| [VATP，2024](https://arxiv.org/abs/2406.12335) | attention 分数结合 V 向量范数评估重要性，用于剪枝 | 即使“把 V 纳入重要度”也已有先例；其目标是剪枝，不能等同于量化 |
| [KVTuner，2025](https://arxiv.org/abs/2502.04420) | 离线搜索层级 K/V 精度对 | 对比在线页级重建判据与离线层级计划的质量和决策开销 |
| [QServe，2024/2025](https://arxiv.org/abs/2405.04532) | W4A8KV4 算法系统协同、降低解量化开销与融合 attention | 压缩与算子联合设计已有；须强调两架构具体实现与可验证新机制 |
| [SageAttention，2024/2025](https://arxiv.org/abs/2410.02367) | 低比特 attention 计算加速 | attention 计算量化不等于分页 KV 存储量化，不能不加限定比较其 kernel 速度 |
| [Kitty，2025预印本](https://arxiv.org/abs/2511.18643) | Key 通道混合精度、页布局及运行时协同 | 页布局与混合精度结合已有人做；我们整页/head 的格式选择不同于页内通道 boost |
| [Minima-KV，2026预印本](https://arxiv.org/abs/2608.23834) | FP8/TQ3 混合格式页、直接异构 decode、无全量 dense shadow | 与混合页完整 attention 极接近；不应声称首个直接读取混合页的 attention |
| [InnerQ，2026预印本](https://arxiv.org/abs/2602.23200) | 硬件友好的量化分组和数据复用，降低 decode 解量化代价 | 对照本项目 scale 放置、GQA 复用与端到端开销；不能把硬件感知本身当独有贡献 |
| [RateQuant，2026预印本](https://arxiv.org/abs/2605.06675) | 按 quantizer 校准失真曲线，求混合位宽分配 | 跨硬件格式不同时，同一误差门限/重要度不保证最优；与未来代价模型相关 |
| [HqeKV，Findings ACL 2026](https://aclanthology.org/2026.findings-acl.201/) | 联合 K/V 重要度与量化/驱逐动作选择 | f(K,V) 的邻近工作，采用 attention 与 V 范围，非当前归一化重建误差 |
| [MixKVQ，ACL 2026](https://aclanthology.org/2026.acl-long.326/) | Key 通道量化难度结合 query 相关性，V 按 token 量化 | 说明“量化难度”和“对 query 的重要性”应区分，我们需要测误差代理的边界 |
| [KVarN，2026预印本](https://arxiv.org/abs/2606.03458) | 旋转、双轴归一化，研究长生成误差累积 | 质量实验必须包含长输出，不应只有静态 PPL/短输出 |
| [HiFloat，ACL Industry 2026](https://aclanthology.org/2026.acl-industry.57/) | Ascend 低比特格式和 KV 评测 | 不应声称首个 Ascend 低比特 KV 研究；也不自动证明其格式在本卡/软件组合可用 |
| [Multi-Scale Dequant，2026预印本](https://arxiv.org/abs/2605.13915) | 分离计算单元的解量化瓶颈及低精度激活分解 | 与 NPU 数据路径相关；其模拟/分析和我们的真卡实测需区别 |
| [TurboQuant，2025/2026](https://arxiv.org/abs/2504.19874) | 随机旋转和近最优失真率的在线向量量化 | 更强 codec 的参考；不是我们简单对称 INT8 的同方法实现 |

优先精读顺序：QAQ、KIVI、KVTuner、Kitty、Minima-KV、QServe；
如把 f(K,V) 作为主贡献，再重点精读 HqeKV、MixKVQ、ZipCache、RateQuant。

## 5. 建议的贡献组织：三项互相支撑

### C1：低开销、页生命周期感知的精度控制（候选贡献）

把策略单元明确为层×物理页×KV head，尾页写入、页关闭、误差判决、回退、回收有统一语义。
研究 f(K,V) 对质量损失的预测能力及其成本，而不是给 NMSE 换个名字称新算法。
NVIDIA 端也应实现并验证相同判据，或明确比较两种不同策略，不能直接声称已经统一。
尾页保高精度、按页关闭和误差回退各自都可能已有先例；新意需落在具体机制与结果上。

### C2：精度与分页存储/执行的接口（已有实现基础，收益待补）

分离逻辑精度决策与物理编码/布局；设备能力决定 codec、scale 粒度、kernel 和分配方式。
共同接口并不意味着两端 byte layout 相同，也不意味着 FP8 与 INT8 数值等价。
采用单 arena 还是分格式 pool 需要实测碎片、查址、压实和容量，而不能凭结构断言更优。
目前新混合路径仍按 FP16 预留；不能把旧变长 arena 的容量数字转移给新路径。

### C3：GPU/NPU 两端的直接压缩页 attention（已有实现，因果结论待补）

CUDA 分析 SIMT/Tensor Core、异步加载、GQA 与 scale 分组；
Ascend 分析 UB/Vector、tile 复用、scale 处理、split/merge 和 kernel launch。
共同的问题是“少搬运多少字节，新增多少转换、寻址、选择和同步”。
只有给出同 kernel FP16、相同策略与 codec 的对照，才可把额外收益归因于压缩。
“自己写了一个 kernel”是工程事实，具体减少哪项不可避免代价才是论文论点。

CP/低精度通信可作为扩展实验；若与主方法不能形成同一个问题和实现，放附录或后续工作。
不建议将所有历史 FP32、FP4、CP、图重放实验堆进同一篇正文。

## 6. 最值得新增的实验和判定标准

| 优先级 | 实验 | 关键控制 | 回答的问题 |
| --- | --- | --- | --- |
| P0 | f(K,V) 分配消融 | 同压缩率/FP16比例，比较固定INT8、随机回退、K-only、V-only、max、均值及已有重要度 | f 的质量收益是否超过简单策略？ |
| P0 | 同 kernel FP16 / INT8 / mixed | 同布局、调度、graph、模型、请求、卡；分别记写入、选择、读取、attention与合并 | 量化自身在什么场景净收益为正？ |
| P0 | 新版 NVIDIA 实测 | 固定 c2fb80a 或后续 commit，验证整数/FP8实际 dispatch；在RTX 5090上重新验证INT8/FP8等支持路径 | 代码路径而非旧日志是否支持 GPU 结论？ |
| P0 | 同配置质量和性能 | 同模型、门限、scale、kernel、池与输入；质量集另留校准/测试划分 | 是否存在一个同时满足质量、内存、延迟目标的配置？ |
| P1 | 长上下文/高并发 | 输入512/8K/32K起，显存允许再64K/128K；B=1/4/8/16；同预算与同batch分别测 | 减少KV字节何时转化为吞吐/容量收益？ |
| P1 | K/V 分离 | 共享scale、独立scale；同平均字节下K8V16/K16V8/K8V8；需先补Ascend独立格式 | 收益来自哪种“不对称”？ |
| P1 | 真实容量/生命周期 | 分配释放、多请求、prefix共享另测；比较fixed span、compact、分格式pool | payload减少能否变成实际可调度容量？ |
| P1 | 泛化质量 | 至少另一模型族；MMLU/GSM8K/HumanEval、长文任务、长输出、NLL；配对差值区间 | 误差门限对任务和长度是否泛化？ |
| P2 | 数据路径与代价模型 | 实测HBM流量/有效带宽/占用与trace，不能只按源码推测 | GPU和NPU收益差异能否预测？ |

跨平台分两层比较：

- **共同 INT8 控制**：对齐页大小、scale 粒度、舍入、误差门限与生命周期，隔离架构差异。
- **各自最佳可用格式**：CUDA FP8/INT8/INT4 与 Ascend FP16/INT8 各自相对本机 vendor 基线，
  在相近质量与内存约束下比较 Pareto 曲线，不直接用毫秒横排断言谁更强。

GPU现有整数 Tensor Core 分支还量化 Q，而新 Ascend 不量化 Q；若采用此分支，
应视为“各自优化”的比较，或补一个不量化 Q 的共同语义控制。
同模型跨硬件不要求逐bit输出相同，分别验证算子误差及对本机高精度基线的任务质量。

TTFT、TPOT、完整请求、tokens/s、P95/P99与SLO goodput要明确计时范围。
当前短测的prefill列实际是CPU可见首token时间，不是纯prefill kernel总和。
至少报告重复次数、分布和资源竞争，不能把1%–2%的共享节点波动当稳定加速。

可用一个待验证的代价分解组织实验：

```text
净收益 = 减少的 KV 读取/传输时间
       - 编码与决策摊销
       - decode 转换/scale/查址新增时间
       - 新增同步与合并的暴露时间
```

重叠部分必须按依赖关键路径计算，不能简单相加。该式是实验模型框架，不是已拟合验证的定理。

## 7. 现在可以动笔的目录

1. Introduction：低精度KV不自动更快；质量、分页存储和执行必须共同考虑。
2. Background and Motivation：vLLM分页、GQA、KV存储与attention计算精度分离；GPU/NPU差异。
3. Precision Policy：定义 f、scale、阈值、粒度、完整页与尾页，说明代理误差的限制。
4. Paged Cache Design：格式、offset、scale、写入/关闭/回收；区分两端物理实现和未完成容量管理。
5. Attention Execution：CUDA与Ascend分别说明完整计算路径、数据复用和新增代价。
6. Evaluation：原生、同kernel高精度、固定低精度、自适应、强相关工作；质量/容量/延迟联合表。
7. Related Work：按重要度、K/V非对称、分页混合与算子协同归类，明确区别。
8. Limitations：尚未验证的硬件、格式、生产图和长上下文范围。

可以先写第1、2、4、5、7节；第3节把现有方法与拟研究改进分开；
第6节保留初步结果并列出待补实验，摘要最终数值等同配置结果完成后再定。
若 f 的消融始终不能优于简单策略，应把它作为可靠工程选择，主打系统/测量贡献；
若跨平台系统也没有强基线下的新收益，应调整为测量论文，而不是扩大创新措辞。

## 8. 本轮产出与结论

本轮没有修改模型、kernel或旧测试；只更新研究材料和论文写作入口；
重新统计已有任务 JSON，并核查源码和上述论文原文/摘要。
现在具备开写条件；尚不具备把四个笼统方向全部写成已证实原创贡献的条件。
主线应是完整项目的跨GPU/NPU分页KV设计，f、K/V处理和kernel服务于同一个可验证目标。

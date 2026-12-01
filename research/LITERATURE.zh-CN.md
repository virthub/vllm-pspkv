# 文献调研与新颖性定位（PSP-KV / 昇腾 910B3 / CP 推理）

> 调研日期：2026-11-06。调研人：lit-scout（Team Lead 的文献调研 teammate）。
> 用途：为论文/技术报告的"related work / novelty claim / reviewer 预答辩"提供可直接引用的条目。
> **本项目所有主张均引自仓库内现场报告，属未同行评议的内部证据**；与文献对比时一律标注"重叠/差异"，不做"首创"式断言。
> 如果只看一节：**§7（Novelty gap）+ §8（Reviewer attack list）**；与团队主推方案（CP 代价结构）的对接见 **§13**。

---

## 0. 核实口径（怎么读这份文档）

| 标记 | 含义 |
| --- | --- |
| ✅ 已核实 | 本次会话实际抓取到 **arXiv API 元数据（标题/摘要/作者/comment 中的 venue）**、或 ACL Anthology 正式页面、或 GitHub 官方仓库页（HTTP 200） |
| ⚠️ 页面存在但正文未取 | 抓到 HTTP 200 / 搜索摘要，但正文未取（GitHub blob 被导航栏截断、昇腾文档为 JS 渲染、`docs.vllm.ai` 与 `raw.githubusercontent.com` 本次会话 DNS 解析失败）。**不要在没有二次核实前引用其细节** |
| ❓ 未核实 | 只在检索结果里出现，本次未能 fetch；或 venue 在 arXiv 页面上没有标注（我不凭记忆补全） |

核实方法：`https://export.arxiv.org/api/query?id_list=<ids>` 批量取元数据（一次可核 3–8 篇），ACL Anthology 条目页，GitHub 仓库页。**本会话内 `docs.vllm.ai`、`raw.githubusercontent.com` 持续返回 `getaddrinfo ENOTFOUND`，因此 vLLM/TRT-LLM 官方文档只做到"URL 存在 + 搜索摘要级"核实。**

### 0.1 本项目的可对比主张清单（来自本地报告，供后文逐一对照）

| # | 本地主张 | 出处 |
| --- | --- | --- |
| P1 | 按**物理 KV 块**选择精度（BF16/FP8 E4M3/E5M2/FP4 E2M1/FP8+残差/裁剪），三种页布局 Basic/Enhanced/BTKV，接在 vLLM v1 `AttentionBackend` 上 | 任务背景；[2026-10-23-formats](ascend/results/2026-10-23-formats/REPORT.zh-CN.md) |
| P2 | 昇腾 910B3 迁移：**固定 FP8** 受限快速路径先跑通；**统一 FP4 质量不可用**，后续才得到"可用的 FP4 质量配置"，但**未获端到端加速** | [2026-10-26-precision-audit](ascend/results/2026-10-26-precision-audit/REPORT.zh-CN.md)、[2026-10-28-quality](ascend/results/2026-10-28-quality/REPORT.zh-CN.md)、[2026-10-26-nvidia-strategies](ascend/results/2026-10-26-nvidia-strategies/REPORT.zh-CN.md) |
| P3 | **变长字节 arena**（按精度占不同字节）+ **按块"完成时"精度决策**；另有**校准冻结的分配时精度 map** | [2026-10-20-audit](ascend/results/2026-10-20-audit/REPORT.zh-CN.md)（"在线变长存储、静态精度映射"） |
| P4 | Ascend C 原生 kernel：scatter 写入、UB 内**向量化 LUT 解码**、融合 tiled attention、**双 Vector-Cube 流水**、受限 decode 图 | [2026-10-24-vector-fused](ascend/results/2026-10-24-vector-fused/REPORT.zh-CN.md)、[2026-10-27-vector-cube](ascend/results/2026-10-27-vector-cube/REPORT.zh-CN.md)、[2026-10-26-pipeline](ascend/results/2026-10-26-pipeline/REPORT.zh-CN.md) |
| P5 | 关键性能事实：8192 token 单层 BF16→E4M3 向量编码 7.023 ms → 0.139 ms（≈50.6×）；但**整模型仍慢于原生 BF16** | [2026-10-27-vector-cube](ascend/results/2026-10-27-vector-cube/REPORT.zh-CN.md)、[2026-10-28-softmax](ascend/results/2026-10-28-softmax/REPORT.zh-CN.md) |
| P6 | **FP32 计算 + FP16 KV 存储**：128K 输入/8192 输出，完整请求 −5.16%、decode −9.48%，两轮生成 token 全一致 | [2026-10-31-ttft-extended](ascend/results/2026-10-31-ttft-extended/REPORT.zh-CN.md) |
| P7 | 独立 Transformers 进程内 **CP** 实验：zigzag 分片、prefill 逐层 KV ring、decode 逐层 FP32 统计量 all-gather + 原生 merge kernel、ring 与计算重叠；**CP=1 vs CP=2 受控对照**（prefill 加速 2.149×/2.411×，decode 慢 12.7%–26.3%；ring 重叠 51.87 ms→0.01 ms，TTFT −7.68%） | [2026-11-01-cp-optimized](ascend/results/2026-11-01-cp-optimized/REPORT.zh-CN.md)、[2026-11-05-cp-profile](ascend/results/2026-11-05-cp-profile/REPORT.zh-CN.md)、[2026-11-06-cp-comm](ascend/results/2026-11-06-cp-comm/REPORT.zh-CN.md) |
| P8 | 平台事实：8×910B3，容器 CANN 9.0.0 / 驱动 25.3.rc1，HCCS **实测 ≈18.5 GB/s**；跨平台数值对照 108 组合最大绝对误差 0.0009765625、51 组合逐位一致 | [2026-11-06-cp-comm](ascend/results/2026-11-06-cp-comm/REPORT.zh-CN.md)、[2026-10-23-cross-platform](ascend/results/2026-10-23-cross-platform/REPORT.zh-CN.md) |

---

## 1. 簇一：KV cache 量化与混合精度

### 1.1 灵敏度感知 / 混合精度分配（与本项目重叠**最高**的一组）

| 文献 | venue·年份（核实） | 核心主张（一句话） | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [MiKV: No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization](https://arxiv.org/abs/2402.18096) | arXiv 2024（❓venue 未在页面标注，通常记 ECCV'24，未核实） | 被淘汰的 KV 用**低精度保留**、重要 KV 用高精度，token 粒度的混合精度优于硬淘汰。 | "重要→高精度、不重要→低精度"这一整条设计哲学；混合精度 KV 的**最早代表作之一**。 | 粒度不同（token vs 物理块）；MiKV 是"淘汰+降精度"联合，我们是"不淘汰、只换精度"。**必须引用并明说粒度差异**。 |
| [KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization](https://arxiv.org/abs/2502.04420) ✅ ICML 2025 | 层粒度精度对搜索 + **离线搜索、在线直接用**；给出 K 比 V 更敏感的理论解释；Llama-3.1-8B 3.25 bit 近无损。 | 几乎逐条对上：灵敏度感知 + **离线标定冻结配置**（≈本项目"校准冻结的分配时精度 map"）+ 多目标（精度/吞吐）优化。**这是本项目最直接的"已被做过"证据。** | 粒度：KVTuner=层×{K,V} 精度**对**；本项目=页/物理块，且要求同一 pool 内**异构字节宽度**与三种页布局可被同一 kernel 访问。KVTuner 无 paged 存储/kernel 设计，也不处理变长块分配。 |
| [PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization](https://arxiv.org/abs/2610.19605) ✅ EMNLP 2026 | RoPE 通道对范数决定 key 通道对精度；**prefill 阶段一次性决定、decode 全程复用**；平均 2.26 bit 优于 2.32–2.39 bit 基线。 | "在 prefill 一次性定好、decode 不再决策" ≈ 本项目"分配时冻结 map"；且同样只做 K 侧更细的分配。 | 我们的分配轴是**序列/页维度**（token 块），PN-Mix 是**通道维度**；但审稿人很可能拿它问"你为什么需要块粒度而不是通道粒度"。需准备"块粒度可由不同来源/不同重要性证据驱动（如逐页注意力统计、逐页残差风险）"的实证。 |
| [RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory](https://arxiv.org/abs/2605.06675) ✅ arXiv 2026（预印本） | 指出**"失配失真模型"**会让分配反转、比均匀量化更差；用 per-quantizer 失真模型 + 逆向注水解闭式解；Qwen3-8B 2.5 bit 把 KIVI PPL 49.3→14.9。 | 直接打"我的分配规则有理论最优性"这一层；同时给出**混合精度可能比均匀更差**的反例——这正是我们 Ascend 上"统一 FP4 失败 / 混合精度收益不稳"的理论解释来源。 | 我们目前**没有分配最优性论证**（只有校准+冻结经验 map）。可引用 RateQuant 的"失真模型失配"来解释为何不能照搬逐层模型到逐块；若要做理论，这是最近的 baseline。 |
| [TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks](https://arxiv.org/abs/2605.17170) ✅ arXiv 2026（预印本） | 按(时间近邻/模态/语义角色)三轴给 token 打 tag、逐 tag 校准灵敏度，在固定内存预算下分配 INT2/INT4；配套 calibration/分配/内存管理与融合 Triton decode kernel；Qwen3-VL-32B 4.5× KV、+30% 吞吐。 | **"校准 + 精度分配 + 内存管理 + 融合 kernel"四件套**与我们几乎同构；且也是"按 token 属性分桶"的粗粒度分配。 | TriAxialKV 的桶是**语义标签**、且是 GPU/Triton；我们是**存储层物理块 → 变长字节 arena**，并要处理"块在分配时结束、之后不可改"的工程约束。 |
| [SemKV: Semantic Mixed-Precision KV Cache Quantization Guided by the Quality Cliff](https://arxiv.org/abs/2608.28911) ✅ arXiv 2026（预印本） | 提出"质量悬崖"：Llama-3.1-8B 在 2.322 code bits 以上统计不可区分、2.0 bit 崩；悬崖之上**各种重要性指标统计上等价**，混合精度收益退化为"网格插值"。 | 对我们最危险的一条：如果悬崖之上重要性指标不可区分，则"按块选精度"的理论收益可能只是插值；同时它提供了评估方法论（多 seed、统计显著性）。 | 我们的实验恰好显示"收益依赖负载、不单调"，与该文一致；可把 SemKV 的统计协议借来作为**质量评估规范**，并把我们的贡献定位成"在悬崖之上如何用最便宜的证据做出可部署的块级插值"。 |
| [WindowQuant: Mixed-Precision KV Cache Quantization based on Window-Level Similarity for VLMs](https://arxiv.org/abs/2605.02262) ✅ ACM TACO（comment 自述） | 以"窗口"为单位搜索最优比特配置，并**重排窗口**以避免混合精度在硬件上的低效。 | **"窗口=块粒度混合精度 + 重排以保证硬件效率"**与我们的"页布局 + 变长 arena"动机高度相通。 | 它是 VLM/相似度驱动、GPU 实现；我们面对的是"块字节数不同 → 地址计算/kernel 分派"的 NPU 侧问题，且给出三种页布局的对照。 |
| [LoopKV: Loop-Aware KV Cache Compression for Serving Looped Transformers](https://arxiv.org/abs/2611.04137) ✅ arXiv 2026（预印本） | 逐 (loop,layer) 单元离线 profile 后选 4-bit/2-bit/复用；decode 时**先读高 2 位、需要时再取低位**；一个大融合 kernel。 | **"离线 profile 冻结 + 分级读取（高位先读、低位按需）"**≈ 本项目"分配时冻结 map +（若有）残差低比特补救"的想法。 | 场景是 looped transformer；我们的"分级"发生在**页级存储与 kernel 分派**，且要支持三种布局共存。 |
| [Context-Aware Precision Scheduling for Small Language Models](https://arxiv.org/abs/2610.15640) / [The Price of Precision: A Calibrated Cost Model for Mixed-Precision LLM Serving](https://arxiv.org/abs/2610.15629) ✅ arXiv 2026（预印本，同组两篇） | 用**校准的执行代价模型**（而不是字节数）做分配；指出"比特少不等于快"，KV 读取量与权重精度在预算内互相挤占。 | 与我们"容量收益 ≠ 速度收益 ≠ 质量收益"三分离的现场结论**完全同向**；也是审稿人问"你的 map 为什么不是单纯按字节最优"时的标准答案。 | 我们提供了**昇腾实测**的绑定资源切换点（Cube 受限 / UB 拷贝受限 / HCCS 通信受限），可作为该成本模型在 NPU 上的补充证据。 |
| [BS-Spec: BFP-Based Bit-Sharing ... LUT-Driven Mixed-Precision](https://arxiv.org/abs/2610.22877) ✅ arXiv 2026（预印本） | 离线校准选 weight/KV 精度对，运行时用**精度查找表**施加配置；硬件是 BFP 变精度数据通路。 | "离线校准 + 运行时 LUT 施加精度" ≈ 我们"校准冻结 map + 向量化 LUT 解码"；LUT 这个词也会被审稿人抓。 | BS-Spec 的 LUT 是**位宽/数据通路选择表**（加速器微架构），我们的 LUT 是**FP8 解码查表**（软件编码/解码）。必须在文中明确区分，否则会被认为撞名。 |

### 1.2 均匀/半均匀低比特 KV 量化（本项目"每个格式"的直接降级基线）

| 文献 | venue·年份（核实） | 核心主张 | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) ✅ ICML 2024 | K 逐通道、V 逐 token，2-bit 近无损，2.6× 峰值内存↓。 | 我们 FP8/FP4 编码规则的"量化轴"选择（按通道/按 token）直接来自这条线。 | 我们是**逐块异构精度** + 页级存储；KIVI 是全局单精度。 |
| [KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization](https://arxiv.org/abs/2401.18079) ✅ NeurIPS 2024 | 逐通道 K、**pre-RoPE** 量化、逐层灵敏度非均匀数据类型、逐向量 dense-and-sparse。 | "逐层灵敏度加权数据类型"= 本项目"校准 map"的上游思路；pre-RoPE 量化也是我们会遇到的实现选择。 | 粒度（层/向量 vs 页）与硬件（GPU 自定义 CUDA kernel vs Ascend C）。 |
| [Atom: Low-bit Quantization for Efficient and Accurate LLM Serving](https://arxiv.org/abs/2310.19102) ✅ arXiv 2023（❓venue 未标注） | W4A4 + 细粒度分组 + 混合精度，靠低比特算子提升吞吐。 | "混合精度 + 低比特算子"路线；提示"精度策略必须与算子绑定"。 | 我们做的是 KV 侧，且 910B3 **没有可用的原生 FP8/FP4 MMA**（P5 实测口径：FP8 是向量编码 + 读端解码到 BF16），因此算子绑定方式不同。 |
| [QServe: W4A8KV4 Quantization and System Co-design](https://arxiv.org/abs/2405.04532) ✅ arXiv 2024（❓venue 未标注） | W4A8KV4 + SmoothAttention + 让 fused attention 变成 memory-bound，才能吃到 KV4 的收益。 | **"把 attention 做成 memory-bound 才能兑现 KV 低比特"**是本项目昇腾上最重要的对照结论（我们多次测到"编码快了但整模型仍慢"）。 | 我们缺"把 attention 做成 memory-bound"的完整闭环（融合消费端只做到部分：向量 online softmax、LUT Cast），这既是差距也是后续工作。 |
| [SKVQ: Sliding-window Key and Value Cache Quantization](https://arxiv.org/abs/2405.06219) ✅ arXiv 2024（❓venue 未标注） | 通道重排 + 分组裁剪动态量化；**最近窗口保留高精度**；2-bit K / 1.5-bit V。 | "**最近窗口高精度**"正是本项目"尾窗口/FP4 窗口"实验的同构做法（[2026-10-28-quality](ascend/results/2026-10-28-quality/REPORT.zh-CN.md) 提到 FP4 逐通道尺度与 BF16 尾窗口）。 | SKVQ 的"窗口"是序列位置窗口；我们的"块"是分配单元，且可与布局（Basic/Enhanced/BTKV）正交。引用它可预防"高精度保护最近 token 是你的创新吗"。 |
| [ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification](https://arxiv.org/abs/2405.14256) ✅ arXiv 2024（❓venue 未标注） | 通道可分离的逐 token 量化 + 归一化注意力分数识别显著 token。 | 显著性度量（注意力分数）可作为我们块级证据来源之一。 | 粒度与硬件不同。 |
| [GEAR: An Efficient KV Cache Compression Recipe for Near-Lossless Generative Inference](https://arxiv.org/abs/2403.05527) ✅ arXiv 2024（❓venue 未标注） | **量化 + 低秩矩阵补偿量化误差 + 稀疏矩阵修 outlier**。 | **直接命中"FP8 + 残差"**：误差补偿式表示已有成熟先例。 | 若我们的"残差"只是逐块 scale/offset 或溢出保护，**新颖性≈0**；若残差是"逐块低秩/稀疏补偿"，与 GEAR 结构相同，需要在存储布局/分配策略上找差异。**建议 Lead 先定义清楚"残差"是什么**。 |
| [QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead](https://arxiv.org/abs/2406.03482) ✅ arXiv 2024（❓venue 未标注） | JL 变换 + 符号位，**零量化常数开销**的内积无偏估计；3-bit 下 5× 内存↓。 | 我们的"零/少元数据"动机（变长 arena 的元数据成本）与 QJL 的成功逻辑一致。 | QJL 只适用于内积估计（K 侧），不适用于 V 侧重建；我们是通用格式族。 |
| [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs](https://arxiv.org/abs/2404.00456) ✅ arXiv 2024（❓venue 未标注） | 旋转消除 outlier，**含 KV cache** 的全 4-bit。 | "KV 4-bit 需要 outlier 处理"的经典方案；我们的"中心化 E4M3"修复（[2026-10-28-quality](ascend/results/2026-10-28-quality/REPORT.zh-CN.md)）与之同源。 | 我们未做旋转（NPU 上做 Hadamard 需额外 kernel）；可作为"为什么 NPU 上选中心化而非旋转"的讨论点。 |
| [STAR-KV: Low-Rank KV Cache Compression via Soft Thresholding](https://arxiv.org/abs/2606.08382) ✅ arXiv 2026（预印本） | 逐 head/block 自适应秩 + **低秩感知混合精度量化**。 | "block 级自适应 + 混合精度"的字面重叠。 | 它压缩维度（秩），我们压缩**每元素位宽**；两者可叠加而非竞争。 |
| [ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals](https://arxiv.org/abs/2610.10381) ✅ arXiv 2026（预印本） | 用最终 loop 的 KV 作参考、其余 loop 只存**低精度残差** + loop 级混合精度。 | "残差存储"再次撞车；且同为"参考 + 残差"结构。 | 场景/粒度不同，但**同一篇论文里必须出现 GEAR + ResidualQuant 的对比讨论**。 |

### 1.3 FP4 / NVFP4 / MXFP4 与格式族（本项目 FP4 E2M1 选择的上游）

| 文献 | venue·年份（核实） | 核心主张 | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) ✅ arXiv 2022（❓venue 未标注） | 定义 E4M3/E5M2 两种 FP8 编码与用途。 | 我们 FP8 两格式（E4M3/E5M2）的规范来源；报告里"变长路径长 prompt 选 E5M2"需要它做依据。 | 无（这是基础规范）。 |
| [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) ✅ arXiv 2023（❓venue 未标注） | MX 格式 = 逐块共享 scale + 窄位宽元素。 | **"逐块共享 scale"与我们"按块选精度"共享同一个"块"概念**；MXFP4 = E2M1 + E8M0 块 scale。 | 我们选的是"整块换格式"而非"块内共享 scale"，但审稿人会问为何不用 MXFP4（E8M0 块 scale）替代自研编码。**需要明确回答**。 |
| [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149) ✅ arXiv 2025（NVIDIA 技术报告） | NVFP4 = FP4 + 两级（tensor/block）scale，配合 RHT/stochastic rounding 可稳定训练 12B。 | NVFP4 是当下"FP4 KV"叙事的标准名词；我们的 E2M1 无 native FP4 MMA，所以只能做存储。 | 我们是**无 FP4 硬件支持的平台上的 FP4 存储**（读端解码），与 NVFP4 的"原生 FP4 计算"在机制上不同——这是可写的差异，但也意味着**不能引用 NVFP4 的加速结论**。 |
| [ScaleSweep: Accurate NVFP4 Post-Training Quantization of LLMs via Block Scale Initialization](https://arxiv.org/abs/2606.07618) ✅ arXiv 2026（comment: under review） | 块 scale 的候选扫描 + 理论界；**W/A/KV/query 全 NVFP4 仍保留 >93% 全精度性能**。 | 说明"NVFP4 连 KV 一起压"已可达可用质量——**直接反驳"统一 FP4 一定失败"**。 | 我们的 FP4 失败可能来自**无块 scale/无 RHT 的自研编码**，而非 FP4 本身。这是最需要自我批判的一条：报告里"统一 FP4 质量失败"必须限定为"本实现 + 本格式 + 本评测集"。 |
| [ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point QAT](https://arxiv.org/abs/2606.15682) ✅ ICML 2026 | W4A4KV4 的 FP4 失败集中在**低熵 token（数字/符号）**，用 QAT 可恢复甚至超过 BF16。 | 我们的质量退化若集中在推理/数学题，机制与此一致；可作为"为什么我们不做 QAT（成本）"的对照。 | 我们是 PTQ/无训练；必须声明"不训练"这一约束，否则会被要求对标 QAT。 |
| [UltraQuant: 4-bit KV Caching for Context-Heavy Agents](https://arxiv.org/abs/2606.20474) ✅ EMNLP 2026 Industry | 以 **vLLM FP8 KV 为部署锚点**，做 FP4 近似路径：**FP8 query × FP4 KV + UE8M0 组 scale + 原生 scaled-MFMA**；生产 trace 上 2.71×/4.38× 合格请求吞吐。 | **"FP8 Q × FP4 KV"的混合读写路径**与"KV 用低精度、计算用高精度"的思路同构；也是"以 vLLM 为集成面"的同类工作。 | UltraQuant 依赖 CDNA4 原生 scaled-MFMA；910B3 无对应单元。**这条差异必须写清楚，否则我们只是"在更差的硬件上复现了别人的设计"。** |
| [Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention](https://arxiv.org/abs/2611.01022) ✅ arXiv 2026（预印本） | NVFP4 cache + 原生 FP4 QK；**每层最多 2 个 BF16 page** + 校准的 key 中心化来兜底量化误差；128K/bs16 上 decode 1.94×。 | **"页级精度回退（少数 BF16 page）+ 其余 FP4"与我们"按块选精度"最接近的一篇**，且给的是 SOTA 系统数字。 | 它的"页级"是**极少数兜底页**，不是可配置的多档精度 map；我们有多档（BF16/FP8/FP4）+ 三布局 + 变长 arena。**这是我认为目前最好的"最近但未覆盖"的定位句。** |
| [FlagRot: Selective Rotation for Low-Bit KV Caches](https://arxiv.org/abs/2611.03992) ✅ arXiv 2026（预印本，**以 vLLM plugin 形式发布**） | 逐 32 通道决定"旋转/不旋转"，决策存进已有符号位；2.5 bit 下 KIVI KL 18.7→12.4；**明确报告也降低 4-bit INT 与 FP4 cache 的误差**。 | "per-chunk 决策 + 零额外存储开销（塞进 sign bit）"是**页级精度 map 的元数据开销问题**的直接参考实现。 | 它决策的是"变换"不是"精度"；但审稿人会用"你为什么不把精度选择也编码进现有元数据"来质疑我们的元数据开销。 |
| [Double KV Cache Optimization on Apple Silicon: Block-FP4, Radial Quantization, and Fused Metal Kernels](https://arxiv.org/abs/2610.33076) ✅ arXiv 2026（预印本） | 系统比较 block-scaled E2M1 FP4 / 径向编码 / 组合方案；结论：**FP4 + Polar 组合无叠加收益**，且 32K 以上全崩（因反复重建全 cache）。 | **"多种低比特表示组合不一定叠加收益"**与我们"多档精度收益不单调"的结论一致；"重建全 cache 导致长上下文崩溃"正是我们"读端解码到 BF16"路径的风险。 | 单机/Apple 平台；我们给出 NPU 上的对应证据。 |
| [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969) ✅ arXiv 2026（技术报告） | 生产级模型直接采用 **FP4 KV caching** + 跨层 KV 复用，把全局 KV 压到 890 B/token。 | 说明"FP4 KV"已经是**产品级工程现实**，不再是研究前沿。 | 我们无法与之比规模/效果；只能定位为"在无 FP4 计算单元的国产加速器上如何做存储级 FP4"。 |

### 1.4 工程现状（非论文，**仅 URL 存在性核实**）

| 项 | URL | 核实状态 | 用途 |
| --- | --- | --- | --- |
| vLLM 量化 KV cache 文档 | <https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/> | ⚠️ 检索到；本会话 DNS 失败，未 fetch | 证明"FP8 KV 是 vLLM 既有功能"，我们的增量只能是非均匀/块级 |
| vLLM 博客《The State of FP8 KV-Cache and Attention Quantization in vLLM》(2026-04-22) | <https://vllm-project.github.io/2026/04/22/fp8-kvcache.html> | ⚠️ 检索到；本会话 DNS 失败，未 fetch | 若属实，是"FP8 KV/attention 已工程化"的最强证据——**建议 Lead 换网络环境后务必核实** |
| TensorRT-LLM 量化文档 | <https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/quantization.md> | ⚠️ HTTP 200，GitHub 正文被截断 | 工程现状引用位 |
| vLLM 主仓库 | <https://github.com/vllm-project/vllm> | ✅ 官方仓库（PagedAttention 论文摘要给出） | 集成面 |
| KVTuner 代码/配置 | <https://github.com/cmd2001/KVTuner> | ✅ 论文摘要给出 | 复现 baseline |

---

## 2. 簇二：KV 淘汰 / 稀疏化（用于划清"精度压缩 vs token 压缩"）

| 文献 | venue·年份（核实） | 核心主张 | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [H₂O: Heavy-Hitter Oracle](https://arxiv.org/abs/2306.14048) ✅ arXiv 2023（❓venue 未标注） | 少数 heavy-hitter token 贡献大部分注意力值；动态保留 recent+H₂。 | 提供"重要性"证据来源；也是我们**不做淘汰**时必须解释的对照。 | **我们保留全部 token，只降精度**：上下文完整性不因淘汰受损（MiKV 已论证"保留低精度优于淘汰"）。 |
| [Efficient Streaming Language Models with Attention Sinks (StreamingLLM)](https://arxiv.org/abs/2309.17453) ✅ ICLR 2024 | attention sink：保留最初几个 token 即可恢复窗口注意力性能。 | 解释"为什么首块/尾窗口必须高精度"的机制来源（本项目 FP4 尾窗口实验）。 | 我们不做窗口淘汰，但 sink 位置的高精度保护可写成"块级策略的特例"。 |
| [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) ✅ arXiv 2024（❓venue 未标注） | 用 prompt 末尾 observation window 的注意力选关键 KV 位置。 | 与我们 prefill 期统计证据同源。 | 粒度/目标不同（淘汰 vs 精度）。 |
| [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2406.10774) ✅ ICML 2024 | **按页**记录 K 的 min/max，用 Q 估计页重要性，只加载 top-K 页。 | **"页"是检索单位**这一设计与我们的物理块同构，且它证明"页级元数据足够做细粒度决策"。 | Quest 是"不加载"，我们是"加载但更少字节"；两者可组合（**这可以作为未来工作的组合点**）。 |
| [RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval](https://arxiv.org/abs/2409.10516) ✅ arXiv 2024（❓venue 未标注） | 为 KV 建 ANNS 索引，query 检索 1–3% 数据即近全注意力。 | 说明"稀疏访问"路线的收益天花板。 | 与我们正交；用于 related work 划界。 |
| [Ada-KV: Optimizing KV Cache Eviction by Adaptive Budget Allocation](https://arxiv.org/abs/2407.11550) ✅ NeurIPS 2025 | 首个 head-wise **自适应预算分配**，理论误差上界 + plug-and-play。 | "自适应分配预算"与我们"自适应分配精度"是同一数学形态（预算/资源在头或块间非均匀分配）。 | 分配对象不同（token 数 vs 位宽）；但其误差上界推导可借鉴。 |
| [TokenSelect: Dynamic Token-Level KV Cache Selection](https://arxiv.org/abs/2411.02886) ✅ EMNLP 2025 | token 级选择 + 高效 paged dot-product kernel。 | "为 paged 结构写专用选择 kernel"与我们的页级 kernel 工作同构。 | 选择 vs 精度。 |
| [FiER: Fine-Grained and Efficient KV Cache Retrieval](https://arxiv.org/abs/2508.08256) ✅ EMNLP 2025 | **用 1-bit 量化 key 估重要性**，说明"低精度表示足以做决策"。 | **重要的支持性证据**："用低精度信息做块级决策是可行的"——可直接为我们的块级证据设计背书。 | 用途是检索不是存储。 |

**划界一句话（可直接进论文）**：本工作与淘汰/稀疏化路线正交——我们不丢弃任何 token，压缩发生在**每个 KV 元素的位宽**上；因此可以与 Quest/Ada-KV 等页级选择机制叠加。

---

## 3. 簇三：KV cache 系统（paged 管理、调度、传输、分层）

| 文献 | venue·年份（核实） | 核心主张 | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [Efficient Memory Management for LLM Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) ✅ SOSP 2023 | 分页式 KV 管理，近零浪费 + 块级共享。 | **本项目的宿主基础设施**；"物理块"这一概念的全部权威来源。 | 我们**改变了块的字节宽度与精度属性**——这是 PagedAttention 假设"块同构"之后的第一次（?）结构性扩展。⚠️不要写"首次"，写"对 PagedAttention 的同构块假设做扩展"。 |
| [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) ✅ arXiv 2023（❓venue 未标注） | RadixAttention：前缀树复用 KV。 | 我们若接入前缀缓存会被要求与 Radix 树共享语义兼容（变长块会让共享/复制变复杂）。 | 本项目当前**禁用变长/FP4 路径的前缀缓存**（见 [2026-10-20-audit](ascend/results/2026-10-20-audit/REPORT.zh-CN.md)），这是明确的限制项，论文里要写成 limitation。 |
| [DistServe: Disaggregating Prefill and Decoding](https://arxiv.org/abs/2401.09670) ✅ OSDI 2024 | PD 分离，分别优化 TTFT/TPOT。 | 我们是 colocated + CP，PD 分离是相邻但不同的系统假设。 | 我们的 CP 结论（收益在 prefill、代价在 decode）**恰好支持"PD 分离 + prefill 侧 CP"**的组合叙事，可作为 discussion。 |
| [Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving](https://arxiv.org/abs/2407.00079) ✅ arXiv 2024（❓venue 未标注） | 以 KVCache 为中心的分离式架构 + 调度器。 | "KV 是一等公民"的系统观。 | 工业级规模对比不可行；用于定位"我们不解决集群调度"。 |
| [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665) ✅ arXiv 2025（预印本） | 把 KV 抽出 GPU、跨引擎共享，支持 offload 与 PD 传输。 | 我们的"变长字节 arena"若要与外部 KV 存储交换，需要格式协商——LMCache 是标准对接点。 | 目前本项目"KV transfer/Virthub 未接入"（[2026-10-20-audit](ascend/results/2026-10-20-audit/REPORT.zh-CN.md)），必须写成 limitation。 |
| [CacheGen: KV Cache Compression and Streaming](https://arxiv.org/abs/2310.07240) ✅ SIGCOMM 2024 | 把 KV 编成紧凑 bitstream 传输，并**按可用带宽调整不同段的压缩级别**。 | **"不同段不同压缩级别"= 分段异构压缩**，与我们"不同块不同精度"结构同构（只是目标是传输）。 | 我们面向存储/kernel 而非网络；但审稿人可能用它质疑"分段异构压缩"的新颖性。**建议正面对比。** |
| [KVStream](https://arxiv.org/abs/2610.31827) / [Range](https://arxiv.org/abs/2610.21241) / [Tutti](https://arxiv.org/abs/2605.03375) ✅ arXiv 2026（预印本） | 分层存储的聚合带宽调度 / 让存储路径成本只随**字节或物理批次**增长 / GPU 直连 SSD。 | **Range 的"每个成本只与字节或物理批次成正比"正是我们变长字节 arena 的设计目标**（块大小不一后，地址计算与传输批次必须按字节而非对象计数）。 | 它们是 SSD 侧；我们是 NPU 显存侧 + kernel 分派。可作为"变长块存储管理的相邻工作"引用。 |

---

## 4. 簇四：长上下文并行 / CP（**本项目 CP 工作的最大威胁区**）

| 文献 | venue·年份（核实） | 核心主张 | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889) ✅ arXiv 2023（❓venue 未标注） | 块状注意力 + **KV 块通信与计算完全重叠**。 | **"ring 与计算重叠"就是 Ring Attention 的核心贡献**。我们的 51.87 ms→0.01 ms 重叠只是把该思想实现在自有 CP 上。 | 我们**不能声称重叠本身是新的**；只能声称"在 Ascend/HCCS + 自有 CP 骨架上的实现与暴露时间量化（wire/host/固定开销/到达差分解）"。 |
| [Striped Attention: Faster Ring Attention for Causal Transformers](https://arxiv.org/abs/2311.09431) ✅ arXiv 2023（预印本） | 因果注意力的三角负载不均 → token 条带化。 | **zigzag/条带化分片**是已有做法（我们 CP 用 zigzag 分片）。 | 我们的 zigzag 不是新贡献，应在文中作为"采用现有分片"引用。 |
| [DeepSpeed Ulysses](https://arxiv.org/abs/2309.14509) ✅ arXiv 2023（❓venue 未标注） | 序列维切分 + all-to-all，通信量随序列/设备同步增长而恒定。 | 与 ring 并列的两大 SP 家族；decode 统计量 all-gather 在形态上更接近 Ulysses 式 collective。 | 我们 decode 每层 all-gather 的是 **FP32 softmax 统计量（max/denominator）**，并实测"每层一次跨卡同步"是小而固定的成本（host 启动 ≈0.18 ms/层）。这类**逐层小 collective 的开销量化在文献里少见**，是可写的实测贡献。 |
| [USP: A Unified Sequence Parallelism Approach](https://arxiv.org/abs/2405.07719) ✅ arXiv 2024（❓venue 未标注） | 统一 Ulysses 与 ring，混合 4D 并行。 | 提供"选哪种 SP 取决于拓扑"的框架。 | 我们只做 CP=2 的两种模型，规模远小；用于承认局限。 |
| [LoongTrain: Head-Context Parallelism with Double-Ring-Attention](https://arxiv.org/abs/2406.18485) ✅ arXiv 2024（❓venue 未标注） | 2D 注意力（head+context）+ 双 ring。 | 与"用 head 并行降低 CP 度"的思路相关（我们的 CP 里线性层在 rank 上复制执行，正是没有 head 并行）。 | **我们的 CP 把 QKV/MLP/LM head 全部复制执行**，这就是 decode 变慢的结构原因；LoongTrain 的 head-context 2D 正是解法 → 应作为 future work 引用。 |
| [Star Attention: Efficient LLM Inference over Long Sequences](https://arxiv.org/abs/2411.17116) ✅ ICML 2025 | 两阶段：块内局部注意力并行 + 全局注意力，通信最小化。 | **面向推理的 CP 近似**，且明确以"减少通信"为目标。 | Star 是**近似**（块稀疏）；我们是**精确** CP（token 逐位一致）。这是我们少有的"可辩护的严格性"卖点。 |
| [Infinite-LLM: DistAttention and Distributed KVCache](https://arxiv.org/abs/2401.02669) ✅ arXiv 2024（❓venue 未标注） | 把 attention 层从模型推理中"拆出来"独立调度，池化 KVCache。 | "attention 与线性层解耦"正是我们 CP 的成本结构（线性层复制、attention 分片）。 | 它是集群级系统；我们是单机 2 卡受控实验，用于机制解释。 |
| **[Context Parallelism for Scalable Million-Token Inference](https://arxiv.org/abs/2411.01783) ✅ arXiv 2024（预印本，Meta）** | **推理侧 CP**：两种无损 ring 变体 **pass-KV / pass-Q**，覆盖 full prefill、persistent KV prefill、decode；128×H100 上 1M 上下文 prefill 77 s。 | **这是本项目 CP 工作最直接的"已做过"证据**：推理 CP、prefill ring、decode 场景全覆盖，且无损。 | 我们唯一还站得住的是：(a) **Ascend/HCCS 上**的实现与实测；(b) **把 KV 精度当作 CP 通信压缩手段**（prefill ring 载荷减半 → 暴露时间近似 1:1 缩短，TTFT −7.68%/−2.61%，4B/8192 −220 ms）；(c) 逐层统计量通信的**成本形态分解**。**(b) 是我认为本项目 CP 部分唯一有论文价值的点**，但需要检索确认无人做过（见 §9 空白）。 |
| vllm-ascend 上下文并行指南 | <https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md> | ⚠️ HTTP 200，正文被截断；另有 `docs.vllm.ai/projects/ascend/.../context_parallel.html`（⚠️ DNS 失败） | **CP 在昇腾 vLLM 插件里已有官方支持** → 我们的 CP 不能声称"首个昇腾 CP"。 |
| MindIE Context Parallel 文档 | <https://www.hiascend.com/document/detail/zh/mindie/22RC1/mindiellm/llmdev/mindie_llm0508.html> | ⚠️ HTTP 200（JS 渲染，正文未取） | 同上：昇腾生态已有 CP 能力。**必须在 related work 里承认，并把差异收敛到"精度×CP 的耦合"** |
| MindIE-Motor `context_parallelism.md` | <https://atomgit.com/Ascend/MindIE-Motor/blob/v3.1.0/examples/features/agentic/context_parallelism.md> | ⚠️ 检索到，未 fetch | 佐证同上 |
| DistAttention / PD 分离（见 §3 DistServe、Mooncake） | — | ✅ | PD 分离已有成熟工作；我们的 CP 结论可作为"prefill 侧 CP + PD 分离"的论据 |

**CP 部分的结论**：CP 本身（含重叠、zigzag、pass-KV）**已被充分做过**；唯一可能的新意是"**低精度 KV 作为 CP 通信压缩**"以及"**NPU/HCCS 上的成本形态分解**"。**这不足以支撑一篇系统论文，只够做一节或一篇短文。**

---

## 5. 簇五：昇腾 NPU 系统与 kernel

| 文献/资源 | venue·年份（核实） | 核心主张 | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [vllm-ascend 官方仓库](https://github.com/vllm-project/vllm-ascend)（"Community maintained hardware plugin for vLLM on Huawei Ascend"） | ✅ 官方仓库（HTTP 200，标题可见） | 昇腾上的 vLLM 官方插件。 | **本项目的宿主**：说明"把定制 backend 接进 vLLM 并跑在昇腾上"本身不是贡献。 | 我们的增量只能是"新的 KV 存储/精度能力"，且需以 plugin/后端形式给出（FlagRot 已示范 vLLM plugin 形态）。 |
| [Unleashing Low-Bit Inference on Ascend NPUs: A Comprehensive Evaluation of HiFloat Formats](https://aclanthology.org/2026.acl-industry.57/) ✅ **ACL 2026 Industry, pp. 844–864**（作者含 KVTuner 同一批人：Hui-Ling Zhen / Xing Li / Mingxuan Yuan 等，华为诺亚） | 评测 **HiF8 / HiF4**（昇腾原生格式族），覆盖 weight-activation **与 KV-cache**；结论：窄范围数据用 INT8、高方差用浮点；4-bit 下 HiF4 的层次化 scale 能避免整数格式的精度崩塌。 | **最致命的对照**：(1) 昇腾原生 4-bit 格式是 HiF4 不是 E2M1；(2) "4-bit KV 评估"已在昇腾上做过。 | 我们必须回答：**为什么用 E2M1 而不是 HiF4？** 若 910B3/CANN 9.0 上 HiF4 不可用或不支持 KV，需给出明确证据；否则这条会被直接判"格式选择缺乏论证"。**这是我认为最需要 Lead 立刻核实的一条技术事实。** |
| [Multi-Scale Dequant: Eliminating Dequantization Bottleneck ... (MSD)](https://arxiv.org/abs/2605.13915) ✅ arXiv 2026（预印本，stat.ML） | 明确指出**昇腾类解耦计算单元（Vector-Cube）上"反量化可能比 GEMM 本身还费 cycle"**，造成 **Vector-Cube 流水停顿**；用"多尺度分解"把反量化移出 GEMM 关键路径；给出 KV HBM 流量最多 2.5× 下降的模型。 | **与本项目"双 Vector-Cube 流水"和"读端解码到 BF16 再喂 Cube"的实现完全同域**，连"反量化瓶颈"的诊断都一致。 | 我们做的是**存储侧变精度 + 分派**，MSD 做的是**算子内的数值分解**。**必须引用并以"我们量化其在不同精度档下的 Vector-Cube 停顿"作为差异化**；否则"双 Vector 流水"会被认为重复。 |
| [A Case Study of Selected PTQ Baselines for Reasoning LLMs on Ascend NPU](https://arxiv.org/abs/2602.17693) ✅ arXiv 2026（预印本） | AWQ/GPTQ/SmoothQuant/FlatQuant 在昇腾上的平台敏感性；**动态量化开销目前限制端到端加速**；INT8 稳定。 | **与我们"量化新增开销吃掉收益"的结论一致**——可引用为独立佐证，提升我们负结果的可信度。 | 他们做 weight/activation，我们做 KV。 |
| [A-IO: Adaptive Inference Orchestration for Memory-Bound NPUs](https://arxiv.org/abs/2604.09752) ✅ arXiv 2026（预印本） | **明确指出 Ascend 910B 上 decode 是 memory-bound**，图编译下细粒度投机解码的 kernel 同步开销问题。 | 为"I/O 受限 → KV 字节数直接决定 decode 时间"提供昇腾侧依据（支撑我们 FP16 KV 的 −9.48%）。 | 他们做调度，我们做表示。 |
| [ILRe: Intermediate Layer Retrieval for Context Compression](https://arxiv.org/abs/2508.17892) ✅ arXiv 2025（预印本） | 在 **Ascend 910B** 上做长上下文（1M token / <30 s）的层内检索式压缩。 | 证明昇腾上的长上下文系统工作已有人做，且是 ACL/系统向可发表的题材。 | 我们用 CP + 低精度 KV，路线不同。 |
| CANN《编程模型概述》（CV 融合算子） | <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/programming_model_overview.md> | ⚠️ HTTP 200，JS 渲染正文未取（搜索摘要：把矢量与矩阵计算融合在同一算子中即 CV 融合算子） | "Vector+Cube 融合"是 CANN 的**既有推荐编程模型**，不是我们的发明。 | 我们只能主张"在 KV 解码/注意力路径上具体怎么切分与流水"，并给出停顿/利用率实测。 |
| MindIE（昇腾推理引擎）文档 | <https://www.hiascend.com/document/detail/zh/mindie/300/index/index.html> | ⚠️ 检索到，未 fetch | 昇腾既有推理栈，含 CP（见 §4）。 | 定位"我们不替代 MindIE，而是研究性后端"。 |
| AscendKernel Wiki：Cube 引擎 | <https://raw.gitcode.com/weilinquan/AscendKernelWiki/raw/master/wiki/hardware/cube-engine.md> | ⚠️ 检索到，未 fetch（gitcode raw） | 可作为 Cube 微架构细节的引用备选。 | 引用前需核实。 |
| GPU Stack《Optimizing Qwen3-8B Throughput on ASCEND 910B NPUs》 | <https://github.com/gpustack/gpustack/blob/main/docs/performance-lab/qwen3-8b/910b.md> | ⚠️ 检索到（具体 commit 链接见检索结果），未 fetch | 910B 上的工程调优经验（吞吐数字）。 | 仅作工程背景，不作为学术引用。 |

---

## 6. 簇六：低精度注意力的数值与精度分析

| 文献 | venue·年份（核实） | 核心主张 | 与本项目重叠 | 我们可主张的差异 |
| --- | --- | --- | --- | --- |
| [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) ✅ arXiv 2022 | E4M3 比 E5M2 精度高但动态范围小（E4M3 无 inf、单 NaN 模式）。 | 我们"短输入用 E4M3、长 prompt 选 E5M2"的直接依据。 | — |
| [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608) ✅ arXiv 2024（❓venue 未标注） | **块量化 + 非相干处理**使 FP8 注意力可用；FP8 FA3 数值误差比基线 FP8 attention 低 2.6×。 | "块级 scale + 非相干处理"是低精度注意力的标准配方；我们的逐块精度选择可以看作其推广。 | 我们无 FP8 MMA；只能做存储侧。 |
| [SageAttention: Accurate 8-Bit Attention](https://arxiv.org/abs/2410.02367) ✅ **ICLR 2025** | 逐块 INT8/FP8 量化 + 平滑，plug-and-play 加速。 | **"逐块量化 attention 的 Q/K/P/V"与我们按块处理 KV 同构**。 | 它们量化计算路径，我们量化存储。 |
| [SageAttention2](https://arxiv.org/abs/2411.10958) ✅ **ICML 2025** | QK 用 per-thread INT4、PV 用 FP8 + 两级累加，靠"平滑/累加"救精度。 | 说明"4-bit 的 QK 也能救"，因此我们 FP4 失败的解释必须落在**格式/scale/outlier**而非"4-bit 不可行"。 | — |
| [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762) ✅ COLM 2024 | 极少数激活值大 1e5 倍，充当隐含 bias，导致注意力集中。 | **解释为什么某些块/通道必须高精度**——这是我们"块级灵敏度差异"最硬的机制性引文。 | 我们可把块级灵敏度归因于 massive activation 所在层/位置。 |
| [QuaRot](https://arxiv.org/abs/2404.00456) ✅ arXiv 2024 | 旋转消除 outlier（含 KV）。 | 与"中心化 E4M3"同源。 | 我们未做旋转。 |
| [MSD](https://arxiv.org/abs/2605.13915) ✅ arXiv 2026 | 给出多尺度分解的**误差上界**（INT8 近 16 有效 bit，MXFP4 两级近 6.6 有效 bit）。 | 若我们做"FP8+残差"，其有效位宽分析可直接对标 MSD 的界。 | 我们是存储/格式层。 |
| [SemKV](https://arxiv.org/abs/2608.28911) ✅ arXiv 2026 | "质量悬崖"+ 统计显著性协议（n=900、三 seed）。 | **评估方法学**：我们的质量评测目前偏弱，SemKV 给了可照抄的协议。 | — |

**本项目"FP32 计算 + FP16 KV"的定位**：KV 字节减半带来带宽收益是**已知结论**（KIVI/QServe/KVQuant 均以 memory-bound 为前提）。本项目的差异化只能落在：(a) **在使用 FP32 矩阵乘（而非 BF16）的配置下**，KV 精度与计算精度**解耦**仍成立，且逐 token 一致；(b) 给出**形状边界**（64K×2 反而变慢、batch 增大不单调）。这属于"工程测量/负结果"，不是新机制。

---

## 7. Novelty gap：还能声称什么（强 / 中 / 弱）

> 判据：① 有没有直接对应文献；② 即使有相邻文献，我们的**粒度/平台/约束**是否形成可验证的不同；③ 是否已有**端到端**证据。

### 7.1 强（我认为经得起一轮审稿，但必须精确限定措辞）

**S1｜"物理 KV 页"成为精度分配单元，并保持 PagedAttention 的块管理语义。**
- 现有混合精度工作分布在：层（KVTuner）、头（RateQuant）、通道对（PN-Mix）、token（MiKV/TriAxialKV）、窗口（WindowQuant）、(loop,layer) 单元（LoopKV）、**极少兜底页**（Jet-QSparse）。
- **未找到**：以 vLLM 物理 KV 块为分配单位、且要求**同一 pool 内块字节宽度不同**、并能被同一后端 kernel 消费的工作（检索式与日期见 §9）。
- 可辩护措辞：「据我们所知，已有混合精度 KV 工作均未把**分页存储的物理块**作为精度分配与寻址单元；我们给出块级精度的存储布局（Basic/Enhanced/BTKV）与分配/寻址/解码路径。」
- **前提**：必须有同粒度的强 baseline（per-layer、per-head 的混合精度在**同一 paged 后端**上重实现），否则审稿人会说"你的对比是随便挑的弱 baseline"。

**S2｜在"低精度只作用于存储、不进入矩阵乘"的加速器路径上，把精度缩放严格限定为存储/带宽/容量问题，并给出 Vector-Cube 停顿的实测分解。**
- GPU 侧 FP4/FP8 KV 的收益来自 tensor core（Jet-QSparse/UltraQuant/SageAttention2）；
- 昇腾侧 MSD 分析了**反量化造成的 Vector-Cube 停顿**，但目标是"把反量化移出 GEMM 关键路径"，不是"块级异构精度的存储与分派"；
- 本项目实测：FP8 由向量 LUT 编码（8192 token 7.023→0.139 ms）、读端解码到 BF16 再进 Cube（P5），且**本实现未使用硬件原生 FP8 cast 指令**（[2026-10-20-audit](ascend/results/2026-10-20-audit/REPORT.zh-CN.md) 原文："没有把不支持的硬件 FP8 cast 当作已实现功能"）。⚠️ 硬件层面是否支持，本会话**未核实**（见 §9-4）：论文只能写"本实现未使用"，不能写"硬件不支持"。
- 可辩护措辞：「在缺乏原生低比特 MMA 的 NPU 上，KV 精度缩放只能兑现为容量与带宽收益；我们量化了该兑现链条上的每一段开销（编码、元数据、解码、Cube 消费），并给出收益为负的边界。」
- 这条最适合 **ASPLOS/ICS/ICPP/SC 类平台论文**的"负结果 + 机制解释"叙事。

**S3｜精度决策的"时点"约束：分配时冻结 vs 完成时决策，及其对不可变性/KV 共享的影响。**
- KVTuner 是**层粒度离线搜索**；PN-Mix 是 **prefill 一次性决定、decode 复用**；RateQuant 是离线拟合失真模型。
- 我们的"**边写边决策（按块完成时）**"与"**分配时冻结 map**"是两种不同的**时点**，且与 paged KV 的共享/前缀缓存语义冲突（当前变长/FP4 路径禁用前缀缓存）。
- 可辩护措辞：「我们指出 paged KV 上精度决策时点的可部署性约束——一旦块被共享或被前缀缓存引用，块精度必须不可变；据此给出按分配时冻结的 map，并量化其相对逐块自适应决策的损失。」
- 强度：中偏强，但如果只写成"我们冻了 map"就退化为 KVTuner 的工程复现。

### 7.2 中（有价值，但需要补实验或收敛叙述）

**M1｜"低精度 KV 作为 CP 通信压缩手段"。** prefill ring 载荷减半 → 暴露时间近似 1:1 缩短（TTFT −7.68%、4B/8192 −220 ms）；文献中 CP 加速主要靠算法（pass-K/V）与重叠，**未找到把 KV 精度当通信压缩旋钮**的工作。**需要一次确认性检索（§9-3）**后才能写。
**M2｜"逐层小 collective 的成本形态分解"。** 每层 wire 仅 4–8 µs，但 host 启动 ≈0.18 ms、设备固定开销 26–82 µs、两侧到达差最高 0.6–1.1 ms → 收益天花板由**同步次数**决定而非字节。这是对"减小载荷"直觉的反例，有独立价值（并可解释为何"统计量 FP16 压缩"实测反而慢 14.4%）。
**M3｜"统一 FP4 在我们平台/实现下不可用"的负结果 + 后续达标条件。** 但必须限定（见 §1.3 ScaleSweep/UltraQuant 的反证），否则是"我们实现不好"的自证。
**M4｜三布局（Basic/Enhanced/BTKV）在同一后端的数值/性能对照 + 跨平台 108 组合数值对照。** 这是**工程可复现性**贡献，适配 industry track/中文核心期刊；不适合当顶会主贡献。
**M5｜"FP32 计算 + FP16 KV"解耦在昇腾上的可行性证明。** 数值上成立（逐 token 一致）、性能上有形状边界（−5.16%/−9.48%，也出现 +2.06%）。可作为"低精度 KV 不等于低精度计算"的清晰论据，但机制不新。

### 7.3 弱（不要写进 claim，最多写进 limitation / discussion）

| # | 弱主张 | 为什么弱 |
| --- | --- | --- |
| W1 | 灵敏度感知的混合精度 KV 分配 | MiKV(2024)、KVTuner(ICML'25)、PN-Mix(EMNLP'26)、RateQuant、TriAxialKV、SemKV、WindowQuant、LoopKV 已成体系 |
| W2 | FP4/NVFP4 KV cache | Jet-QSparse、UltraQuant、DeepSeek-V4.1-Flash、ScaleSweep、ReQAT、Double-KV |
| W3 | FP8 + 残差 | GEAR（量化+低秩+稀疏补偿）、QJL、LoopKV（高位/低位分级）、ResidualQuant、MSD（多尺度分解） |
| W4 | 昇腾上的低比特/反量化瓶颈 | MSD（明确 Vector-Cube 停顿）、HiFloat（ACL'26，含 KV）、Ascend PTQ 案例研究 |
| W5 | CP / ring / 重叠 / zigzag | Ring Attention、Striped、2411.01783（推理 CP：pass-KV/pass-Q）、vllm-ascend CP、MindIE CP |
| W6 | 低精度 KV 提升长上下文 decode | KIVI/QServe/KVQuant/UltraQuant；且本项目在 910B3 上**目前仍慢于原生 BF16** |
| W7 | "首个 vLLM 自定义 KV 后端" | FlagRot（vLLM plugin）、UltraQuant（以 vLLM 为锚点）等已示范 |

---

## 8. Reviewer attack list（每条主张可能被哪篇打掉，以及补救）

| # | 我们的主张 | 攻击文献（可点） | 审稿话术（预期原话） | 补救（必须做的事） |
| --- | --- | --- | --- | --- |
| A1 | "按块选精度是新的分配粒度" | [PN-Mix](https://arxiv.org/abs/2610.19605)、[Jet-QSparse](https://arxiv.org/abs/2611.01022)、[KVTuner](https://arxiv.org/abs/2502.04420)、[LoopKV](https://arxiv.org/abs/2611.04137) | "PN-Mix 已用通道对、Jet-QSparse 已用 page 级回退、LoopKV 已按 (loop,layer) 冻结离线计划——块粒度只是又一个粒度。" | ①同粒度强 baseline（层/头混合精度在同一 paged 后端上实现）；②证明块粒度**不可被更粗粒度等价替代**（例如同层内不同页的最优精度分布方差显著）；③把"分配时冻结 + 变长字节"作为不可替代的工程约束说明。 |
| A2 | "灵敏度感知分配有效" | [KVTuner](https://arxiv.org/abs/2502.04420)、[MiKV](https://arxiv.org/abs/2402.18096)、[RateQuant](https://arxiv.org/abs/2605.06675)、[SemKV](https://arxiv.org/abs/2608.28911)、[Ada-KV](https://arxiv.org/abs/2407.11550) | "这是 2024 年以来的标准套路；且 RateQuant 指出失配的失真模型会让混合精度比均匀更差，SemKV 指出悬崖之上重要性指标不可区分——你们的收益可能只是插值噪声。" | ①用 SemKV 的多 seed + 统计显著性协议；②给出块级灵敏度证据（如逐页 attention 质量分布 / 逐页重建误差），而不是复用逐层指标；③报告"均匀 FP8 vs 块级混合"在同一字节预算下的对照。 |
| A3 | "FP4 KV 我们做了" | [Jet-QSparse](https://arxiv.org/abs/2611.01022)、[UltraQuant](https://arxiv.org/abs/2606.20474)、[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969)、[ScaleSweep](https://arxiv.org/abs/2606.07618)、[ReQAT](https://arxiv.org/abs/2606.15682) | "FP4 KV 已产品化；你们的'统一 FP4 失败'只说明你们的编码/scale 方案不成熟。" | ①把结论改成"在无 FP4 MMA、无块 scale/RHT 的既定实现下不可用"，并给出**消融**（加块 scale / 加中心化 / 加尾窗口后分别恢复到什么程度）；②与 ScaleSweep 的块 scale 初始化对照。 |
| A4 | "FP8 + 残差是新表示" | [GEAR](https://arxiv.org/abs/2403.05527)、[QJL](https://arxiv.org/abs/2406.03482)、[LoopKV](https://arxiv.org/abs/2611.04137)、[ResidualQuant](https://arxiv.org/abs/2610.10381)、[MSD](https://arxiv.org/abs/2605.13915) | "量化 + 误差补偿/分级读取已被反复提出。" | 先**定义残差**：若只是逐块 scale/offset → 撤掉该主张；若是低秩/稀疏补偿 → 与 GEAR 同构，改说"在块级变长 arena 中如何存储/寻址残差"；若是"高位先读、低位按需" → 与 LoopKV 同构，改说调度策略。 |
| A5 | "双 Vector-Cube 流水 / 原生 kernel 优化" | [MSD](https://arxiv.org/abs/2605.13915)、[HiFloat ACL'26](https://aclanthology.org/2026.acl-industry.57/)、[Ascend PTQ 案例](https://arxiv.org/abs/2602.17693)、CANN CV 融合编程模型 | "反量化导致的 Vector-Cube 停顿已被系统分析，CV 融合是 CANN 推荐模型；你们只是照做。" | ①引用 MSD 并给出可比数字（我们的 Vector/Cube 利用率、停顿占比、双缓冲收益）；②把 kernel 贡献降级为"实现"，主贡献放在存储布局与分派；③给出与 MSD 的**不同目标**的明确说明。 |
| A6 | "低比特 KV 可加速长上下文" | [QServe](https://arxiv.org/abs/2405.04532)、[KIVI](https://arxiv.org/abs/2402.02750)、[KVQuant](https://arxiv.org/abs/2401.18079)、[UltraQuant](https://arxiv.org/abs/2606.20474) | "这是教科书结论；且你们的整模型数据仍慢于原生 BF16。" | 不再声称"加速"，改称"容量/带宽收益的边界与代价结构"；把"仍慢于 BF16"作为显式负结果并解释（元数据、解码、Cube 消费三段开销）。 |
| A7 | "CP 的 prefill 加速与 ring 重叠" | [CP for Million-Token Inference](https://arxiv.org/abs/2411.01783)、[Ring Attention](https://arxiv.org/abs/2310.01889)、[Striped](https://arxiv.org/abs/2311.09431)、vllm-ascend CP、MindIE CP | "推理 CP、pass-KV、ring-计算重叠都已发表，昇腾生态也已支持 CP。" | 收敛到 M1/M2：①**精度×CP 耦合**（KV 精度→ring 字节→TTFT）；②**逐层同步成本形态**（同步次数主导）；③明确写"CP 主体沿用已有方法（引用）"。 |
| A8 | "FP32 计算 + FP16 KV 有收益" | [KIVI](https://arxiv.org/abs/2402.02750)、[QServe](https://arxiv.org/abs/2405.04532)、[A-IO](https://arxiv.org/abs/2604.09752)（NPU memory-bound） | "memory-bound decode 下 KV 字节减半必然有收益，这是显然的。" | 不当作独立贡献；作为 S2 的一个观测点，并强调**反例**（64K×2 变慢、batch 增大不单调）。 |
| A9 | 方法论 | —（这是审稿人必然问的） | "单模型、无标准 benchmark、TP=1、eager、无前缀缓存、KV transfer 未接、'token 一致'不等于质量无损、只有 NLL/少量样本。" | **最低限度补齐**：RULER + LongBench(v1/v2) + GSM8K/数学推理各一组，多 seed、报置信区间；给出与 FP16/BF16 KV 的**同框架**对照；把"token 逐位一致"仅作为数值等价证据，不替代质量评测。 |
| A10 | 端到端 | 本项目自己的报告 | "通篇没有一处比原生 BF16 更快，凭什么发表？" | **这是最致命的一条。** 论文必须要么(a)找到一个端到端正收益场景（高并发 + 长上下文 + 容量受限，[2026-10-28-load](ascend/results/2026-10-28-load/REPORT.zh-CN.md) 已指向"容量收益"而非速度收益），要么(b)明确把论文定位成**机制/负结果研究**（如"为什么 NPU 上的 KV 精度缩放还没有兑现"），投稿到接受该体裁的 venue（MLSys/ICS/ACL-Industry/中文核心）。 |

---

## 9. 检索空白清单（明确"未找到/未核实"，不要用常识补全）

| # | 想找的东西 | 结论 | 检索记录（可复现） |
| --- | --- | --- | --- |
| 1 | 以 **vLLM 物理 KV 块 / 页**为单位的**混合精度**分配 + 变长字节块存储 | **未找到**直接对应工作（检索到的最接近是 Jet-QSparse 的"每层最多 2 个 BF16 页"与 WindowQuant 的窗口级混合精度） | arXiv API `abs:"KV cache" AND (abs:"per-page" OR abs:"page-level" OR abs:"block-level") AND abs:precision`（2026-11-06，7 条，无对应）；`abs:"KV cache" AND (abs:"variable-size" OR abs:"heterogeneous block" OR abs:"variable-length block")`（5 条，无对应） |
| 2 | 昇腾 910B 上 **KV 混合精度/FP4 KV** 的公开论文 | **未找到**专门工作；最接近为 ACL 2026 Industry 的 HiFloat 评估（含 KV 任务）与 MSD（反量化/Vector-Cube） | arXiv API `abs:Ascend AND abs:NPU AND (abs:"long-context" OR abs:"context parallel")`（2 条）；`abs:"KV cache" AND abs:FP4`（10 条，无昇腾） |
| 3 | **把 KV 精度当作 CP 通信压缩手段**（低精度 KV → ring 字节减半 → TTFT 下降） | **未找到**直接对应工作；也未找到"CP 通信量 vs KV 精度"的受控研究 | 检索 `"context parallel" ring attention quantized KV communication`、`context parallel KV precision`；arXiv API 相关查询未见。**建议 Lead 再做一次确认性检索（含 S2 全文检索）后，才把 M1 写成 claim** |
| 4 | 910B3 是否具备**原生 FP8 MMA / 原生 FP8 cast 指令** | **未核实**。本会话未找到权威来源；项目报告明确"未依赖较新架构的原生 FP8 转换指令""没有把不支持的硬件 FP8 cast 当作已实现功能" | 检索 `Ascend 910B FP8 support native FP8 matmul Cube`，结果多为第三方仓库/文档索引，无权威规格页。**论文中请表述为"本实现未使用硬件 FP8 转换指令"，不要断言硬件不支持。** |
| 5 | 昇腾原生 **HiF8/HiF4** 与 E4M3/E2M1 的可用性差异（910B3 + CANN 9.0.0） | **未核实**。ACL'26 HiFloat 论文证明 HiFloat 生态存在且做过 KV 评测，但**未核实** 910B3/CANN 9.0.0 上 HiF4 对 KV 的可用性 | 需查 CANN 版本说明/算子支持列表（本次会话 `hiascend.com` 为 JS 渲染，未取到正文） |
| 6 | "PSP-KV"/"Virthub" 的公开文献 | **未找到**任何公开论文/仓库（检索 `PSP-KV precision scalable paged KV cache Virthub` 无对应结果）。**因此不能把 PSP-KV 当作"已被引用的系统"来叙述；它只能作为内部项目名/待发表系统出现。** | 2026-11-06 检索 |
| 7 | vLLM / TensorRT-LLM 官方文档正文 | ⚠️ **未能核实**（`docs.vllm.ai`、`raw.githubusercontent.com` 本会话 DNS 失败；GitHub blob 只剩导航栏） | 见 §1.4 |
| 8 | MindIE / CANN 文档正文 | ⚠️ 仅 HTTP 200 + 搜索摘要，正文未取 | 见 §5 |

---

## 10. Venue shortlist（按适配度；CCF 等级请按**最新版**目录核对）

> 前提判断：本项目**目前没有端到端正向加速、没有标准 benchmark 质量评测**。因此“顶会主轨”路线需要补实验；“负结果/机制/工程”体裁是更现实的路径。

### 10.1 国际

| 优先级 | Venue | CCF（供参考） | 适配理由 | 需要补什么 |
| --- | --- | --- | --- | --- |
| ★★★★★ | **MLSys** | 未收录于 CCF 目录（但为系统+ML 一线会议） | 最接受"新硬件/新后端 + 负结果 + 边界分析"；对"没有端到端 win"相对宽容，看重**可复现的机制结论** | 一套标准 benchmark 质量表 + 至少一个端到端正收益场景（容量受限/高并发） |
| ★★★★☆ | **ASPLOS** | CCF-A | 体系结构+系统，NPU 上的存储布局/精度分层/kernel 映射正是其题材；对本项目"三布局 + 变长 arena + Vector-Cube"最友好 | 必须给出相对强 baseline 的端到端收益或明确的架构级新意（如"块异构精度的寻址/分派机制"） |
| ★★★★☆ | **SC / ICS(CCF-B) / ICPP(CCF-B) / IPDPS(CCF-B)** | SC=A，其余 B | HPC/平台化，国产加速器适配论文接受度高；现场实测 + 可复现性叙事匹配 | 跨平台数值对照（已有 108 组合）+ 通信分解（已有）；补一个标准 benchmark |
| ★★★☆☆ | **EuroSys / OSDI / SOSP** | CCF-A | 需要 serving 级收益与调度/存储系统新意；本项目目前不够 | 需要"变长块 KV 存储引擎"独立成篇并给出吞吐/容量收益 |
| ★★★☆☆ | **VLDB / SIGMOD** | CCF-A | 可走"paged KV 的变长布局 + 存储管理"数据管理角度 | 需要系统化的空间/碎片/共享分析（前缀缓存、块共享） |
| ★★★☆☆ | **HPCA / ISCA / MICRO** | CCF-A | 需要硬件级贡献；本项目的 LUT 编码/双 Vector 流水是软件层，**不够** | 需要架构提案（如块精度元数据的片上缓存/寻址单元） |
| ★★★☆☆ | **EMNLP / ACL Industry Track** | EMNLP=B，ACL=A | HiFloat（ACL'26 Industry）已证明"昇腾低比特格式评估"在该 track 可发；本项目可写"格式族 + KV 精度的实测评估与负结果" | 需把叙述从"我们做了系统"改为"我们给出评估方法与结论" |
| ★★☆☆☆ | **NeurIPS / ICML / ICLR** | CCF-A | 需要算法/理论新意；当前分配策略无理论贡献 | 需引入 RateDistortion/误差上界（对标 RateQuant）并做新算法 |
| ★★☆☆☆ | **NSDI** | CCF-A | 分布式/通信；CP 部分太单薄 | 需多机 CP + 网络层贡献 |
| ★★☆☆☆ | **DAC / ICCAD** | CCF-A | 加速器设计；需硬件 RTL/仿真 | — |

### 10.2 国内（CCF 推荐，等级按最新《CCF 计算与信息科学中文科技期刊目录》核对）

| 优先级 | Venue | 建议等级（待核对） | 适配理由 |
| --- | --- | --- | --- |
| ★★★★★ | **《软件学报》** | 中文 A 类（待核对） | 系统实现 + 工程完整度 + 可复现实验最匹配；本项目报告齐全（raw JSON/日志/复现命令），易过"可复现性"要求 |
| ★★★★★ | **《计算机研究与发展》** | 中文 A 类（待核对） | 体系结构与高性能计算方向，国产加速器适配/优化的常见发表地 |
| ★★★★☆ | **《计算机学报》** | 中文 A 类（待核对） | 偏体系结构与系统；需要更强的"方法性"表述 |
| ★★★★☆ | **CCF HPC China / 全国高性能计算学术年会**（会议） | 非期刊 | 适合先发阶段性结果（昇腾实测 + 负结果），再扩期刊 |
| ★★★☆☆ | **《电子学报》/《中国科学：信息科学》** | 中文 A 类（待核对） | 若把"低精度 KV 的数值分析与格式选择"作为主线，可投 |
| ★★★☆☆ | **《计算机工程与科学》/《计算机科学与探索》** | 中文 B/C（待核对） | 快速发表的备选；适合工程向长文 |

**一句话建议**：若目标是"能中且体面"，最现实是 **MLSys 或 SC/ICS（英文）+ 软件学报/计算机研究与发展（中文，工程长文）** 并行；把 ASPLOS 作为补足端到端收益后的升级目标。CP 部分单独成文的价值不足，建议并入"NPU 上的长上下文系统"一节。

---

## 11. 给 Lead 的引用与写作建议（可操作）

1. **related work 必须正面出现的 6 篇**（否则必被拒）：KVTuner（层粒度混合精度=最近邻居）、MiKV（混合精度 KV 起点）、Jet-QSparse（页级回退=最接近的页粒度）、PN-Mix（prefill 冻结决策）、GEAR（残差补偿）、2411.01783（推理 CP）。
2. **必须显式回答的 3 个问题**：①为什么是块而不是层/头/通道？②为什么是 E4M3/E2M1 而不是 HiF8/HiF4/MXFP4？③在"仍慢于 BF16"的前提下，这篇论文的贡献是什么？
3. **不要写**："首个"、"首次将低精度 KV 引入昇腾"、"首个 NPU 上的 CP"、"我们证明了 FP4 不可行"。可写："据我们所知，尚无工作把分页 KV 的**物理块**作为精度分配与寻址单元"（并附检索口径）。
4. **质量评测最低要求**：RULER（≥4 个长度点）+ LongBench v2 + GSM8K；多 seed；报均值±置信区间；与 BF16 KV、FP8 KV、per-layer 混合精度三档对照。
5. **凡引用工程文档（vLLM/TRT-LLM/MindIE/CANN）之前**，请在能联网的环境重抓一次正文（本会话 DNS 受限），并替换本文件 §1.4/§5 中的 ⚠️ 条目。

---

## 12. 参考文献总表（按核实状态分组）

### 12.1 ✅ 已核实（本次会话抓取到元数据/官方页面）

1. KIVI — arXiv 2402.02750（ICML 2024，comment 标注）<https://arxiv.org/abs/2402.02750>
2. KVQuant — arXiv 2401.18079（NeurIPS 2024，comment 标注）<https://arxiv.org/abs/2401.18079>
3. KVTuner — arXiv 2502.04420（ICML 2025，comment 标注）<https://arxiv.org/abs/2502.04420>
4. Atom — arXiv 2310.19102（venue 未标注）<https://arxiv.org/abs/2310.19102>
5. QServe — arXiv 2405.04532（venue 未标注）<https://arxiv.org/abs/2405.04532>
6. ZipCache — arXiv 2405.14256（venue 未标注）<https://arxiv.org/abs/2405.14256>
7. SKVQ — arXiv 2405.06219（venue 未标注）<https://arxiv.org/abs/2405.06219>
8. MiKV — arXiv 2402.18096（venue 未标注）<https://arxiv.org/abs/2402.18096>
9. GEAR — arXiv 2403.05527（venue 未标注）<https://arxiv.org/abs/2403.05527>
10. QJL — arXiv 2406.03482（venue 未标注）<https://arxiv.org/abs/2406.03482>
11. QuaRot — arXiv 2404.00456（venue 未标注）<https://arxiv.org/abs/2404.00456>
12. PN-Mix — arXiv 2610.19605（EMNLP 2026，comment 标注）<https://arxiv.org/abs/2610.19605>
13. RateQuant — arXiv 2605.06675（预印本）<https://arxiv.org/abs/2605.06675>
14. TriAxialKV — arXiv 2605.17170（预印本）<https://arxiv.org/abs/2605.17170>
15. SemKV — arXiv 2608.28911（预印本）<https://arxiv.org/abs/2608.28911>
16. WindowQuant — arXiv 2605.02262（ACM TACO，comment 标注）<https://arxiv.org/abs/2605.02262>
17. LoopKV — arXiv 2611.04137（预印本）<https://arxiv.org/abs/2611.04137>
18. Context-Aware Precision Scheduling — arXiv 2610.15640（预印本）<https://arxiv.org/abs/2610.15640>
19. The Price of Precision — arXiv 2610.15629（预印本）<https://arxiv.org/abs/2610.15629>
20. BS-Spec — arXiv 2610.22877（预印本）<https://arxiv.org/abs/2610.22877>
21. STAR-KV — arXiv 2606.08382（预印本）<https://arxiv.org/abs/2606.08382>
22. ResidualQuant — arXiv 2610.10381（预印本）<https://arxiv.org/abs/2610.10381>
23. LoReS — arXiv 2611.01864（预印本）<https://arxiv.org/abs/2611.01864>
24. FP8 Formats for Deep Learning — arXiv 2209.05433 <https://arxiv.org/abs/2209.05433>
25. Microscaling (MX) Data Formats — arXiv 2310.10537 <https://arxiv.org/abs/2310.10537>
26. NVFP4 pretraining — arXiv 2509.25149（NVIDIA）<https://arxiv.org/abs/2509.25149>
27. ScaleSweep — arXiv 2606.07618（under review，comment 标注）<https://arxiv.org/abs/2606.07618>
28. ReQAT — arXiv 2606.15682（ICML 2026，comment 标注）<https://arxiv.org/abs/2606.15682>
29. UltraQuant — arXiv 2606.20474（EMNLP 2026 Industry，comment 标注）<https://arxiv.org/abs/2606.20474>
30. Jet-QSparse — arXiv 2611.01022（预印本）<https://arxiv.org/abs/2611.01022>
31. FlagRot — arXiv 2611.03992（预印本，vLLM plugin）<https://arxiv.org/abs/2611.03992>
32. Double KV Cache Optimization on Apple Silicon — arXiv 2610.33076（预印本）<https://arxiv.org/abs/2610.33076>
33. TRACE — arXiv 2610.07767（预印本）<https://arxiv.org/abs/2610.07767>
34. DeepSeek-V4.1-Flash — arXiv 2609.19969（技术报告）<https://arxiv.org/abs/2609.19969>
35. H₂O — arXiv 2306.14048 <https://arxiv.org/abs/2306.14048>
36. StreamingLLM — arXiv 2309.17453（ICLR 2024，comment 标注）<https://arxiv.org/abs/2309.17453>
37. SnapKV — arXiv 2404.14469（venue 未标注）<https://arxiv.org/abs/2404.14469>
38. Quest — arXiv 2406.10774（ICML 2024，comment 标注）<https://arxiv.org/abs/2406.10774>
39. RetrievalAttention — arXiv 2409.10516（venue 未标注）<https://arxiv.org/abs/2409.10516>
40. Ada-KV — arXiv 2407.11550（NeurIPS 2025，comment 标注）<https://arxiv.org/abs/2407.11550>
41. TokenSelect — arXiv 2411.02886（EMNLP 2025，comment 标注）<https://arxiv.org/abs/2411.02886>
42. FiER — arXiv 2508.08256（EMNLP 2025，comment 标注）<https://arxiv.org/abs/2508.08256>
43. PagedAttention / vLLM — arXiv 2309.06180（SOSP 2023，comment 标注）<https://arxiv.org/abs/2309.06180>
44. SGLang — arXiv 2312.07104（venue 未标注）<https://arxiv.org/abs/2312.07104>
45. DistServe — arXiv 2401.09670（OSDI 2024，comment 标注）<https://arxiv.org/abs/2401.09670>
46. Mooncake — arXiv 2407.00079（venue 未标注）<https://arxiv.org/abs/2407.00079>
47. LMCache — arXiv 2510.09665（预印本）<https://arxiv.org/abs/2510.09665>
48. CacheGen — arXiv 2310.07240（SIGCOMM'24，comment 标注）<https://arxiv.org/abs/2310.07240>
49. KVStream — arXiv 2610.31827（预印本）<https://arxiv.org/abs/2610.31827>
50. Range — arXiv 2610.21241（预印本）<https://arxiv.org/abs/2610.21241>
51. Tutti — arXiv 2605.03375（预印本）<https://arxiv.org/abs/2605.03375>
52. Ring Attention — arXiv 2310.01889（venue 未标注）<https://arxiv.org/abs/2310.01889>
53. Striped Attention — arXiv 2311.09431（预印本）<https://arxiv.org/abs/2311.09431>
54. DeepSpeed Ulysses — arXiv 2309.14509（venue 未标注）<https://arxiv.org/abs/2309.14509>
55. USP — arXiv 2405.07719（venue 未标注）<https://arxiv.org/abs/2405.07719>
56. LoongTrain — arXiv 2406.18485（venue 未标注）<https://arxiv.org/abs/2406.18485>
57. Star Attention — arXiv 2411.17116（ICML 2025，comment 标注）<https://arxiv.org/abs/2411.17116>
58. Infinite-LLM / DistAttention — arXiv 2401.02669（venue 未标注）<https://arxiv.org/abs/2401.02669>
59. Context Parallelism for Scalable Million-Token Inference — arXiv 2411.01783（预印本，Meta）<https://arxiv.org/abs/2411.01783>
60. FlashAttention-3 — arXiv 2407.08608（venue 未标注）<https://arxiv.org/abs/2407.08608>
61. SageAttention — arXiv 2410.02367（ICLR 2025，journal_ref 标注）<https://arxiv.org/abs/2410.02367>
62. SageAttention2 — arXiv 2411.10958（ICML 2025，journal_ref 标注）<https://arxiv.org/abs/2411.10958>
63. Massive Activations — arXiv 2402.17762（COLM 2024，comment 标注）<https://arxiv.org/abs/2402.17762>
64. HiFloat on Ascend NPUs — ACL 2026 Industry, pp. 844–864 <https://aclanthology.org/2026.acl-industry.57/>
65. Multi-Scale Dequant (MSD) — arXiv 2605.13915（预印本）<https://arxiv.org/abs/2605.13915>
66. PTQ Baselines on Ascend NPU — arXiv 2602.17693（预印本）<https://arxiv.org/abs/2602.17693>
67. A-IO — arXiv 2604.09752（预印本）<https://arxiv.org/abs/2604.09752>
68. ILRe — arXiv 2508.17892（预印本）<https://arxiv.org/abs/2508.17892>
69. vllm-ascend 官方仓库 <https://github.com/vllm-project/vllm-ascend>

### 12.2 ⚠️ 页面存在但正文未核实

70. vLLM 量化 KV cache 文档 <https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/>
71. vLLM 博客 FP8 KV-Cache 现状（2026-04-22）<https://vllm-project.github.io/2026/04/22/fp8-kvcache.html>
72. TensorRT-LLM 量化文档 <https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/quantization.md>
73. vllm-ascend 上下文并行指南 <https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md>
74. MindIE Context Parallel 文档 <https://www.hiascend.com/document/detail/zh/mindie/22RC1/mindiellm/llmdev/mindie_llm0508.html>
75. MindIE-Motor context_parallelism.md <https://atomgit.com/Ascend/MindIE-Motor/blob/v3.1.0/examples/features/agentic/context_parallelism.md>
76. MindIE 3.0.0 使用导读 <https://www.hiascend.com/document/detail/zh/mindie/300/index/index.html>
77. CANN 编程模型概述（CV 融合算子）<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/programug/Ascendcopdevg/docs/zh/guide/programming_guide/programming_model/programming_model_overview.md>
78. AscendKernel Wiki: Cube 引擎 <https://raw.gitcode.com/weilinquan/AscendKernelWiki/raw/master/wiki/hardware/cube-engine.md>
79. GPU Stack: ASCEND 910B 上 Qwen3-8B 吞吐优化 <https://github.com/gpustack/gpustack/blob/main/docs/performance-lab/qwen3-8b/910b.md>

> 说明：§12.2 中 70–79 的标题/内容来自检索摘要或页面标题，**未逐字核对正文**；用于论文正式引用前必须重抓。

---

## 13. 追加：与 `PAPER_PLAN.zh-CN.md`（P1 = CP 代价结构）的对接

> 本节在读到团队的 [PAPER_PLAN](PAPER_PLAN.zh-CN.md)（主推 P1：NPU 上 CP 推理的代价结构与优化）之后补写，用于把文献结论直接映射到 P1 的四条贡献。

| P1 贡献 | 文献上是否站得住 | 必须引用的对标文献 | 建议的措辞边界 |
| --- | --- | --- | --- |
| ① NPU 上 CP 的系统性代价分解（线速字节 / HCCL 固定开销 / 到达差 / host 提交） | **站得住（中偏强）**：未找到"推理 CP 的四类成本分解 + CP=1 受控对照"的直接对应工作 | [2411.01783](https://arxiv.org/abs/2411.01783)（推理 CP，pass-KV/pass-Q）、[Ring Attention](https://arxiv.org/abs/2310.01889)（重叠）、[Infinite-LLM/DistAttention](https://arxiv.org/abs/2401.02669)（attention 解耦） | 写"measurement-driven characterization"，**不要写"首个 CP 系统"**；"prefill 带宽型 / decode 同步型"是本文可辩护的新颖点 |
| ② ring/计算重叠 + **KV 精度作为通信旋钮** | 重叠：**不新**（Ring Attention）；精度旋钮：**未找到直接先例**（§9-3） | Ring Attention、[Striped](https://arxiv.org/abs/2311.09431)、[vllm-ascend CP 指南](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/context_parallel.md)、[MindIE CP 文档](https://www.hiascend.com/document/detail/zh/mindie/22RC1/mindiellm/llmdev/mindie_llm0508.html) | 重叠必须写成"15 行实现 + 暴露时间量化"的**工程实证**，不主张算法首创；"精度作为旋钮"写成 claim 前请做一次 S2/ACL 全文确认（我本次只做到 arXiv 检索） |
| ③ decode 全量 KV 复制（复用 ring 载荷、零新增通信） | **站得住（强）**：这是把 CP 内部的 ring 载荷"留下来"当副本，与外部 KV 缓存传输（LMCache/Mooncake/PD 分离）机制不同 | [LMCache](https://arxiv.org/abs/2510.09665)、[Mooncake](https://arxiv.org/abs/2407.00079)、[DistServe](https://arxiv.org/abs/2401.09670) | 必须一句划线："我们复用的是 CP 通信中已经传输过的字节，不引入新的 KV 传输/存储层" |
| ④ 决策规则与三条否定结论 | **站得住**，但体裁是 measurement/negative-results | [CP for Million-Token Inference](https://arxiv.org/abs/2411.01783)、[Star Attention](https://arxiv.org/abs/2411.17116)（近似 CP，对比我们精确） | 明确写"我们的 CP 是精确的（逐 token 一致），Star Attention 是近似的"——这是 P1 少有的严格性卖点 |

**如果还要发第二篇（NPU 平台/系统线）**：用本文 §7.1 的 S1+S2（页级异构精度 + 变长字节 arena + Vector-Cube 停顿分解），必须先引用并对标 [MSD](https://arxiv.org/abs/2605.13915) 与 [HiFloat ACL'26](https://aclanthology.org/2026.acl-industry.57/)；否则这两条会被判"已被分析过"。

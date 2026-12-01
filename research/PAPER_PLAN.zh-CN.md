# P1 论文写作骨架：NPU 上的上下文并行推理（代价结构、优化与决策）

> 主推方案。配套：[研究点总览](README.zh-CN.md)、[证据审计](EVIDENCE.zh-CN.md)、[实现审计](IMPLEMENTATION.zh-CN.md)、[文献定位](LITERATURE.zh-CN.md)。
> 本文档只使用**受控实测**数字；"预估/上界/推算"逐处标注。所有数字的口径与出处见 [EVIDENCE](EVIDENCE.zh-CN.md)。

---

## 1. 题目 / 摘要 / 贡献

### 1.1 题目候选

1. **When Does Context Parallelism Pay Off? Cost Structure and Precision-Aware Optimizations on Ascend NPUs**（**现在就能用**的 measurement 版标题）
2. **Prefill with Context Parallelism, Decode with Replicated KV: Making Long-Context Inference Pay Off on NPUs**（**仅当 E1 实测完成、E2 通过后**才用）
3. Prefill, Not Decode: Rethinking Context Parallelism for Long-Context LLM Inference on NPUs
4. 中文：《上下文并行只适合 Prefill：昇腾 NPU 上长上下文推理的代价结构、精度耦合与复制式 Decode》

### 1.2 摘要草稿（英文，约 210 词）

> Context parallelism (CP) is the standard way to scale long-context inference beyond one device, but its end-to-end value on production accelerators is poorly understood and existing work already covers the core CP algorithms (ring/pass-KV variants, zigzag sharding, communication-compute overlap). We present a measurement-driven study of CP inference on Ascend 910B3 NPUs interconnected with HCCS, using a ZigZag context split, a per-layer KV ring, and a per-layer FP32 softmax-statistics all-gather that keeps the attention math exact. With a same-code CP=1 control, CP=2 reduces prefill latency by 2.05–2.41× across two models and two KV precisions, yet slows decode by 12.7–26.3%, so CP only pays off for prefill-dominated requests (estimated crossover at 50–109 output tokens). A cost decomposition explains why: the prefill ring is bandwidth-bound (97–99% of its exposed time matches 18.5 GB/s wire time), whereas the decode all-gather is latency-bound (identical 0.156 ms per call for 73 KB and 147 KB payloads; only 27–37% of the exposed cost is HCCL). Exploiting the first fact, we treat **KV precision as a communication knob in an FP32-precision serving setting**: FP16 KV halves ring bytes and time, cutting TTFT by 10.8%/4.7% and composing with a submit-before-compute ring overlap (−7.7%) to −17.7% TTFT. Exploiting the second, we propose and bound a **replicated-KV decode** that retains the ring payload and removes decode collectives without extra communication (upper bound: decode −11.3%/−18.9%), at the cost of doubling per-device KV memory; an implementation and its concurrency semantics are future work in this version. Negative results (statistics compression +14.4%, async submission, collective offload) delimit what cannot work.

### 1.3 贡献（投稿版，4 条）

1. **NPU 上 CP 推理的代价形态分解**：把 CP 的成本拆成线速字节、HCCL 固定开销、跨 rank 到达差、host 提交四类，并用 CP=1/CP=2 受控对照 + 纯 HCCL 微基准 + 组件 profile 三方互证"prefill 带宽型、decode 同步型"。（**不主张 CP 算法首创**——Ring/Striped/Ulysses、Meta 2411.01783、Star Attention 已覆盖；本文只主张这一层的实测分解。）
2. **精度作为 CP 通信旋钮（核心新意）**：KV 精度 → ring 字节 → ring 时间 → TTFT 的线性关系（FP32→FP16：ring 2.04×/1.99×（纯通信微基准 1.96×）、TTFT −10.8%/−4.7%），并给出与 ring 重叠的 2×2 矩阵（−11.0% −13.2% → 合计 −17.7%）；同时给出"decode 完全不受益"的边界（统计量 all-gather 与 KV 精度无关）。
3. **两个优化（★实测）+ 一个结构方案（◐设计+上界）**：ring/计算重叠（暴露范围 51.87→0.01 ms，TTFT −7.68%/−2.61%/−1.48%，可恢复部分 ≈2/3，零数值影响）；decode 全量 KV 复制（零新增通信、收益上界 −11.3%/−18.9%、内存公式与 ≤32K 的容量边界（单请求口径，未计权重复制与其他开销）；若把复制副本压到 FP8 则覆盖 128K）。**E1 完成前，标题与贡献主句不出现 Replicated KV。**
4. **决策规则与否定结论**：CP 适用边界（估算临界输出 50–109 token）、以及"不要压缩延迟受限载荷/不要只改 async/不要指望 collective offload"三条实测否定结论。

### 1.4 与已有工作的关系（详见 [LITERATURE](LITERATURE.zh-CN.md)；这 6 篇必须正面出现）

| 工作 | 关系 | 我们的差异 |
| --- | --- | --- |
| Ring Attention (2310.01889) | 训练侧 CP，KV 块通信与计算重叠 | 重叠思想沿用；本文做推理 + NPU 实测分解，不主张重叠首创 |
| Striped Attention (2311.09431) | zigzag/条带化负载均衡 | 直接采用，不算贡献 |
| Meta *CP for Million-Token Inference* (2411.01783) | **最直接前作**：推理 CP、pass-KV/pass-Q、prefill/decode 全覆盖、无损；pass-Q 是"沿环传 query/状态"的 decode 机制 | 本文不重复其算法；差异在 NPU/HCCS 成本形态、**精度×CP 耦合**、复制式 decode 的零通信论证；并把三种 decode 机制（stats all-gather / pass-Q / 复制 KV）放在一起实测（E15） |
| Star Attention (ICML'25) | 推理 CP 近似（块稀疏）+ 单机生成 | 本文是精确 CP（token 逐位一致）+ 精度旋钮 + 复制式 decode |
| Infinite-LLM / DistAttention (2401.02669) | attention 与线性层解耦、集群级 | 本文单机 2 卡受控实验，用于机制解释；复制式 decode 与其"集中式生成"需划清 |
| vllm-ascend / MindIE CP 文档 | 昇腾生态已有 CP | 不能声称"首个昇腾 CP"；差异同上 |

---

## 2. 逐节写作内容（每节写什么 / 用哪些数据 / 不能写什么）

### §1 Introduction（1.5 页）
- 场景：长上下文推理（RAG/文档问答/批处理摘要）是 prefill 主导；单卡 TTFT 随上下文线性-二次增长。
- 两条并行路线：TP（切权重，所有层受益但通信重、KV 仍全量）vs CP（切上下文，只加速注意力、需要 KV 交换）。本文问：**CP 在真实加速器上到底赚在哪、亏在哪、什么时候用？**
- 三个发现（用一句话+数字）：prefill 2.05–2.41×；decode +12.7–26.3%；ring 带宽型 vs decode 同步型。
- 贡献列表。
- **不能写**："CP 加速长上下文推理 2×"；"通信是主要瓶颈"（要限定 prefill/decode）。

### §2 Background（1 页）
- PagedAttention/vLLM v1、GQA、分块 prefill；Ring/ZigZag CP 与因果负载均衡；online softmax 与统计量合并 `(max, denom, unnormalized out)`；昇腾 910B3（AIC/AIV 分离、UB 192 KiB、HCCS 18.5 GB/s 实测、CANN 9.0）。图 2 在此。

### §3 Measurement methodology（1 页，本文的"可信度"卖点）
- 同一份代码的 CP=1 对照（`world==1` 早退，无 ring/无 all-gather，`kv_sent_bytes=0`）。
- 两轮正式测量、第二轮反转精度顺序；每轮取**最慢 rank**；请求时间不含加载/初始化/warmup；profiler 与 control 分开核账（全量 hooks 会拉长 decode 49–82%，只用于占比不用于性能）。
- 纯 HCCL 微基准独立校准（200 预热 + 500 次 Event 对；868 连续；bit-exact 校验）。
- 逐 token 一致性与 logits 误差作为"纯调度/纯精度"的判别器。
- **不能写**：把 Event 范围当可加时间；用 profiler 数字当性能。

### §4 代价分解（核心，3 页）
**4.1 端到端事实**（表 2）：CP=1 vs CP=2 的四个指标（ttft/prefill/decode/total）× 2 模型 × 2 精度。
- 0.6B/2K/b8/32out：prefill 2.149×（FP32）/2.411×（FP16）；decode +17.15%/+12.74%；total −13.77%/−18.02%。
- 4B/1K/b8/16out：prefill 2.055×/2.158×；decode +26.29%/+23.30%；total −22.35%/−25.27%。
- **禁止**对 2.41× 做理论归因（超线性原因未隔离，见 [EVIDENCE](EVIDENCE.zh-CN.md) X12）；只写"端到端事实"。

**4.2 四类成本**（图 3/表 3；**四类不可相加**，口径逐项写清）：
| 成本 | 量级（实测） | 影响面 / 分母 |
| --- | --- | --- |
| 线速字节 | prefill ring = bytes/18.48–18.60 GB/s，误差 <3% | prefill 暴露的 97–99% |
| HCCL 固定开销 | 单次 all-gather 纯 HCCL 0.156 ms（73 KB 与 147 KB **相同** → 延迟受限）；868 连续口径 dev/call ≈0.11 ms | 占 in-situ 暴露的 27%（0.6B，分母 0.577 ms/层）/37%（4B，分母 0.419 ms/层） |
| host 提交 | 0.17–0.19 ms/call（两 rank 一致） | 与设备执行部分重叠；是 host 饥饿风险，不是可加时间 |
| 等待/到达差 | 等待侧单次 0.6–1.1 ms，与另一侧 26–82 µs 成对出现（不可重复计入） | in-situ 暴露中其余 63–73% 是等待 + host 间隙（两者未完全分离） |

> 代价的正确口径：decode 的**净墙钟代价**由 CP=1↔CP=2 差值给出（0.211 ms/层 @0.6B、0.380 ms/层 @4B），而不是把上表四项相加；上表用于解释"钱花在哪类"，不用于加总。

**4.3 prefill 为何是带宽型**：FP32→FP16 载荷精确减半（1,879,048,192→939,524,096 B/rank/请求），ring Event 104.1→51.0 ms（0.6B）、67.3→33.8 ms（4B），且 `bytes/18.5GB/s` 与实测差 <3%；TTFT 差 55.9/34.8 ms 与 ring 差 50.8/32.7 ms 同量级。
**4.4 decode 为何是同步型**：73,728 B 与 147,456 B 的单次 all-gather 耗时几乎相同（0.1557 vs 0.1563 ms）；载荷翻倍不变 → 延迟受限；固定开销 ≈0.11 ms/call；每层依赖链 `attention_local→stats→all-gather→merge→o_proj` 无法跨层合并（第 L+1 层统计量在 L 层 merge 前不存在）。
**4.5 组件归属**（表 4，FP16 KV，来自 11-05 profile）：0.6B prefill attention 48.6%、ring 11.3%、MLP 15.3%；0.6B decode stats all-gather 32.1%、Cast+Cube attention 23.2%、norm 21.4%；4B prefill MLP 46.7%、attention 21.3%；4B decode all-gather 28.9%、attention 22.1%。
- **注意**：组件占比来自带 hooks 的采样，仅用于归因，不能与 4.1 的墙钟数字混用。

### §5 两个优化（2.5 页）
**5.1 ring 重叠**（算法 1 + 图 4）
- 机制：把每 hop 的 `isend/irecv` 从"算完提交并 `wait()`"改为"计算前提交、计算后只等残余"；torch_npu 的 HCCL P2P 在独立 HCCL stream，提交即返回；无需自建 comm stream。
- 结果：0.6B 暴露 51.87 ms→0.01 ms，TTFT 454.8→419.9 ms（−7.68%）；4B 700.3→682.1 ms（−2.61%）；4B/8K 14887.8→14667.3 ms（−220.5 ms，−1.48%）；token 与 logits 与对照完全一致（−0.0091433525…）。
- **口径解释（必须写进论文，否则数字不闭合）**：Event 范围减少 51.86 ms，但 TTFT 只降 34.9 ms（≈67%）。差额是 Event 范围里本来就不在关键路径的部分——host enqueue 间隙与两 rank 到达差；重叠只是把这些等待挪出主 stream 依赖，不是把它们消失。因此论文写"暴露范围 51.87→0.01 ms，TTFT 降 34.9 ms（可恢复部分 ≈2/3）"，**不写"通信完全被隐藏"**。
- 边界：2K 能消掉约 60–68%（与上一条一致）、8K 约 85–90%；收益随上下文绝对值增长、相对收益随 prefill 计算占比下降。

**5.2 KV 精度作为通信旋钮**（表 5 + 图 5）
- 公式：`ring bytes = 2 × layers × B × kv_heads × local_tokens（128 对齐） × head_dim × bytes`；精度换 bytes 线性换时间。
- **必须区分两种语义**（审稿人会追问）：(a) **transport-only**：本地按原精度存储，发送前 cast 到低精度、接收后 cast 回 FP32 再计算（精度只影响通信）；(b) **transport+storage**：存储与传输同一低精度（当前实现即 (b)，decode 读的就是低精度副本）。两种语义下 ring 字节相同，但 TTFT、PPL、自由生成重复率要分开报；E2 必须分别给数。
- FP32→FP16：ring 2.04×/1.99×（纯通信微基准 1.96×）；TTFT −10.8%/−4.7%；完整请求收益随输出长度衰减（0.6B 输出 2/8/32：+9.97%/+8.47%/+2.03%）。
- decode 完全不受益（`collective_tensor_bytes` 相同），因此"精度只治 prefill"。
- 实际下限：再往下 FP8→1/4 字节需要补实验（见 §7 E2）；且 FP8/FP4 有质量代价（引 [P2](README.zh-CN.md) 与 EVIDENCE）。

**5.3 叠加**（图 6）：2×2 矩阵 TTFT 509.8→419.7 ms（−17.7%）；FP16 单独 −11.0%、重叠单独 −13.2%（部分叠加）。
- **不能写**："两者完全独立/可加"——实测部分叠加。

### §6 结构方案：decode 全量 KV 复制（1.5 页，若未实现则写"设计+上界"）
- 观察：prefill ring 已把每个 rank 的 KV 发给所有对端；收下不放即可让每卡在 prefill 后拥有全量上下文。
- 机制：ring 接收按全局位置直接落位（zigzag 每 rank 两段，可 2 个 P2P 代替打包拷贝）；decode 走 `world==1` 分支，无 all-gather/merge。
- 代价：每卡 KV 内存翻倍；`M = B × (L+outputs) × layers × 2 × kv_heads × head_dim × bytes`；4B/B8/1K≈1.13 GiB、32K≈36 GiB，**这是单请求 KV，未计每卡权重复制/paged 开销/prefix cache**；64 GiB 卡上 32K 需实测，128K 必须压缩副本。
- 收益上界（由 CP=1 对照换算）：decode −11.3%/−18.9%、整请求 −8.8%/−11.5%；独立口径（消等待）−22.3%/−14.4%，**不可相加**。
- 与 Star Attention/DistAttention 类工作的区别：强调"零新增通信"与"prefill-CP + decode-单卡/复制"的部署含义。
- **若时间允许做 R3+**：复制 KV 用 FP8（centered E4M3）存，解决 128K 的内存问题——这是本文最完整的系统故事（见 §8 扩展）。

### §7 Evaluation（3 页）
- 设置：910B3 ×2（HCCS），0.6B/4B（如有 7B 更好），2K/8K/32K/128K，**主表输出 2/8/32**，batch 1/8，2 轮反转；**512/8192 输出只放 limitation/补充实验**——按临界点 50–109，这些形状 CP=2 总时间会更差，不能进主表。主表另加 **95% CI（E9）**。
- 对照：CP=1、CP=2、CP=2+overlap、CP=2+FP16、CP=2+overlap+FP16、TP=2（补）、CP=4（补）。
- 指标：TTFT、prefill、TPOT/decode、total、goodput（多请求时）、每卡 KV 内存、ring/decode 通信字节、token 一致率/logits 误差、质量（E6 协议：RULER/LongBench v2/GSM8K，多 seed）。
- 消融：ring 重叠单独、精度单独、2×2；统计量压缩（负）；async/AIV（负）；CP=4 扩展性；临界输出长度实测扫描（替代推算）。
- 失败与离群：单列一小节（deploy 噪声、离群 +78% 的 run、卡组交换），这是本文可信度的一部分。

### §8 Discussion / Limitations（0.8 页）
- 未接入 continuous batching / 每卡复制权重 / 2 卡 / 小模型 / FP32 计算基线 / 无跨硬件性能数据 / 无硬件计数器。
- 适用性：prefill 主导场景；长输出用 CP=1 或 PD 分离。
- 未来：精度感知的 CP（rank-aware precision allocation）、CP 与 TP 组合、图执行回收 host 开销（每步 9–10%）、原生融合 prefill。

### §9 Related work（1 页）— 等 [LITERATURE](LITERATURE.zh-CN.md) 定稿后填，至少覆盖：
训练侧 CP、推理侧分布式长上下文、KV 压缩/混合精度、KV 系统与 PD 分离、NPU 系统与 kernel、通信重叠。

### §10 Conclusion（0.3 页）

---

## 3. 图表规划（★=现有数据可直接画，☆=需补）

| 编号 | 内容 | 数据来源 | 状态 |
| --- | --- | --- | --- |
| Fig.1 | 动机：CP 的 prefill 收益与 decode 代价随输出长度交叉（示意+实测点） | control/RESULTS | ★（临界点标注为 estimate） |
| Fig.2 | 系统图：zigzag 分片、per-layer KV ring、decode stats all-gather + merge、原生 kernel | `ascend/context_parallel_profile/experiment.py` | ★（需重画） |
| Fig.3 | 成本分解堆叠图（prefill / decode × 四类成本） | 11-05 profile + micro | ★ |
| Fig.4 | ring 重叠时序图（旧 vs 新）+ 暴露时间柱状 | overlap/REPORT | ★ |
| Fig.5 | ring 字节 vs ring 时间 vs TTFT（FP32/FP16 两点 + FP8 预估值虚线） | REPORT-CP-fp32-vs-fp16 + 微基准 | ★（FP8 为☆） |
| Fig.6 | 2×2 矩阵（精度 × 重叠）TTFT 柱状 | 同上 §0 | ★ |
| Fig.7 | decode KV 复制的内存/收益 trade-off 曲线 | solutions + CP=1 对照 | ☆（实现后） |
| Fig.8 | CP=2/CP=1 total 随输出长度曲线 + 临界点 | control | ★（实测扫描为☆） |
| Table.1 | 实验配置与口径 | 各报告 | ★ |
| Table.2 | 主结果（4 指标 × 2 模型 × 2 精度 × CP=1/2） | control/RESULTS | ★ |
| Table.3 | 四类成本量化 | profile + micro | ★ |
| Table.4 | 组件占比 | 11-05 profile | ★ |
| Table.5 | 消融（overlap/精度/2×2/负结果） | overlap + fp32-vs-fp16 | ★ |
| Table.6 | 与相关工作对比 | LITERATURE | ☆ |

---

## 4. 评审预案（Reviewer Q&A，按被打概率排序）

**Q1：prefill 2.41× 超过理想 2×，是不是 CP=1 基线不公平？**
A：CP=1 是同一份代码（`world==1` 分支跳过 ring/all-gather），差异就是部署选项本身；两轮、8 个 run×mode、prefill 两轮极差 <0.1%。超线性部分我们**不做理论归因**，只报告端到端事实；补 E7（per-component 归因）说明是 attention 路径效率还是 host/调度差异。

**Q2：为什么不使用 TP？**
A：必须补 E3。现有论证：TP 切权重、需要每层 all-reduce，且 KV 仍需全量驻留；CP 切上下文、直接降低 KV 内存与注意力计算，二者正交。在 prefill 主导场景，CP 的收益（2.05–2.41×）来自注意力；TP=2 对 dense 层也有约 2× 但每层 all-reduce 可能吃掉（尤其小模型）。**没有实测前不要在论文里断言 CP 优于 TP**。

**Q3：CP=2 decode 更慢，所以 CP 没用？**
A：这正是本文的结论之一：CP 是 prefill 加速器。给出临界输出长度（estimate，补实测扫描 E5 后升级），并给出结构方案（decode KV 复制 / prefill-CP+decode-单卡）把 decode 代价归零到"内存翻倍"。

**Q4：只有 2 卡、只有 8K，怎么证明可扩展？**
A：补 E4（CP=4）与 E5（32K/128K 端到端）。在此之前，论文明确写"2 卡结论"，并把 8K 以上的 ring 隐藏率（85–90%）作为外推依据，标注为待验证。

**Q5：没有接入 vLLM serving，生产相关性？**
A：两条路：① 冲刺档补 E8（continuous batching / chunked prefill 最小集成）；② 稳妥档把论文定位为 measurement + prototype optimization，并说明"固定 batch 是控制变量、不是部署形态"，同时给出到 serving 的迁移成本分析。审稿人接受第二种的前提是测量足够扎实、结论足够可操作。

**Q6：FP16 KV 相对 FP32 减半，但生产是 BF16 基线，收益岂不是不存在？**
A：**这是本文最需要正面处理的弱点**。三个应对：① 明确论文的"精度敏感推理"设定（严格 FP32 计算是很多科学/医疗/金融负载的要求，也是隔离"存储精度 vs 计算精度"的实验手段）；② 补 E2：BF16 计算 + FP8 KV（centered E4M3）的 ring 时间/TTFT/质量，把"精度旋钮"推广到现实基线；③ 在 related work 里把本文与"BF16→FP8/FP4 KV 压缩"工作对齐。

**Q7：质量怎么保证？token 一致不算。**
A：CP 路径的数学是精确的（online softmax 合并 + FP32 计算），唯一误差源是 KV 精度（FP16 时 logits 误差 5.9e-3，两轮 token 一致）；补 E6（PPL/KL/LongBench 子集）后，把"质量"作为独立指标报告，不用 token 一致替代。

**Q8：统计量压缩为什么被判死？**
A：实测 +14.4%（每层多 2 个 Cast kernel）；且 wire 收益上限 ≤0.12%。正确的否定结论是"不要压缩延迟受限的载荷/不要在 Python 层加 Cast"，而不是"低精度通信永远无效"——原生 kernel 直出 FP16 未测，留作 future work。

**Q9：与 Star Attention/DistAttention 有什么区别？**
A：见 §1.4 与 LITERATURE；核心区别：本文不是提出新的分片/合并算法，而是给出 NPU 上的成本分解、可测优化与部署决策；若把 R3+（压缩复制 KV）做出来，再强调"零新增通信 + 压缩副本"的组合差异。

**Q10：数据统计力够吗？两轮、共享集群。**
A：每轮取最慢 rank、反转顺序、卡组交换；关键结论方向在最保守配对下仍成立（decode 1.087–1.193×）；补 E9（4–6 轮）加强。把"轮间波动 17.4%、出现过 +78% 离群"写进论文，而不是隐藏。

**Q11：为什么不用 NCCL/NVLink 的已有结论外推？**
A：硬件不同（HCCS 18.5 GB/s 实测、HCCL 固定开销 0.11 ms、host 提交 0.18 ms 都远高于 NVLink 系统），必须实测。这一点本身就是"跨硬件做 CP 需要重新测量"的论据。

**Q12：novelty 到底在哪？（审稿人可能直接引 2411.01783 / Star Attention）**
A：不主张 CP 算法或重叠首创。可辩护的三点：① **精度×CP 耦合**——把 KV 精度当作 prefill ring 的通信压缩手段，并给出 ring 字节→时间→TTFT 的线性实测（[LITERATURE](LITERATURE.zh-CN.md) §9-3 检索未见直接对应，发表前补 E13 确认）；② **四类成本的形态分解**（尤其"decode 的载荷翻倍而单次耗时不变"这一延迟受限证据）；③ **复制式 decode**：复用 ring 已传载荷、零新增通信，并把"内存翻倍 vs 每层同步"的 trade-off 量化成内存公式与上界。若审稿人仍认为偏 measurement，用 R3+（压缩复制 KV 的完整实现与实测）补强。

**Q13：CP 已经有 Meta 2411.01783 / Star Attention，为什么还值得发？**
A：它们证明"CP 推理可行"（Meta 的 pass-Q 也覆盖 decode），但没有回答"在 NPU/HCCS 上代价形态如何、KV 精度能否直接换通信时间、decode 的每层同步值多少钱"。本文是**跨硬件必须重新测**的论据（HCCS 18.5 GB/s、HCCL 固定 0.11 ms/call、host 0.18 ms/call、到达差 0.6–1.1 ms），并补 E15 把三种 decode 机制（stats all-gather / pass-Q / 复制 KV）放在同一平台上实测；同时明确写"CP 主体沿用已有方法（引用）"。

**Q14：为什么 KV 用 FP16/FP8 而不是 BF16/更激进格式？**
A：本文的精度实验是"存储/传输精度"的受控变量，FP32→FP16 提供 2 字节的干净对照（且 1143 位置 top-1 一致）；E2 会把基线换成 BF16 + FP8（centered E4M3），并**分开报 transport-only 与 transport+storage 两种语义**、预注册质量阈值（PPL ≤ +1% 等）；E2 不过，则删掉"精度旋钮"这条核心新意。4-bit 在本文不作为可用配置（P2 有专门讨论；FP4 E2M1 在 Qwen 上质量失败）。

**Q15：复制式 decode 在并发请求/多 batch 下是什么？**
A：当前只有单请求原型设计。E1 必须回答：每请求 KV 内存与可服务并发数、复制副本能否驱逐/复用、与 prefix cache 的交互（复制副本的"全局位置"语义要求请求生命周期内不可变；共享前缀需引用计数或禁止共享）。E1 至少覆盖 B=1/8 与"两请求共享前缀"；否则论文只能写"单请求原型"并写进 limitation。

**Q16：给定质量 SLO，你怎么选精度？**
A：见 README R5 与 §5.2：目标函数带质量约束（PPL 相对 BF16 ≤ +1%、自由生成重复率不高于 BF16 + 阈值），输出 (precision, ring bytes, TTFT, quality) 的 Pareto 表与回退链（E4M3 → E5M2 → BF16/FP16 → 放弃 CP）；E2 前预注册阈值，避免事后编约束。

---

## 5. P1 专属实验清单（与 README 的 E1–E15 对应）

| 编号 | 实验 | 对应章节 | 优先级 | 依赖 |
| --- | --- | --- | --- | --- |
| E13 | M1 确认性文献检索（不是实验） | §1.4、Q12 | P0（gate） | 无 |
| E2 | **BF16/FP8 KV ring（P1 核心新意的 gate）**：transport-only 与 transport+storage 两语义；预注册质量阈值 | §5.2、Q6 | P0（gate） | 无 |
| E7 | prefill 超线性归因（per-component，CP=1/2） | §4、Q1 | P0 | 无 |
| E9 | 多轮/卡组交换统计（4–6 轮，报 95% CI） | §3、Q10 | P0 | 无 |
| E1 | decode 全量 KV 复制实现 + 实测（B=1/8、峰值内存、共享前缀语义） | §6、Q3/Q15 | P0（system gate） | 无 |
| E3 | TP=2 基线 | §7、Q2 | P1 | 无 |
| E6 | 任务级质量（RULER ≥4 长度 + LongBench v2 + GSM8K，多 seed） | §7、Q7 | P1（system 版 gate） | 无 |
| E4 | CP=4 扩展性 | §7、Q4 | P1 | 需要 4 卡 |
| E5 | 临界输出长度实测扫描 + 32K/128K 端到端 | §7、Q3/Q4 | P1 | 机时 |
| E15 | decode 机制对比：stats all-gather vs pass-Q vs 复制 KV | §6、Q13 | P1 | 需要先实现 pass-Q/复制 |
| E8 | vLLM serving 集成（continuous batching / chunked prefill） | §8、Q5 | P2（冲刺档） | 工程 |
| E10 | （可选）NVIDIA/其他 NPU 对照 | §8 | P2 | 机时 |

**最小可投**
- measurement 版：E13 + E7 + E9 + **E2（gate）**。E2 不过 → 删掉"精度旋钮"这条核心新意，论文收缩为"CP 成本形态 + 复制式 decode 上界"的测量论文；也不投 MLSys/ASPLOS/SC。
- system 版：measurement 版 + **E1（复制 KV 实测）+ E3（TP）+ E6（质量，协议见 LITERATURE §11.4）**；此时标题才可用 "Decode with Replicated KV"。
- E15 是回应 2411.01783 的关键补强。

---

## 6. 时间表（稳妥路线，10 周）

| 周 | 工作 | 产出 |
| --- | --- | --- |
| 1 | E13（M1 检索确认，gate）+ E7 + E9；冻结所有历史数字口径 | 图 3/表 3 定稿；数字体检；novelty 措辞定稿 |
| 2 | **E2（BF16/FP8 ring，gate）+ E3（TP 基线）**；写 §1–§3 | E2 通过/不通过决策；Intro/Background/Methodology 初稿 |
| 3–4 | E1（KV 复制）；写 §4–§6 | 代价分解 + 优化章节 + Fig.4–6；E1 结果决定标题版本 |
| 5 | E4/E5（CP=4、长上下文、临界点扫描） | §6 + Fig.7/8 |
| 6 | E6（质量，RULER/LongBench v2/GSM8K 多 seed）；§7 表格 | evaluation 初稿 |
| 7–8 | §7–§10 + related work（LITERATURE §11 的 6 篇必引） | 全文初稿 |
| 9 | 内审（对抗性 reviewer）、图表美化、artifact 整理 | 投稿包 |
| 10 | 缓冲（补实验/改投） | 提交 |

冲刺档（16–18 周）在此基础上插入 E8（4–6 周）并把 128K/CP=4 做实。

---

## 7. 写作红线（与本项目口径强相关，逐条执行）

1. 每个数字第一次出现时带**形状+精度+卡数+轮数**；否则删掉。
2. 区分"请求时间"与"Event 范围/组件占比"；后者不进主表。
3. 任何"×"倍速必须说明**相对谁**（CP=1 / 参考实现 / BF16）。
4. 2.41×、7.19×、13.3×、50%、2.0× 这五类数字按 [EVIDENCE](EVIDENCE.zh-CN.md) X1/X12/X14/X15 改写口径。
5. 未实现的东西只写"design + upper bound"，并显式标注 estimate。
6. Limitations 不藏：2 卡、未接 serving、FP32 基线、无 NVIDIA 实测、质量评估规模。
7. 负结果单列小节，不塞进 appendix——它们是本文可信度的一部分。
8. **不写"首个"**：不说"首个 NPU CP"（vllm-ascend/MindIE 已有）、不说"首个混合精度 KV"（KVTuner/MiKV/PN-Mix 等）；改为"据我们所知，尚无工作把分页 KV 的物理块作为精度分配/寻址单元"这类带检索口径的措辞。
9. **related work 至少正面出现这 6 篇**：Ring Attention (2310.01889)、Striped (2311.09431)、Meta CP for Million-Token Inference (2411.01783)、Star Attention (ICML'25, 2411.17116)、Infinite-LLM/DistAttention (2401.02669)、KVTuner (2502.04420)（P2 另加 MiKV/PN-Mix/Jet-QSparse/HiFloat/MSD）。
10. 每个"新意"必须配一个"对照组"：精度旋钮配 BF16/FP8 基线（E2），复制式 decode 配 CP=1 对照，成本分解配纯 HCCL 微基准。没有对照的机制不写成 claim。
11. **标题/贡献主句不承诺未实现系统**：E1 前不写 "Decode with Replicated KV"（只写 design + upper bound）；E2 前不写"精度旋钮是核心新意"（只写 FP32→FP16 观测）。
12. **质量 claim 必须有 E6**：没有 RULER/LongBench v2/GSM8K 的多 seed 数据，摘要里不出现 "quality-preserving/无损"字样；token 一致只作数值等价证据。
13. **P2 不把三个互斥配置拼成"容量–质量–延迟三角"**：必须给 config×容量×质量×延迟矩阵，主结论写"当前无质量可用的容量增益"。

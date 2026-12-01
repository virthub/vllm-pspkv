# PSP-KV 当前项目：文献复核与论文贡献建议

调研日期：2026-11-06。依据：当前工作区（含尚未提交的 Ascend 改动）、关键实现、原始实验报告，以及本轮在线打开的论文原文/摘要和官方文档。本轮没有重跑 NPU 实验；下述本项目数字均为仓库记录，而非独立复现。本文是对已有研究材料的补充复核，不覆盖或修改其历史内容。

## 1. 结论

项目有论文素材，但目前最扎实的是**系统测量与实现经验**，尚不足以宣称提出了新的混合精度量化算法或新的上下文并行算法。

比较合适的近期主题是：**昇腾 NPU 上压缩 KV 的收益边界：存储、反量化和跨卡同步的联合测量**。如果要写系统设计论文，需要进一步实现并验证一种优于已有方案的策略，而不只是把现有优化组合起来。

已有 `research/README.zh-CN.md`、`LITERATURE.zh-CN.md` 的判断需要补充：

- “分页物理块上的混合精度尚未见直接对应工作”不能继续作为安全的新颖性结论。本轮发现 Minima-KV 和 Kitty，前者直接涉及混合格式的逻辑 KV 页与分页 decode，后者涉及混合精度 Key 页布局。
- “低精度通信 × ring 重叠”已有跨场景先例 FastUSP。自回归 LLM、NPU 与扩散推理不同，但组合本身不能再被视为无人研究。
- “prefill 分片、decode 保留完整 KV”也有现成系统先例：AMD ATOM 官方 PCP 文档明确描述了这个路径。复用 ring 已传数据的实现细节仍可比较，整体架构不宜称首创。
- “没有质量可用且增加容量的配置”过于绝对：10 月 28 日原报告已有 FP4 修复配置的部分正向质量检查与分配器容量记录；但它没有解决全部自由生成问题，也没有实现更高并发吞吐。它与变长 arena 的旧 FP4 策略还不是同一个配置。

## 2. 项目实际包含哪些不同的研究对象

| 对象 | 实现位置 | 当前边界 |
| --- | --- | --- |
| 原有 CUDA PSP-KV | `csrc/attention/psp_kv/`、`psp_kv_attn.py` | 来自已有 PSP-KV/Virthub 集成；不能把 fork 的全部能力都归为本次新增贡献 |
| 变长 KV arena | `vllm/v1/attention/backends/psp_kv_ascend_arena.py` | K/V 独立字节 arena、每物理块格式/偏移、完整块重编码与压实；文件明确限定单序列、无 prefix cache、无 KV transfer、eager 等条件 |
| 质量修复的压缩 attention | `psp_kv_ascend_strategy.py`、`ascend/native/` | key centering、有限 E2M1、独立尺度、BF16 tail128、Vector/Cube 执行路径；与旧 arena 的质量结论分开报告 |
| 上下文并行实验 | `ascend/context_parallel_profile/`、`context_parallel_overlap/` | zigzag、prefill KV ring、decode 统计量 all-gather/merge；目前是独立固定 batch 原型，不能直接称 vLLM continuous batching 服务结果 |

`conf/pspkv.toml` 的默认 `storage.mode="fixed"` 明确说明：低比特放进固定宽度槽并不自动省池容量。论文需要指明每组实验到底用了 fixed、variable 还是专门策略路径。

## 3. 必须正面比较的相关工作

### 3.1 量化算法与混合精度

| 文献 | 已做的核心事情 | 对本项目主张的影响 |
| --- | --- | --- |
| [KIVI，ICML 2024](https://arxiv.org/abs/2402.02750) | K 按通道、V 按 token 的非对称低比特 KV 量化 | 低比特 KV、K/V 分别处理不是新意；本项目有限 FP4 路径也不能称为完整 KIVI 实现 |
| [KVQuant](https://arxiv.org/abs/2401.18079) | 针对 KV 分布的低比特量化，包括 pre-RoPE 等设计 | 应作为质量与量化粒度的参考，不能只与未经调优的 FP4 对比 |
| [MiKV，2024](https://arxiv.org/abs/2402.18096) | 重要内容高精度，低重要内容以低精度保留 | “重要性决定精度”已有明确先例 |
| [KVTuner，ICML 2025](https://arxiv.org/abs/2502.04420) | 层级 K/V 精度对的离线搜索，在线复用配置 | “校准后冻结配置、减少在线决策”不能独立作为创新 |
| [QServe](https://arxiv.org/abs/2405.04532) | W4A8KV4 与系统协同设计，降低反量化开销 | “压缩率不等于加速”已有研究；需要证明 NPU 上更具体的机制与决策收益 |

### 3.2 与分页混合精度最接近的工作

**[Minima-KV，arXiv:2608.23834](https://arxiv.org/html/2608.23834v1)**：近期/Anchor 页保留 FP8，旧页使用 TQ3；用不同格式的 kernel 计算局部 attention，再统一 softmax 合并。原文 §4.1 明确涉及逻辑 block table、格式对应的物理存储与无完整 dense shadow 的直接 decode。因此它直接覆盖“不同逻辑 KV 页采用不同格式且可共同参与 attention”的大主张。原文采用分格式物理存储；本项目单 arena 变长偏移/压实可能是结构差异，但还需要实验证明优于分池实现。它是预印本，且其质量测试与直接 kernel 性能记录属于不同配置，不能把对方所有结果拼成一个配置。

**[Kitty，arXiv:2511.18643](https://arxiv.org/html/2511.18643v1)**：按 Key 通道灵敏度动态提高少数通道精度，并提供以页为中心的布局和 kernel。它与“整页选一个位宽”不同，但已把混合精度、页布局、合并访存和执行效率联合处理。因此“考虑了页布局”仍不足以构成差异。

要支撑本项目的存储创新，最有效的对照是：**同一 NPU、相同 codec、相同精度分配，比较分格式 pool 与单 arena**，报告内外碎片、峰值内存、压实字节和暂停时间、graph 兼容性及最终 goodput。单纯换成 Ascend 不构成强新颖性。

### 3.3 上下文并行与低精度通信

| 文献/系统 | 已做的事情 | 本项目仍可研究的部分 |
| --- | --- | --- |
| [Ring Attention](https://arxiv.org/abs/2310.01889) | 环式交换与块计算重叠 | NPU 上的具体实现与实测边界，不能认领 ring/重叠本身 |
| [Context Parallelism for Scalable Million-Token Inference](https://arxiv.org/abs/2411.01783) | 精确 pass-KV/pass-Q，覆盖 prefill 和 decode | 应与 pass-Q 对比，不能只比较自己的 all-gather 版本 |
| [Star Attention，ICML 2025](https://arxiv.org/abs/2411.17116) | 两阶段长序列分布式推理，prefill 含块稀疏近似 | 区分精确注意力与近似注意力；分阶段处理并非新概念 |
| [FastUSP，2026 预印本](https://arxiv.org/html/2602.10940v1) | 扩散推理中的 FP8 collective、ring 双缓冲重叠与图编译 | 场景不同，仍是“低精度通信+重叠”的组合先例；本轮未独立验证其性能数字 |
| [vLLM-Ascend CP 官方设计文档](https://docs.vllm.ai/projects/ascend/en/v0.23.0/developer_guide/Design_Documents/context_parallel.html) | 已有 PCP/DCP | 不能写首次实现 NPU CP；要对比已有插件实现 |
| [AMD ATOM PCP/DCP 官方文档](https://rocm.docs.amd.com/projects/atom/en/main/context_parallel_guide.html) | PCP 切 prefill tokens，每 rank 保留完整 KV，decode 不分片；另支持 DCP | “复制完整 KV 以免 decode 分片通信”的总体结构已有先例；这是滚动官方文档，不等同于已审稿论文 |

因此，本轮不能支持“低精度 CP 没有人做过”。更窄的“910B3 上给定质量和显存约束，何时选压缩、分片或复制”的决策问题仍值得研究，但尚未证明新颖且优于已有策略。

### 3.4 Ascend 低比特与反量化

- [Unleashing Low-Bit Inference on Ascend NPUs，ACL 2026 Industry](https://aclanthology.org/2026.acl-industry.57/) 已评估 HiF8/HiF4，含 KV-cache。它不自动证明这些格式在本项目 910B3+CANN 组合中可直接使用，但足以排除“首个 Ascend 低比特 KV 研究”的主张。
- [Multi-Scale Dequant，arXiv:2605.13915](https://arxiv.org/abs/2605.13915) 已研究分离计算单元上的反量化瓶颈，提出激活分解方法。因此本项目的 reader/bridge 测量有价值，但“首次发现 Vector-Cube 停顿”不成立。该文摘要包含数值模拟结果，比较时需区分理论/模拟和目标硬件实测。

## 4. 现有证据可以怎样写

### 4.1 最可靠的主线：CP 不同阶段需要不同优化

来源：[CP=1/2 受控报告](../ascend/results/2026-11-06-cp-comm/control/RESULTS.zh-CN.md)。910B3，严格 FP32 计算；0.6B 为 B=8、输入2048/输出32；4B 为 B=8、输入1024/输出16；各两轮：

| 模型/KV | CP=2 相对 CP=1 prefill 加速 | decode 耗时变化 | 完整请求耗时变化 |
| --- | ---: | ---: | ---: |
| 0.6B / FP32 | 2.149× | +17.15% | −13.77% |
| 0.6B / FP16 | 2.411× | +12.74% | −18.02% |
| 4B / FP32 | 2.055× | +26.29% | −22.35% |
| 4B / FP16 | 2.158× | +23.30% | −25.27% |

可写：在这些具体形状和实现下，prefill 获益而 decode 变慢；收益取决于输出长度。不可外推为“所有 CP 的 decode 都更慢”。超过 2× 的部分尚未有隔离归因，不应解释成负通信成本。

来源：[精度对照](../ascend/results/2026-11-06-cp-comm/REPORT-CP-fp32-vs-fp16.zh-CN.md)、[重叠消融](../ascend/results/2026-11-06-cp-comm/overlap/REPORT.zh-CN.md)、[HCCL 微基准](../ascend/results/2026-11-06-cp-comm/micro/RESULTS.zh-CN.md)：

- FP32→FP16 的 KV 存储/传输让 ring 载荷减半，时间约104.1→51.0 ms（0.6B）、67.3→33.8 ms（4B）。这是受控观测，但 FP32 KV 不是常规 BF16 serving 的强基线。
- 0.6B FP16 KV，ring 重叠让 TTFT 454.8→419.9 ms；Event 暴露范围51.87→0.01 ms不是整个请求减少51.86 ms，也不能证明链路通信已消失。
- 73,728 与147,456 B 的 all-gather 微基准耗时近似相同（0.1557/0.1563 ms）。在这些消息大小下主要受固定开销影响。
- Python 层统计量 FP16 cast 使 decode 增慢14.4%，是“减少字节反而更慢”的实证；不能据此否定原生融合实现。
- 微基准报告开头修正了 batch 口径，正文仍残留旧的“ring只有12–14%是线速”说法。引用应采用更正口径；不要机械摘录旧句。

这些支持一个**测量贡献候选**：给出 prefill 的带宽成本和 decode 的固定调用/依赖成本，并证明两种优化需要分开决策。成本模型和按模型选择策略还需要新增实现与验证。

### 4.2 量化不是“完全失败”，也没有“全指标获胜”

来源：[2026-10-28 原始质量与性能报告](../ascend/results/2026-10-28-quality/REPORT.zh-CN.md)。Qwen2.5-7B 基础版、单910B3、BF16权重、B=1、block128、最长测试输入8192：

| 配置 | 固定窗口 teacher-forced PPL | KV池可分配token槽 | 8192输入/32输出延迟 |
| --- | ---: | ---: | ---: |
| BF16 | 6.30111 | 113,664 | 三次夹测约1.089–1.098 s |
| centered E4M3 | 6.33394（+0.52%） | 218,880 | 1.151105 s |
| 有限FP4+channel scales+BF16 tail128 | 6.34382（+0.68%） | 437,632 | 1.144284 s |

该 FP4 配置通过报告中的6个检索样本，512输出短前缀检查也越过了尾窗口；但部分自由生成重复率仍劣于 BF16。报告记录的延迟相对夹测 BF16 均值仍慢约5.1%（长输入）。

必须区分：

1. 这是固定窗口检查，不是完整语料 PPL 或部署质量认证。
2. 池 token 槽增加，不等于已支持相应长度的单请求；max_model_len 仍为8320。
3. KV有效数据约3.76×压缩是含tail等状态的形状特定估算，不是进程总显存减少3.76×。
4. 服务仍有单请求限制，没有实测容量增益转化出的并发goodput。
5. 质量配置与旧 arena/legacy FP4 性能配置不相同，不能跨配置拼接容量、质量、速度。

值得写成的研究问题是：**为什么压缩提高了 KV 容量，却未降低低并发延迟；在什么上下文/并发范围内，它能转化为 SLO 内完成的请求增加？** 后半句目前仍待实验。

## 5. 三个选题，按当前完成度排序

### A. 测量论文：NPU 上压缩 KV 与 CP 的收益边界

建议题目：*When KV Compression Helps: Storage, Dequantization, and Synchronization Trade-offs on Ascend NPUs*。

可组织的贡献：

- 同平台、受控精度/重叠开关的阶段成本测量，清晰区分字节成本和固定同步成本。
- 容量、质量、单请求延迟的配置级联合评估，保留负结果。
- 建立并验证可预测边界的成本模型，而不是仅罗列计时表。

风险：仅报告“prefill更快、decode更慢”仍偏弱；需要跨长度/模型/并发的可预测结论。单卡量化和CP若无法形成同一个可验证模型，应选一条作为正文主线，另一条仅作背景或后续工作。

### B. 系统论文候选：质量约束下的阶段与精度联合选择

这是一条**后续研究建议，不是当前已完成创新**。输入长度、预期输出长度、KV预算和质量要求，选择单卡/CP，以及传输与存储精度；若实现复制式decode，再纳入显存与设备占用成本。

可从简化模型开始：

`T_request = T_prefill + (N_output − 1) × T_decode`。

其中通信项拆为 `n_calls × alpha + bytes / bandwidth`，另外计入cast、重排、反量化和暴露等待；发生重叠时按依赖路径计时，不能直接相加。用模型预测策略交叉点，再在未参与拟合的形状上验证。

关键对照：固定BF16/FP8、仅压缩、仅重叠、现有PCP/DCP、TP、pass-Q、简单阈值策略与离线最优策略。若联合策略只是挑中了更快的已有配置、且无法优于简单阈值，论文新意仍弱。

### C. 存储系统论文候选：混合位宽分页的单arena管理

以变长块、独立K/V预算、寻址、压实和请求生命周期为核心，而非强调“首个页级混合精度”。必须与Minima-KV式分格式物理存储和Kitty式页布局区分。

最需要补的是：同一codec下的存储组织对照、多请求分配释放、碎片/压实尾延迟、prefix共享/copy-on-write、graph安全和SLO goodput。现有单序列eager arena尚不足以支撑通用serving系统的主张。

## 6. 优先补什么，而不是继续堆优化

| 优先级 | 工作 | 决定的问题 |
| --- | --- | --- |
| P0 | 以本轮原文证据更新新颖性表，锁定一个论文问题 | 避免把Minima-KV/Kitty/FastUSP/ATOM已有机制当作创新 |
| P0 | BF16计算+BF16 KV 与 BF16计算+FP8 KV 的同后端对照 | FP32→FP16观察能否推广到实际部署基线 |
| P0 | 固定同一配置绑定质量、实际内存和延迟 | 排除把不同配置最优数字拼接的错误 |
| P1 | 长度/输出/并发扫描，重复配对并报置信区间 | 找到压缩与CP真实获益范围，验证成本模型 |
| P1 | 原生BF16、插件PCP/DCP、TP与pass-Q对照 | 排除弱基线造成的性能优势 |
| P1 | RULER/长文任务、PPL和自由生成共同检查 | token相同和少量检索通过不能替代质量评估 |
| P2 | 若走存储主线：同codec的分池vs单arena实验 | 证明arena差异有实际收益 |
| P2 | 若走阶段选择主线：实现复制KV，计入设备时间/峰值内存 | 避免只按单请求时延忽略冗余计算和并发损失 |

多卡比单卡快并不自动意味着资源效率更高；系统论文宜同时报告每请求设备时间或固定卡数下goodput。小模型、两卡、固定batch的结论应明确限定适用范围。

## 7. 写进论文时的主张等级

| 主张 | 当前判断 |
| --- | --- |
| 实现了实验性的Ascend混合精度KV/变长arena | 可以作为实现事实，列出受限条件 |
| 在指定两卡形状中，CP prefill加速、decode变慢 | 可据仓库结果报告，需更多重复与强基线 |
| 某FP4配置通过固定窗口损失/检索检查且池容量增加 | 可以，必须同时说明自由生成和延迟局限 |
| 首个混合精度KV / 首个混合格式分页KV | 不支持，已有直接相关工作 |
| 首个NPU CP / 首个低精度通信+ring重叠 | 不支持，已有论文或官方系统先例 |
| 压缩后无损且更快、容量已变成更高吞吐 | 当前证据不支持 |
| 提出了可泛化的阶段/精度联合最优策略 | 尚未实现与证明，只能列为候选研究方向 |

上述“候选贡献”是基于已核查材料的判断，不是完整检索意义上的首创性证明。正式写作仍需追踪引用链和论文最新版本；本轮没有逐篇复核原研究目录声称的全部69项来源，也没有依据未打开的搜索摘要认定它们成立。

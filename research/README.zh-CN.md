> **2026-11-14 写作范围更新（用户指定）**：论文覆盖 NVIDIA RTX 5090 与 Ascend，按 OSDI 研究论文组织。旧 A100/L40/4090 实验已退出论文证据，本文中的旧 GPU 数据及基于它们的判断不再用于新稿。当前入口：[OSDI 框架](paper/OSDI_OUTLINE.zh-CN.md)、[英文草稿](paper/draft.md)、[证据规则](paper/EVIDENCE_POLICY.zh-CN.md)。历史日志保留归档，不自动导入新稿。

# 这个项目能发什么论文：研究点分析与选题建议

> 分析对象：`/home/zmh/workspace/vllm-pspkv`（vLLM 0.20.2 定制 fork + Virthub PSP-KV 后端 + `ascend` 分支的昇腾 910B3 移植与 CP 实验）。
> 分析依据：仓库内代码、`ascend/results/**` 全部现场实验报告、两轮/配对口径记录；配套三份材料：
> [证据审计](EVIDENCE.zh-CN.md)（每个数字的证据等级与口径）、[实现审计](IMPLEMENTATION.zh-CN.md)（代码机制到论文方法节的映射）、
> [文献与新颖性定位](LITERATURE.zh-CN.md)（相关工作、审稿人攻击面、venue 适配）。
> 结论只使用仓库里**实测过**的数字；"预估/上界"一律标注。

---

## 0. 结论先行

这个项目不是"一个想法缺实验"，而是"**一堆高质量实验还没被组织成论文**"。按可发表性排序：

| 优先级 | 论文方案 | 一句话卖点 | 证据成熟度 | 主要缺口 | 推荐 venue 档位 | 预计工期 |
| --- | --- | --- | --- | --- | --- | --- |
| **P1（主推，先做 measurement 版）** | **精度感知的上下文并行推理：代价结构、精度旋钮与复制式 decode（后者为上界/E1 后升级）** | CP 是 prefill 加速器而非 decode 加速器：prefill ring 是带宽型（KV 精度减半→ring 时间近似减半、大部分可被计算盖住），decode 的代价是"每层一次跨卡同步"（压缩载荷无效，只能靠结构消除）；据此给出 **ring 重叠 + 精度旋钮** 的实测，以及 **decode 复制 KV** 的设计与上界 | ★★★★☆：CP=1/CP=2 受控对照、2×2 矩阵、纯 HCCL 微基准、两模型两精度、逐 token 一致 | **E2（BF16/FP8 基线）未过则核心新意不成立**；decode KV 复制未实现（只有上界）；CP=4/长上下文/生产集成/TP 基线缺失；**CP 算法本身已有文献**（§0.1） | **E1/E2 完成前只投 CCF-B/C 或 SCI 期刊**；完成后再冲 MLSys/ASPLOS/SC | 6–10 周（measurement） / 14–18 周（system） |
| **P2（第二篇：负结果/测量体裁；E12 前不进 MLSys/ASPLOS）** | **块粒度、变长、精度可扩展的分页 KV cache：设计、边界与"为什么在 NPU 上还没换来加速"** | 把**物理 KV 页**作为精度分配与寻址单元（同池内块字节宽度不同、在线压实、分配时冻结精度）；但**当前没有一个"质量可用且省容量"的工作点**（1.33× 与 2.0× 配置的质量未通过，质量可用的 centered E4M3 容量无增益）——论文的主结论应是这个边界，而不是"三角全赢" | ★★★☆☆：28 组实验、含大量负结果与可复核口径；block 粒度新颖性经文献检索未被占（需同粒度 baseline） | **无质量可用的容量增益（关键）**；同粒度 baseline；"容量→goodput"正向场景；为什么 E2M1 而非 HiF4 | ICS/ICPP/CLUSTER、ACL-Industry、中文 CCF-A/B 期刊（负结果/测量体裁）；E12 出正向场景后才考虑 MLSys/ASPLOS | 4–8 周 |
| **P3（备选）** | **Cube/Vector 分离架构上的压缩 KV 注意力 kernel** | UB 分块 + LUT 位精确解码 + 双 Vector / V 双缓冲 / PV 区间 K 预取，把参考实现加速 7.19×（kernel）/13.3×（e2e），并量化"为什么仍慢于厂商 BF16"（reader/bridge/GQA padding 43.75%） | ★★★☆☆：算子与整模型都有数据，但硬件计数器缺失、utilization 靠源码推断 | 缺硬件计数、缺厂商融合算子上限、且 **MSD 已系统分析 Vector-Cube 反量化停顿** | IPDPS/ICPP/CLUSTER、CCF THPC、中文核心期刊 | 8–12 周 |
| P0（不推荐现在做） | 完整 PSP-KV 系统论文（"按块精度的分页 KV cache"） | 设计（变长 arena、精度表、三种布局、分配时精度 map）本身是系统贡献 | ★★☆☆☆：CUDA 侧没有本仓库的性能实测，TMA/高性能路径未接；核心 predictor 在 Virthub 外部组件里 | 需要 NVIDIA H100/5090 实测、与上游 IP 归属切割 | 只有拿到 GPU 机时后考虑 | — |

### 0.1 文献核查后的三个硬约束（决定论文怎么"说"）

> 来源：[LITERATURE](LITERATURE.zh-CN.md)（已核实 69 篇/官方页面，检索空白单列）。这三条如果不遵守，投稿会被一句话打掉。

1. **"CP 用于推理"不新**：Meta 的 *Context Parallelism for Scalable Million-Token Inference*（arXiv 2411.01783，已核实：pass-KV 与 pass-Q 两种无损精确 ring 变体，覆盖 full prefill、persistent KV prefill 与 **decode**，128×H100 上 1M 上下文 prefill 77 s）、Star Attention（ICML 2025）、Ring/Striped/Ulysses/USP/LoongTrain 已把 CP 的算法与重叠做透；**昇腾生态也已有 CP**（vllm-ascend 的 context_parallel 文档、MindIE）。→ 我们不能写"首个 NPU 上的 CP"或"提出 CP 推理"；只能写"**精度 × CP 的耦合**（KV 精度→ring 字节→TTFT，检索未见直接对应工作）+ **逐层小 collective 的成本形态分解** + **decode 复制 KV 的结构方案**"。另需注意：pass-Q 本身就是"沿环传 query/状态、而非 all-gather 统计量"的 decode 方案，与本文的"统计量 all-gather"和"复制 KV"是三种可选机制——论文必须放在一起比较（E15），否则会被问"为什么不用 pass-Q"。
2. **"混合精度 KV"不新**：KVTuner（ICML'25，层粒度）、MiKV、PN-Mix（EMNLP'26，prefill 冻结）、Jet-QSparse（页级回退）、LoopKV（(loop,layer) 冻结计划）、RateQuant、SemKV、WindowQuant 已覆盖层/头/通道/token/窗口粒度。→ 唯一可辩护的粒度是"**vLLM 物理 KV 块 + 同池变长字节 + 在线寻址/压实**"（检索未见直接对应），但**必须补同粒度强 baseline**（在同一 paged 后端上实现 per-layer / per-head 混合精度），否则会被判"挑弱 baseline"。
3. **昇腾上的低比特/HiFloat 已有工作**：ACL 2026 Industry 的 *Unleashing Low-Bit Inference on Ascend NPUs*（HiF8/HiF4，含 KV 评测）证明"昇腾 4-bit 格式评估"已有人做；MSD（arXiv 2605.13915）已系统分析 **Vector-Cube 反量化停顿**。→ 必须回答"**为什么用 E2M1 而不是 HiF4/HiF8**"（本仓库未核实 910B3+CANN 9.0 上 HiF4 的 KV 可用性，见 LITERATURE §9-5），并把 kernel 贡献降级为"实现 + 归因"，不能写"首次 4-bit KV"或"4-bit 不可行"。

**一句话**：P1 的贡献必须从"我们做了 CP"改成"**我们测量并优化了精度与 CP 的耦合**"；P2 的贡献必须从"我们做了混合精度 KV"改成"**我们把物理块作为分配单元，并解释了为什么它在 NPU 上还没换来加速**"。

**一句话建议**：P1 与 P2 **取向不同、但都有明确的"投稿 gate"**——P1 数据最硬、有 2× 级 prefill 正向结果，但核心新意（精度旋钮）只有在 **E2 通过**后才成立；P2 新颖性更高，但目前**没有质量可用且省容量的工作点**，只能先做负结果/测量论文。**先花 2–3 天做 E13（M1 检索确认）与 E14（HiF4/FP8 平台事实）**，然后按 §0.2 的 venue 决策表决定投哪档；两篇不要硬塞成一篇。

### 0.2 证据档位 → venue 决策表（避免"定位与 venue 自相矛盾"）

| 证据档位（完成情况） | 能支撑的论文形态 | 现实 venue | 不能投 |
| --- | --- | --- | --- |
| 现状（CP 数据 + 28 组量化/负结果，E1/E2 未做） | P1 measurement 短文 / P2 负结果论文 | CCF-B/C 会议（ICS/ICPP/CLUSTER/HPDC 档）、中文 CCF-A/B 期刊、ACL-Industry、workshop | MLSys/ASPLOS/SC/OSDI（会被"无端到端正收益/无质量可用配置"打掉） |
| + E2 通过（BF16/FP8 ring 有质量可用配置） | P1 measurement 论文（精度旋钮成立） | 同上 + MLSys（measurement 可接受） | ASPLOS/SC 仍需要更强的系统新意 |
| + E1 实测（复制式 decode 实现）+ E3（TP）+ E6（质量） | P1 system 论文 | CCF-B/C 会议、SCI 期刊（TPDS/TACO/JCST）；可冲 MLSys | ASPLOS/SC 需要 E8（生产集成）或 CP=4/128K |
| + E8（serving 集成）+ E5（128K） | P1 系统论文（完整） | MLSys/ASPLOS/SC | — |
| P2 + E11（同粒度 baseline）+ E12（容量→goodput 正向场景） | P2 设计/系统论文 | MLSys/ASPLOS 可能；否则维持负结果定位 | 顶会（无 E12 时） |

---

## 1. 资产盘点：这个项目手里有什么

### 1.1 代码资产（可以写成"系统实现"的部分）

| 资产 | 位置 | 论文价值 |
| --- | --- | --- |
| vLLM v1 `AttentionBackend` 的 PSP-KV 后端：按物理块精度表、K/V 字节 arena、三种页布局（Basic/Enhanced/BTKV） | `vllm/v1/attention/backends/psp_kv_attn.py`、`csrc/attention/psp_kv/**` | 中：是"可落地的系统"证据，但 CUDA 高性能路径未完成（见 [实现审计](IMPLEMENTATION.zh-CN.md)） |
| 昇腾后端：固定 FP8、统一 FP4、变长 arena、完成块精度策略、校准冻结的分配时精度 map、非对称 K/V 预算 | `vllm/v1/attention/backends/psp_kv_ascend*.py` | 高：变长字节 arena + 分配时精度决策 + fail-closed 是可写成"设计"的系统机制 |
| Ascend C 原生 kernel：`packed_scatter`、LUT 向量化解码、tiled 融合注意力、RoPE 融合写入、CP 的 FP32 Cube/merge/Cast | `ascend/native/*.asc`、`ascend/context_parallel*/native/*.asc` | 高（P3 主体）：位精确 LUT、双 Vector/Cube 流水、阶段级 cycle 归因 |
| CP 实验框架：zigzag 分片、逐层 KV ring、decode 统计量 all-gather + 原生 merge、ring 重叠开关、FP32/FP16 双模式 | `ascend/context_parallel*/` | **最高（P1 主体）**：同一份代码的 CP=1/CP=2 对照，是"部署选项"级别的公平比较 |
| 校准/审计工具链：`calibrate_precision.py`、checker 系列、`analyze_*.py`、component profiler | `ascend/*.py` | 中：artifact / 可复现性加分 |
| 测试：`tests/v1/attention/test_psp_kv*.py`（CPU 契约 + NPU 字节级） | `tests/` | 中：正确性章节的证据 |

### 1.2 证据资产（按受控程度分级，详见 [EVIDENCE](EVIDENCE.zh-CN.md)）

- **受控 A/B（可直接作主结果）**
  - CP=1 vs CP=2，同代码、同卡组、两轮反转顺序、逐 token 一致：prefill 加速 **2.05–2.41×**，decode 慢 **12.7–26.3%**，整请求快 **13.8%（0.6B/FP32）/18.0%（0.6B/FP16）/22.4%（4B/FP32）/25.3%（4B/FP16）**（`ascend/results/2026-11-06-cp-comm/control/RESULTS.zh-CN.md`）。**注意 2.41× 略超理想 2×，原因未做隔离实验，论文中只可写"端到端事实"**（EVIDENCE X12）。
  - FP32 KV vs FP16 KV（CP=2）：ring 载荷与时间**精确减半**（0.6B 104.1→51.0 ms，4B 67.3→33.8 ms），TTFT 降低 **10.8%/4.7%**（`.../REPORT-CP-fp32-vs-fp16.zh-CN.md`）。
  - ring 与计算重叠：ring 暴露 51.87 ms→**0.01 ms**，TTFT −7.68%/−2.61%/−1.48%（2K/1K/8K），token 与 logits 与对照完全一致（`.../overlap/REPORT.zh-CN.md`）。
  - 2×2 矩阵（精度 × 重叠）：TTFT 509.8→**419.7 ms（−17.7%）**，两项部分叠加（`.../REPORT-CP-fp32-vs-fp16.zh-CN.md` §0）。
  - 单卡 FP32 计算 + FP16 KV：128K 输入 / 8192 输出 / batch=1 时完整请求 **−5.16%**、decode **−9.48%**（两轮 token 一致）；同一报告里 16K 输入的 batch=1/2/8 全部是负收益，且出现过第 41 token 分歧——引用必须带形状（`ascend/results/2026-10-31-ttft-extended/REPORT.zh-CN.md`）。另有 128K/512 输出 decode −3.12%、44K×3/2048 输出 decode **−7.32%**、total −3.19%（`2026-10-29-fp32-fp16/`、`2026-10-30-fp32-output-batch/`）。
  - 主机提交路径优化：元数据复用使同步拷贝 168→0、P50 −8.4%–11.3%（设备时间不变）；图重放使请求 P50 −67.8%–70.8%，但设备 kernel 时间仅 −2.3%——"约 3× 加速"必须带"请求级/同进程开关/单请求短上下文"口径（`2026-10-25-metadata/`、`2026-10-26-pipeline/`）。
  - 质量回归：1143 个续写位置 top-1 100% 一致、后缀 PPL 差 <0.001%、4/4 任务正确（`ascend/results/2026-10-29-fp32-fp16/REPORT.zh-CN.md`）。
- **纯通信微基准（解释机制用）**
  - HCCS P2P 线速 **18.48–18.60 GB/s**；prefill ring 的 in-situ 时间 **97–99%** 就是链路时间。
  - decode all-gather 是**延迟受限**：73,728 B 与 147,456 B 的单次耗时几乎相同（0.1557 vs 0.1563 ms），固定开销 ≈0.11 ms/call。
- **负结果（最稀缺的资产）**
  - 统计量 FP16 压缩：载荷减半但 decode **+14.4%**（Python 层多 2 个 Cast kernel）；"不要压缩延迟受限的载荷"。
  - async 提交、`HCCL_OP_EXPANSION_MODE=AIV`：模型级无收益。
  - 16K 输入多 batch（B=1/2/4/8）下 FP16 KV 无收益甚至更慢，只有 128K 单序列才有 −9.48%。
  - 统一 FP4 / 完成块策略 FP4 / 非对称 K/V：**容量 1.33–2.0× 但输出乱码**；根因是 K/V 幅值差 ~1000× + E2M1 只有 1 位尾数。
  - 量化后单请求仍比原生 BF16 慢（E4M3 3.6–5.3%、FP4 5.1–7.2%）（`ascend/results/2026-10-28-quality/REPORT.zh-CN.md`）。
- **方法学资产**
  - 两轮反转顺序、每轮取最慢 rank、同卡配对、profiler 干扰单独核账、把"Event 范围≠可加时间"写成口径、保留全部失败与离群轮次。这套纪律本身可以在论文的 evaluation/artifact 章节加分（P2 甚至可以作为"可信测量"的一部分）。

### 1.3 必须承认的短板

1. **CP 没有接入 vLLM serving**：是 Transformers 进程内固定 batch 实验，每卡复制权重，不是 continuous batching 服务。审稿人一定会问生产相关性。
2. **只有 2 个 rank、最多 8192 token 的完整模型 CP 测试**（128K 只有 primitive 验证），缺 CP=4/8 与 32K/128K 端到端。
3. **没有 TP 基线**：为什么用 CP 而不是 TP？必须回答或补实验。
4. **模型小**（Qwen3-0.6B / Qwen2.5-7B / Qwen3-4B-Instruct），缺 13B+ 与真实长文任务。
5. **FP32 计算基线 vs 主流 BF16 serving**：FP16 KV 相对 FP32 KV 减半，但 BF16 serving 的 KV 本来就是 2 字节——**这个"减半"只在"需要高精度计算"的负载里成立**。论文必须要么换 BF16/FP8 基线，要么把场景限定为"精度敏感推理"。
6. **没有 NVIDIA 性能数据**：本机 RTX 4060 Ti 只做过 NVRTC 数值对照（108 组、最大误差 <1e-3）；历史 NVIDIA 日志未找到；TMA/BTKV 高性能路径未接入。跨硬件泛化性只能靠机制论证。
7. **FP4 质量失败**：如果论文主打"精度可扩展"，4-bit 是绕不过去的；目前只能写"边界与教训"。

---

## 2. 研究点清单（R1–R10）

> 每条给出：研究问题 → 可写进论文的结论 → 证据 → 缺口 → 审稿人风险 → 推荐度。
> 数字均可在 [EVIDENCE](EVIDENCE.zh-CN.md) 找到出处与口径。

### R1 ★★★☆ CP 的代价结构分解与适用边界

> **新颖性提示**：CP 算法与"ring 与计算重叠"已被 Ring Attention / Striped / Meta 2411.01783（推理 CP，pass-KV）做过，昇腾生态也已有 CP（vllm-ascend/MindIE）。因此 R1 的价值不在"做了 CP"，而在"**在 NPU/HCCS 上把 CP 的成本形态测清楚**"——这是 measurement 贡献，不是算法贡献，措辞必须相应收敛。

**RQ**：在 NPU 上，上下文并行到底在哪一段花钱？什么时候值得用？

**可写的结论**：
- CP=2 vs CP=1（同代码、同卡）：prefill **2.05–2.41×**，decode **+12.7%/+23.3%**（0.6B/4B），整请求 −13.8%/−22.4%（输出 32/16 token）。
- 通信成本不是一种钱，而是四种：**线速字节**（prefill ring，97–99% 是链路时间）、**HCCL 固定开销**（≈0.11 ms/call）、**两 rank 到达差**（0.6–1.1 ms/次）、**host enqueue**（≈0.18 ms/次）。decode 的暴露中纯 HCCL 只占 27–37%。
- 由此得到决策边界：**输出超过约 50–109 个 token 后 CP=2 总时间反超 CP=1**（模型/精度不同；该临界长度是**由实测每步代价线性推算的 estimate**，尚未扫输出长度实测，见 EVIDENCE X11）。

**缺口**：prefill 加速**超过理想的 2×**（2.41×）需要归因——是 CP=1 路径的 tile/split 效率差，还是测量噪声？审稿人一定会追问；需要 per-component 分解（已有 profiler 框架，补一次实验即可）。
**审稿人风险**：没有 TP 基线；"固定 batch 复制 prompt"不能支撑吞吐结论。
**推荐度**：★★★★★（数据最硬、故事最完整）。

### R2 ★★★★ prefill KV ring 与本地 attention 重叠

**RQ**：ring 传输能不能藏进计算？代价多大？

**可写的结论**：
- 把 `isend/irecv` 从"算完再提交并等待"改成"计算前提交、计算后等残余"（约 15 行），ring 暴露 **51.87 ms → 0.01 ms**，TTFT **−7.68%**（0.6B/2K）、−2.61%（4B/1K）、−1.48%（4B/8K，−220 ms）。
- 8K 长上下文隐藏率 **~85–90%**；数值零影响（token 与 logits 与对照逐位一致）。
- 与精度旋钮的叠加关系：FP16 −11.0%、重叠 −13.2%、合计 **−17.7%**（部分叠加）。

**缺口**：更长的 32K/128K 复测；提交/等待下沉到下一层的"side-stream 状态机"版本未做（剩余可恢复空间约 1/3）。
**审稿人风险**："overlap 在 Ring Attention 训练里是标准做法"——需要把贡献定位成"在 NPU/HCCL + 推理场景下的可测收益与边界"，而不是算法首创。
**推荐度**：★★★★（贡献小但证据极强，是 P1 的"方法"卖点之一）。

### R3 ★★★★ decode 全量 KV 复制（结构性方案，未实现但上界已量化）

> **新颖性提示**：Star Attention（ICML'25）与 DistAttention/Infinite-LLM 已有"分片 prefill + 合并/集中式生成"的思路，Meta 2411.01783 也覆盖 decode 的 ring 变体；"复制 KV 以避免 decode collective"本身可能是工程常识。可辩护的差异应落在：**零新增通信（复用 ring 已传载荷）+ 与压缩副本结合后 128K 可行 + 用 CP=1 对照把收益上界量化**。

**RQ**：decode 的跨卡同步能不能不靠"压缩载荷"解决？

**可写的结论**：
- 命题：**prefill ring 已经把每个 rank 的 KV 发给了所有对端**；把它按全局位置留下来，decode 就在本地全量 KV 上算，**零新增通信**，只需每卡 KV 内存翻倍。
- 收益上界（由 CP=1 对照实测换算）：decode **−11.3%（0.6B）/−18.9%（4B）**，整请求 **−8.8%/−11.5%**；独立口径（HCCL 微基准"消等待"）给出 −22.3%/−14.4%，两者不可相加，且都只是 estimate。
- 内存公式：`M = B × (L + outputs) × layers × 2 × kv_heads × head_dim × bytes`；4B/B8/1K ≈1.13 GiB，4B/B8/32K ≈36 GiB，**128K 必须用压缩副本**。注意这是**单请求 KV**，没有计每卡权重复制、paged 开销、prefix cache 与其他 workspace；64 GiB 卡上 32K 的可行性要实测，不能只看公式。
- 这直接推出架构结论：**prefill CP + decode 单卡（或 PD 分离）** 比"全程 CP"更优。

**缺口**：实现（作者估计 2–4 人日）+ 正确性/长上下文/内存评估。**这是 P1 从"测量研究"升级为"系统论文"的关键一步。**
**并发语义（审稿人必问，当前无答案）**：复制 KV 在 B>1、多请求、prefix caching、chunked prefill 下怎么分配/驱逐/复用？复制副本是否可跨请求共享？E1 必须至少覆盖 B=1/8 与"两请求共享前缀"的语义，否则只能说"单请求原型"。
**审稿人风险**：与 Star Attention（prefill 分布式 + 单机生成）、DistAttention（分布式 attention + 统计量合并）、PD 分离类工作撞车；必须精确划界（见 [LITERATURE](LITERATURE.zh-CN.md)）。
**推荐度**：★★★★★（一旦实现，就是"设计贡献"而非"测量贡献"；未实现时只能作为上界/设计，不能进标题——见 §0.2）。

### R4 ★★★★★ KV 精度作为 CP 的通信旋钮

**RQ**：在 CP 里，KV 精度除了省内存，还能不能直接换通信时间？

**可写的结论**：
- prefill ring 载荷 = `2 × layers × B × kv_heads × 本地 token 数（按 128 对齐） × head_dim × bytes`；**精度减半 → ring 时间近似减半（0.6B 2.04×、4B 1.99×；纯通信微基准 1.96×）→ TTFT 近似 1:1 下降**（0.6B −10.8%、4B −4.7%）。例：0.6B、b8、每 rank 本地 1024 token、28 层，FP32 KV 为 28 × 2 × 8 × 8 × 1024 × 128 × 4 B = 1,879,048,192 B/rank/请求，与实测一致。
- decode 完全不受益：统计量仍是 FP32，`collective_tensor_bytes` 两种精度相同。
- 由此得到"精度只治 prefill"的定量结论，与 R2 组合成 **−17.7% TTFT**。
- 延伸推广：**精度是 CP 的通信调节旋钮**——对 FP8（1/4 字节）应给出约 3–4× ring 缩减的 TTFT 收益（需实测）。

**缺口**：**现实基线缺 BF16/FP8**。当前对照是 FP32 KV（4 B）→FP16（2 B）；生产 serving 的 KV 本来就是 BF16，真正的旋钮是 **BF16→FP8（2→1 B）**。必须补：CP=2 下 BF16 计算 + FP8 KV 的 ring/质量实验，否则"精度通信旋钮"的实用价值会被质疑。**另一个好消息**：文献检索**未找到**"把 KV 精度当 CP 通信压缩手段"的直接工作（[LITERATURE](LITERATURE.zh-CN.md) §9-3），这是 P1 最有希望的新颖点——但发表前应再做一次确认性检索（含全文检索）。
**审稿人风险**：FP8/FP4 的精度损失；"为什么不直接用更低的并行度/更好的互连"。
**推荐度**：★★★★★（这是 P1 与 P2 的接合点，也是最有新意的一条）。

### R5 ★★★★ 解析成本模型 / 自适应 CP 决策（AutoCP）

**RQ**：给定模型、序列、输出长度、互连，如何自动选择 CP 度、KV 精度、是否重叠？

**可写的结论**：
- 用已测常数（HCCS 18.5 GB/s、HCCL 固定 ≈0.11 ms/call、host 0.18 ms/call、到达差 0.6–1.1 ms、每层 ring/attention 时间）构造一个**可校准的解析模型**，预测 prefill/decode/total，并给出 CP 生效的临界输出长度（当前是线性推算值 0.6B 76/109、4B 50/60 token，需实测扫描校验）。
- 模型只需 O(层数) 参数，可在 1–2 次校准 run 内拟合；可用于 serving 的路由/调度策略。
- **带质量约束的目标函数**（否则只是性能模型）：给定质量预算（如 PPL 相对 BF16 ≤ +1%、自由生成重复率不超过 BF16 + 阈值），求 `min(TTFT + λ·decode)` s.t. 质量约束，输出 (CP 度, KV 精度, 是否重叠) 的选择；并给出回退链（E4M3 → E5M2 → BF16/FP16 → 放弃 CP）。需要一张 **(precision, ring bytes, TTFT, quality)** 的 Pareto 表——这是 R5 能否被接受的关键，也是 E2 的产出。

**缺口**：模型未写；需要 4–6 个新形状做留出验证；CP=4 时的扩展项需要补测或标注为外推；Pareto 表需要 E2/E6 的数据。
**审稿人风险**："模型太简单/参数是拟合的"——用留出验证 + 与实测误差 <5–10% 回应；"质量约束是事后编的"——在 E2 前预注册阈值。
**推荐度**：★★★★（工作量小、能让 P1 从"观察"升级为"可操作"）。

### R6 ★★★★ 精度可扩展 KV 的容量–延迟–质量三角（P2 主体）

> **新颖性提示（文献核查后上调）**：以"**物理 KV 页**"为精度分配与寻址单元 + 同池变长字节 + 分配时冻结，是检索未找到直接对应工作的点（最近的是 Jet-QSparse 的页级 BF16 回退、PN-Mix 的 prefill 冻结、KVTuner 的层粒度）；再叠加"无原生低精度 MMA 的 NPU 上，精度缩放只能兑现为容量/带宽、且我们量化了兑现链条每一段开销"（S2）与"精度决策时点与可共享性约束"（S3），这三条是 P2 真正的新颖性所在。代价是：必须补**同粒度强 baseline**，且必须回应 HiFloat（ACL'26）与 MSD（2605.13915）。

**RQ**：在 NPU 上，把 KV 精度降下去，容量、延迟、质量分别怎么变？

**可写的结论**：
- 容量：变长字节 arena 在 0.75 B/elem 预算下 3931 块 vs FP8 2948 块（1.33×）；分配时冻结的全 FP4 map 可到 **5896 块（2.0×，但该配置质量失败）**。
- 质量：FP8 需要**序列级 K 中心化**才能用（attention 输出 RMSE 0.398→0.0245；PPL 从 147 修复到 +0.52%）；FP4 即使 per-head/per-32-dim scale 仍乱码（根因：K/V 幅值差 ~1000× + E2M1 1 位尾数）。
- 延迟：**容量≠延迟**。量化后单请求仍比原生 BF16 慢（E4M3 3.6–5.3%、FP4 5.1–7.2%）；8K attention 每层多 0.063 ms（28 层 ≈1.78 ms/token，31 步 ≈55 ms）。
- 结构约束：vLLM 每个 KV cache group 只有一个 page size，异构 per-layer 格式无法把 FP4 省的容量转给需要 E4M3 的层——这是"变长压缩在 paged serving 里"的硬约束，值得作为一个发现写出来。

**缺口**：任务级质量（LongBench/RULER/精确检索目前只有 6/6 的玩具规模）；替代 4-bit 格式（INT4 线性、per-group offset、K/V 非对称）未试；多请求/continuous batching 未测；**同粒度混合精度 baseline 缺失**；**必须补一个"容量受限时容量能换成 goodput"的正向场景**，否则 A10（"通篇没有一处比 BF16 快"）无法回答。
**审稿人风险**：A10 最致命；其次是 HiFloat/MSD 两条已有工作。应对：把论文定位成"机制/边界研究 + 设计判据"，并给出"什么条件下（显存硬约束、高并发、超长上下文）容量收益才变成可用性收益"的实测。
**推荐度**：★★★★（新颖性高于 P1，但需要补的"正向场景"也更难）。

### R7 ★★ Cube/Vector 分离架构上的压缩 KV 注意力 kernel（P3 主体）

**RQ**：在 AIC/AIV 分离、UB 只有 192 KiB 的架构上，压缩 KV 注意力怎么做才不亏？

**可写的结论**：
- 机制：LUT 向量化解码（FP8 256 项 / FP4 256 项）做到**与标量内核逐位相同**；UB 分块 8 行/批、query 行按头加载一次、双 Vector、V 双缓冲、PV 区间 K 预取；融合 tiled attention 不落 GM。
- 结果：单 token decode 947→132 ms（**7.19×**）；e2e 32 token 40.94→5.25 s（**7.8×**）、静态 E4M3 map 3.08 s（**13.3×**，且含"完成块策略→分配时 map"的策略层变化）；基准是**仓库自家 eager 参考**，同卡 BF16 实测 18.26 tok/s 反而更快（参考 0.78 tok/s、静态 map 10.4 tok/s）。
- 归因：Cube M=16 的 GQA padding（Qwen group=7 → 有效率 43.75%）、reader/桥接固定成本、1:2 AIC/AIV 配比、空 split。

**缺口**：硬件计数器（HBM/L2/Core 利用率）缺失；缺一个"厂商融合算子上限"的公平对照；大模型未测。
**审稿人风险**："7.19× 是和自己的参考实现比；相对厂商是负收益"；且 **MSD（arXiv 2605.13915）已系统分析 Vector-Cube 反量化停顿**、ACL'26 HiFloat 已评过昇腾 4-bit KV——必须引用并把贡献收缩为"存储侧变精度 + 分派 + 逐阶段归因"。
**推荐度**：★★（P3 可以等 P1/P2 之后再做）。

### R8 ★★ 存储精度 ≠ 计算精度：FP32 计算 + FP16 KV 的长上下文收益（P1 的一节 / 独立短文）

**RQ**：只降 KV 存储精度、保持严格 FP32 计算，能换来什么？

**可写的结论**：
- 128K 输入、8192 输出、batch=1：完整请求 **−5.16%**、decode **−9.48%**，两轮输出 token 一致；attention kernel 1.134 ms vs 1.267 ms（−10.5%）。
- 但 16K 输入多 batch（B=1/2/4/8）无收益甚至更慢（最长输出下 B=8 为 −2.06%），且同一报告出现第 41 token 分歧；收益只在**长上下文单序列、decode 访存受限**时出现。
- 另有 44K×3、2048 输出的 decode −7.32%、total −3.19%（两轮、双 FP32 控制、2048 token 全一致）——这是比 128K 案例更"硬"的数据点。
- 质量：1143 个位置 top-1 100%、PPL 差 <0.001%、4/4 任务正确。

**缺口**：BF16 基线、更多模型、更长 context 的端到端；缺硬件计数器解释"为什么 128K 才有收益"。
**审稿人风险**："FP32 计算不是主流场景"（见 §1.3 第 5 条）。定位成"精度敏感推理"或"存储/计算精度解耦的方法学"更稳。
**推荐度**：★★（可以并入 P1 的动机章节，不宜单独投）。

### R9 ★★ 分配时精度决策（校准冻结 map）与变长 arena 的系统机制

**RQ**：精度决策放在什么时候做，才能既不损失质量、又不拖慢运行期？

**可写的结论**：
- 完成块策略（块写满时在原始 K/V 上按最差 KV head 相对 RMSE 选 FP4/E4M3/E5M2/无损）→ 分配时冻结 map（校准一次，运行期按层格式 + headroom ×2 + clamp）→ 去掉完成时重编码/scratch/压实抖动。
- 实测：全 E4M3 map 与固定 FP8 路径输出一致、3.08 s（13.3×）；全 FP4 map 2.0× 容量但质量失败（机制成立、格式不成立）。
- 变长 arena：平均字节预算 + slot0 生命周期 + 全 arena 压实 + 溢出 fail-closed。

**缺口**：校准的泛化性（换模型/换负载要重新校准）；与 vLLM 调度器的页大小约束交互；单序列/无前缀缓存限制。
**推荐度**：★★（P2 的方法章节素材）。

### R10 ★★ 测量方法论：共享 NPU 集群上可复核的 LLM 推理测量

**RQ**：在会被别人抢占、噪声 10–17% 的共享集群上，怎样做出可复核的对照实验？

**可写的结论**：两轮反转、同卡配对、每轮最慢 rank、profiler 干扰单独换算、纯通信微基准与 in-situ 对照、把"不能说明什么"写进口径、保留离群轮次。文中已经出现"同一结论在 4 个 run pair 中复现、方向在保守配对下仍成立"这样的写法，可直接作为 artifact/evaluation 方法贡献。
**推荐度**：★★（加分项，不单独成文；若投 workshop/artifact 可单独写）。

---

## 3. 论文里"可以说什么 / 不能说什么"（红线表）

> 这是本项目最容易被审稿人打的地方：仓库里很多数字**本身是对的，但一说大就错**。写作时按下表逐条检查。

| # | 可以说（有受控证据） | 不能说（会被打） | 备注 |
| --- | --- | --- | --- |
| 1 | "CP=2 相对 CP=1 在本实验条件下 prefill 加速 2.05–2.41×" | "CP 能把长上下文推理加速 2×" | decode 反而慢 12.7–26.3%；整请求收益取决于输出长度 |
| 2 | "prefill ring 的暴露时间 97–99% 是链路时间（18.5 GB/s 量级）" | "通信是 CP 的主要瓶颈" | decode 的暴露只有 27–37% 是通信，其余是等待/调度 |
| 3 | "FP16 KV 使 ring 载荷与时间减半，TTFT −10.8%/−4.7%" | "KV 精度减半就能让推理快一倍" | 只在 prefill；decode 不变 |
| 4 | "ring 重叠把暴露从 51.87 ms 压到 0.01 ms，TTFT −7.68%" | "通信完全被隐藏" | 8K 时约 85–90% 被隐藏，剩余是 host/到达差；4B/1K 只有 −2.6% |
| 5 | "decode 全量 KV 复制的收益上界是 −11.3%/−18.9%（由 CP=1 对照换算）" | "我们实现了 decode 加速 18.9%" | **未实现**，只能写 estimate，且要标注两个口径不可相加 |
| 6 | "统计量 FP16 压缩实测 decode +14.4%，方向否决" | "低精度通信总是有害" | 是"Python 层 Cast"有害；原生 kernel 直出 FP16 未测 |
| 7 | "变长 arena 在 0.75 B/elem 预算下 1.33× 容量；全 FP4 map 2.0×" | "PSP-KV 省 50% 显存" | 后者是上游 README 主张，本仓库无对应受控实测；容量≠整进程 HBM |
| 8 | "中心化 E4M3 把 PPL 从 147 修到 +0.52%" | "FP8 KV 无损" | 自由生成仍有重复率问题（0.735 vs 0.352） |
| 9 | "FP4 E2M1 在 Qwen 上质量失败，根因是幅值差与 1 位尾数" | "4-bit KV 不可行" | 只证明这一格式/这一模型；INT4/更好分组未测 |
| 10 | "量化后单请求仍比原生 BF16 慢（E4M3 3.6–5.3%、FP4 5.1–7.2%）" | "我们的压缩 KV 实现了加速" | 加速只在 7.19× 对比自家参考实现时成立 |
| 11 | "原生 kernel 相对参考实现 7.19×（kernel）/13.3×（e2e）" | "比 vLLM/厂商快 7×" | 参考实现是标量正确性实现 |
| 12 | "128K/8192 输出下 FP16 KV 使 decode −9.48%、总耗时 −5.16%" | "FP16 KV 普遍加速" | 16K/多 batch 是负结果；FP32 计算基线 |
| 13 | "1143 个位置 top-1 100% 一致、PPL 差 <0.001%" | "质量无损" | 小样本、贪心、固定长度 |
| 14 | "CP 路径数值精确（对单卡 FP32 logits 误差 3.6e-5/5.9e-3）" | "CP 不改变模型行为" | 只是短序列 token 一致；长序列/任务未验证 |
| 15 | "在 910B3 + HCCS 上测得" | "在昇腾上普遍成立" | 单机 2 卡、单型号；未测 910B4/Atlas 800I A2 等 |
| 16 | "本实现未接入 continuous batching / 每卡复制权重" | "生产可用" | 必须在 limitation 里写 |
| 17 | "CUDA 侧只做了数值对照（108 组，误差 <1e-3）" | "跨平台性能可比" | 无 NVIDIA 性能数据；TMA 路径未接 |

---

## 4. 三篇论文的详细方案

### 4.1 P1（主推，先写 measurement 版）：精度感知的上下文并行——代价结构、精度旋钮与复制式 decode（上界/E1 后升级）

**题目候选**
- measurement 版（**现在就能用**）：*When Does Context Parallelism Pay Off? Cost Structure and Precision-Aware Optimizations on Ascend NPUs*
- system 版（**E1 完成、E2 通过后**）：*Prefill with Context Parallelism, Decode with Replicated KV: Making Long-Context Inference Pay Off on NPUs*
- CN：《上下文并行只适合 Prefill：昇腾 NPU 上长上下文推理的代价结构、精度耦合与复制式 Decode》

**Thesis（一句话）**：CP 是 prefill 加速器；prefill 的代价是纯带宽（可被 **KV 精度**和**重叠**直接换掉），decode 的代价是每层同步（压缩载荷无效，结构上可用**复制 KV** 消除——但在 E1 实测前只能作为设计与上界）。

> **新颖性必须收敛到三点**（否则会被 2411.01783/Star Attention/Ring Attention 打掉）：① **精度 × CP 耦合**——把 KV 精度当作 prefill ring 的通信压缩手段（检索未见直接对应工作，M1；**E2 是这条 claim 的 gate**）；② **四类成本的形态分解**（M2，逐层小 collective 的固定开销量级）；③ **复制式 decode**（零新增通信、复用 ring 已传载荷；E1 前只写设计+上界）。**不写"首个 NPU CP"**（vllm-ascend/MindIE 已有）。

**贡献（4 条，按证据强度排；标注 ★=已有实测 / ◐=设计+上界）**
1. ★ **代价结构分解**：在 910B3/HCCS 上给出 CP 推理的四类成本项（线速字节 / HCCL 固定开销 / 到达差 / host enqueue）及各自的量化（四类不可相加，见 [PAPER_PLAN](PAPER_PLAN.zh-CN.md) §4.2），证明"prefill 带宽型、decode 同步型"这一二分（CP=1/CP=2 受控、纯 HCCL 微基准、组件 profile 三方互证）。
2. ★ **精度作为 CP 通信旋钮（核心新意，需 E2 gate）**：KV 精度 → ring 字节 → TTFT 的线性关系（FP32→FP16：ring 2.04×/1.99×、TTFT −10.8%/−4.7%），并给出 2×2 叠加矩阵（精度 −11.0% + 重叠 −13.2% → 合计 −17.7%），以及"decode 不受益"的边界。**E2（BF16→FP8，带质量阈值）不过，则本条降级为"FP32→FP16 观测"**。
3. ★/◐ **ring 重叠（实测）+ 复制式 decode（设计+上界）**：ring/计算重叠（暴露范围 51.87→0.01 ms，TTFT −7.68%/−2.61%/−1.48%，可恢复部分 ≈2/3）；decode 全量 KV 复制（零新增通信、收益上界 −11.3%/−18.9%、内存公式与并发语义待 E1 实测）。**E1 前不把 Replicated KV 放进标题/贡献主句**。
4. ★ **决策规则与负结果**：何时用 CP、何时不用（估算临界输出 50–109 token）；统计量压缩（+14.4%）/async/AIV 三条"看起来该做但实测无效"的否定结论。

**章节结构（可直接当写作大纲）**
1. Introduction：长上下文推理的两种并行（TP vs CP）；CP 的承诺与我们的发现（prefill 2×，decode 变慢）；"CP 已有工作"一句话引用 + 本文三点差异；贡献列表。
2. Background：vLLM/Attention、ring attention/zigzag、HCCL/HCCS、Ascend AIC/AIV；**Meta 2411.01783 的 pass-KV/pass-Q 必须正面引用**。
3. Measurement methodology：同代码 CP=1/2、两轮反转、最慢 rank、Event≠可加时间、微基准校准。
4. Cost decomposition（核心章节）：四个成本项、prefill vs decode、表+图。
5. Precision-aware transport（核心新意）：ring 字节公式、精度—时间—TTFT 实测、2×2、FP8 扩展（E2）。
6. Structural solution：decode KV 复制（设计、内存公式、上界分析、可行边界）；与 Star/DistAttention/PD 分离的区别。
7. Evaluation：两模型 × 多精度 × 多形状 × CP=1/2/4；消融；与 TP；长上下文；质量/数值。
8. Discussion & limitations：未接入 serving、2 卡、FP32 基线、FP4 等。
9. Related work / Conclusion。

**图表规划（★=已有数据，☆=需补）**
- Fig.1 动机图：CP 的 prefill 收益与 decode 代价随输出长度交叉（★）
- Fig.2 系统/pipeline 图：zigzag 分片 + ring + decode all-gather + 原生 merge（★，需重画）
- Fig.3 成本分解堆叠图（★，来自 11-05 profile）
- Fig.4 ring 重叠时序图 + 暴露时间前后对比（★）
- Fig.5 精度—ring 字节—ring 时间—TTFT 四联线性图（★，FP32/FP16 + FP8 点数☆）
- Fig.6 2×2 矩阵柱状图（★）
- Fig.7 decode KV 复制示意 + 内存/收益 trade-off 曲线（☆，实现后）
- Fig.8 CP=2/CP=1 随输出长度的总时间曲线与临界点（★，实测扫描☆）
- Table.1 实验配置/口径表（★）｜Table.2 主结果（★）｜Table.3 消融（★）｜Table.4 相关工作对比（★，按 LITERATURE §8 的 A7/A9 列）

**评测设计（reviewer 要看的）**
- Workloads：0.6B/4B/7B；2048/8192/32K/128K；输出 2/8/32/512/8192；batch 1/8。
- Baselines：CP=1、CP=2、TP=2（必须补）、CP=2+重叠、CP=2+FP16、CP=2+FP8（☆）、CP=4（☆）。
- Metrics：TTFT、prefill、TPOT/decode、总时延、吞吐（多请求时）、内存、质量（PPL/KL/top-1/LongBench 子集）。
- Ablations：ring 重叠、精度、统计量压缩（负）、async/AIV（负）、CP=4 扩展（☆）。

**venue 与时间**
- 稳妥：CCF-B/C 会议（ICPP/CLUSTER/IPDPS/HPDC/HPCC/ISPA/NPC/ICPADS 档）或 SCI 期刊（TPDS/TACO/JCST/CCF THPC）；中文核心期刊（计算机学报/软件学报/计算机研究与发展）。
- 冲刺：MLSys / ASPLOS / SC——前提是补上"接入 vLLM/continuous batching + 128K + 质量 + TP 基线 + decode 复制实测 + E2 的 BF16/FP8 基线"。
- 注：具体截稿日期以各会议官网为准（本分析不引用未经核实的 deadline）。

**风险与降级路径**：如果补不上生产集成，就定位为"measurement-driven study + prototype optimizations"；如果 CP=4/长上下文机时不够，就把结论限定在 2 卡并明确写出；**如果 E2 显示 FP8 ring 没有质量可用配置，则把 P1 的新颖点收缩为"成本形态 + 复制式 decode"**。

### 4.2 P2（第二篇：负结果/测量体裁）：块粒度、变长、精度可扩展的分页 KV cache

**题目候选**：*Block-Granular Precision-Scalable Paged KV Cache on NPUs: Design, Boundaries, and Why Compression Has Not Paid Off (Yet)* / 《以物理页为精度分配单元的分页 KV 缓存：设计、边界与昇腾实测》

**Thesis**：把 **vLLM 物理 KV 页**作为精度分配与寻址单元（同池内块字节宽度不同、在线压实、分配时冻结精度）是可行的系统设计；但必须在论文里同时回答三个问题——**为什么是块粒度（S1）**、**在无原生低精度 MMA 的 NPU 上精度缩放只能兑现为容量/带宽（S2）**、**精度决策时点受可共享性约束（S3）**；并且要承认**当前没有"质量可用且省容量"的工作点**——这本身就是论文最重要的边界结论。

**贡献**：
1. **设计**：平均字节预算的在线变长 arena（slot-0 生命周期、写时预留、完成块策略、尾块半尺寸回收、全 arena 压实、fail-closed）+ 三张元数据表（codes/offsets/scales）+ 校准冻结的分配时精度 map（2× headroom、量程钳制）。
2. **机制**：完成块精度策略（FP4→E4M3→E5M2，按最差 KV head 相对 RMSE）与"分配时冻结"的时点对比；明确指出 paged 共享/前缀缓存对精度不可变性的要求。
3. **实测边界（必须做成矩阵，不能把三个互斥配置拼成"三角"）**：`config × 容量 × 质量 × 延迟` 矩阵——1.33× 配置（0.75 B/elem）质量未通过；2.0× 配置（全 FP4 map）输出乱码；**质量可用的 centered E4M3 是 2948 块、容量无增益**。主结论写成"**没有质量可用的容量增益**"，并给出为什么（格式、页大小均匀性、决策时点）。
4. **判据与反向证据**：给出"什么条件下压缩 KV 才值得"的判据（显存硬约束/高并发/容量→goodput），并把"未找到端到端正向收益"写成主结论之一。
5. **（必须补）同粒度 baseline**：在同一 paged 后端上实现 per-layer / per-head 混合精度，证明块粒度不可被更粗粒度等价替代；**E11 未完成前，不把"块粒度"写成设计贡献，只写成"设计空间探索"**。

**章节**：Intro（三种收益不独立 + 三个问题 + "没有免费午餐"）/ 背景（PagedAttention、KVTuner/MiKV/PN-Mix/Jet-QSparse、HiFloat）/ 设计 / **config×容量×质量×延迟矩阵** / 延迟与归因 / 讨论与判据 / Related work / Conclusion。

**venue**：ICS/ICPP/CLUSTER（负结果/测量）、ACL-Industry（评测/负结果）、中文 CCF-A/B 期刊；**E12 出正向场景前不列 MLSys/ASPLOS**。

**缺口**：**"质量可用且省容量"的工作点（关键，当前不存在）**；同粒度 baseline（E11）；任务级质量（E6）；"容量→goodput"正向场景（E12）；HiF4 可用性核实（E14）。工作量 4–8 周（负结果版）/ 10–14 周（补强）。

### 4.3 P3（备选）：Cube/Vector 架构上的压缩 KV 注意力 kernel

**题目候选**：*Feeding the Cube: Compressed-KV Attention Kernels on Ascend's Separated Vector/Cube Architecture*

**Thesis**：在 UB 只有 192 KiB、AIC/AIV 1:2 的架构上，压缩 KV 注意力的关键是"用 LUT + UB 分块把解码藏在 Cube 计算下面"，而不是更低的比特数。

**贡献**：位精确 LUT 解码、UB 分块/双 Vector/V 双缓冲/K 预取、融合 streaming attention、阶段级 cycle 归因（PV 区间含 K 预取等"重叠计数"的坑）、7.19×/13.3× 与"仍慢于厂商"的诚实上限。

**venue**：IPDPS/ICPP/CLUSTER、CCF THPC、中文核心；或作为 P1 的 kernel 附录。

**缺口**：硬件计数器、厂商融合算子上限、原生融合 prefill（约 1 月工作量）。**且 MSD/ACL'26 HiFloat 已覆盖相邻空间**，必须在 related work 中划清"存储侧变精度 + 分派"与"算子内反量化优化"的界线。**不着急**。

### 4.4 不推荐现在做：完整 PSP-KV 系统论文（P0）

原因：CUDA 侧没有本仓库性能实测；BTKV/TMA 只是参考布局（`ascend/results/2026-10-23-cross-platform/REPORT.zh-CN.md` 明确"参考 BTKV 内核不消费 TMA 描述符"）；核心"分配时精度预测器"在 Virthub 外部组件中（`conf/virthub.toml` 只是泄漏阈值配置）；且上游 README 的 50% 显存主张在本仓库没有对应受控实测。除非：① 你拥有 Virthub 的设计归属权；② 能拿到 H100/5090 机时补 CUDA 性能；③ 能补质量与 serving 集成。

---

## 5. 需要补的实验（按优先级）

| ID | 实验 | 目的 | 配置/对照 | 指标 | 预估成本 | 对应 |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | decode 全量 KV 复制实现 | 把 R3 从"上界"变成"实测" | CP=2，0.6B/4B，1K/2K/8K，**B=1/8**，输出 8/32；含"两请求共享前缀"与驱逐/复用语义 | decode/total、**每卡峰值内存**、token 一致 | 2–4 人日 + ~2 机时 | P1 核心（system 版 gate） |
| E2 | **BF16/FP8 KV 的 CP ring（P1 核心新意的 gate）** | 决定"精度旋钮"这条 claim 是否存在 | CP=2，BF16 计算，KV ∈ {BF16, FP8-E4M3(centered)}；2K/8K；**transport-only 与 transport+storage 两种语义分开跑** | ring 字节、TTFT、PPL/KL/top-1、**自由生成重复率** | 1 周 | P1 gate + P2 |
| E3 | TP=2 基线（及 CP=2 + TP=2） | 回答"为什么不用 TP" | 同形状、同卡 | TTFT/decode/吞吐 | 3–5 天 | 审稿必问 |
| E4 | CP=4 扩展性 | 证明可扩展 | 4 卡，2K/8K | prefill 加速比、decode 代价 | 3–5 天 | P1 |
| E5 | 32K/128K 端到端 CP | 长上下文是论文主场景 | 4B/128K 或 0.6B/32K，输出 32 | TTFT/total、内存 | 1 周（机时长） | P1 |
| E6 | 任务级质量（P1 system 版/ P2 必做） | 质量章节 | **RULER ≥4 个长度点 + LongBench v2 + GSM8K，多 seed，报均值±CI**；CP vs 单卡；FP16/FP8 | 准确率、KL、PPL | 1 周 | P1/P2 |
| E7 | prefill 加速超线性的归因 | 解释 2.41×>2× | CP=1/2 的 per-component（attention/linear/ring） | 组件时间 | 2–3 天 | P1 §4 |
| E8 | 接入 continuous batching / chunked prefill | 生产相关性 | vLLM serving 或最小调度器 | 吞吐、TTFT、内存 | 2–4 周 | 冲刺档 |
| E9 | 多轮/多卡组统计 | 提升置信度 | 已有配置 + 轮次 4–6、交换卡组 | **95% CI**、方向一致性 | 2–3 天 | 全部 |
| E10 | （可选）NVIDIA 5090/BUPT 集群对照 | 跨硬件泛化 | 小模型、BF16/FP8，Basic/Enhanced 格式 | 数值/延迟 | 1–2 周 | 冲刺档 |
| E11 | **同粒度混合精度 baseline**（P2 必做） | 证明"块粒度"不是随便挑的弱 baseline | 同一 paged 后端实现 per-layer / per-head 混合精度；同字节预算对照块级 | 质量、容量、延迟 | 1–2 周 | P2 |
| E12 | **容量→goodput 的正向场景**（P2 的 A10 解药） | 找到"压缩 KV 真正赢"的负载 | 单/多卡、显存硬约束：128K×32 请求或 max_num_seqs=64；对照 BF16 是否 OOM/抢占 | goodput、P99、抢占、可服务请求数 | 1–2 周 | P2 |
| E13 | **M1 确认性检索**（不是实验） | 发表前确认"精度×CP"未被做过 | 检索 CP+量化通信/低精度 ring/KV 精度 vs 通信量（含全文/DBLP/Google Scholar） | 检索记录 | 0.5 天 | P1 |
| E14 | **平台事实核实**（不是实验） | 回答"为什么 E2M1 不是 HiF4" | 910B3 + CANN 9.0 的 FP8 cast / HiF4 KV 可用性（官方文档/算子列表） | 证据（文档或实测） | 0.5–1 天 | P2 |
| E15 | **decode CP 机制对比**（P1 补强，回应 2411.01783 的 pass-Q） | 证明"复制 KV"在这三种机制里最优或给出适用条件 | CP=2/4：stats all-gather（现状）vs pass-Q（沿环传 query/状态）vs 复制 KV | decode 延迟、通信字节、内存 | 3–5 天 | P1 |

**最小可投集合**
- P1（measurement 版）：E13 + E7 + E9 + E2（gate）。**E2 通过前不写"精度旋钮是核心新意"，也不投 MLSys/ASPLOS/SC**；E2 通过后再加 E1 + E3 + E6 升级。
- P1（system 版）：measurement 版 + E1（复制 KV 实测）+ E3（TP）+ E6（质量）；此时才能把 "Decode with Replicated KV" 写进标题。
- P2（负结果版）：E14 + E11（同粒度 baseline）+ 现有 28 组实验；E12 出正向场景前只按 ICS/ICPP/CLUSTER、ACL-Industry 或中文期刊定位，不列 MLSys/ASPLOS。

---

## 6. 建议路线图

**路线 A（稳妥，6–10 周）——按 gate 顺序推进**
- A1（P1，measurement → system）：第 1 周 E13（M1 检索，gate）+ E7（归因）+ E9（统计）；第 2 周 **E2（BF16/FP8 ring，gate）+ E3（TP）**；第 3–4 周 E1（KV 复制）+ 写作；第 5–6 周 E4/E5/E6；第 7–10 周 内审、投稿。**E2 不过 → 删"精度旋钮"核心新意，按 measurement 短文投 CCF-B/C。**
- A2（P2，负结果版）：第 1–2 周：E14（HiF4/FP8 事实核实）+ config×容量×质量×延迟矩阵；第 3–5 周：E11（同粒度 baseline）+ E6；第 6–8 周：E12（容量→goodput）；第 9–10 周：成文投稿（ICS/ICPP/CLUSTER、ACL-Industry 或中文期刊）。
- **建议**：先做 E13/E14（各 0.5–1 天，不占机时），然后按 **E2（gate）→ E1 → E3/E7/E9 → E5/E6** 顺序推进 P1；**没有 E2 通过，不要同时开 P2 长文**（P2 只在 E2 失败或 E12 出正向场景时升级）。

**路线 B（冲刺，14–18 周）**：P1 system 版 = A1 + E1 实测 + E8（生产集成）+ 128K 全模型 CP；或 P2 + E12 的 serving 级实验。目标 MLSys/ASPLOS/SC；风险是集成工作量与机时。**E1/E2 未完成前不要按冲刺档准备。**

**立即可以做的三件事（不占机时）**
1. 把 P1 的 Introduction + 贡献 + 图 1/图 3 写出来（数据都有）；同时按 [LITERATURE](LITERATURE.zh-CN.md) §11 把 6 篇"必引"放进 related work 骨架。
2. 用 [EVIDENCE](EVIDENCE.zh-CN.md) 的红线表做一次"数字体检"，把不能说的主张从草稿里删掉。
3. 定 E1 的实现方案（在 `ascend/context_parallel_profile/experiment.py` 里按全局位置分配全量 KV，ring 接收直接落位，decode 走 `world==1` 分支）；同时核实 E14（HiF4/FP8）与 E13（M1）。

---

## 7. 需要你确认的五件事（会改变推荐）

1. **目标 venue 档位与时间窗口**：是冲 CCF-A/国际顶会（需要 E8+E6+128K 或 E12 的 serving 级实验），还是先发 CCF-B/C 会议或中文核心期刊（现有材料 + 最小可投集合即可）？
2. **PSP-KV 的 IP 归属**：你是 Virthub 侧作者（可以做 P0 的完整系统论文），还是只是使用/迁移方（P0 放弃，专注 P1/P2）？
3. **机时**：worker03 的 4/7 卡能独占多久？有没有 5090/BUPT 集群可用于跨硬件对照（E10）？128K CP 实验一次约数小时，需要整段空闲。
4. **平台事实**：910B3 + CANN 9.0 上，FP8 cast / HiF4 对 KV 是否可用？（决定 P2 里"为什么用 E2M1 而不是 HiF4"怎么回答；仓库报告只写了"本实现未使用硬件 FP8 cast"，没有断言硬件不支持。）
5. **你更看重"快"还是"新"**：P1 数据最硬、故事最完整，但 CP 已有强文献；P2 新颖性更高，但必须补"端到端正向收益"或接受"机制/负结果"体裁。两条路的最短可投时间都在 6–10 周。

---

## 8. 如果只能先做一件事

**用 2–3 天做三件"不占机时"的事，再决定主攻方向**：
1. E13（M1 确认性检索）：如果"精度×CP"确实没人做过，P1 的新颖性成立；否则 P1 只能按"成本形态 + 负结果"定位。
2. E14（平台事实核实）+ E2 实验协议预注册：HiF4/FP8 的可用性决定 P2 的格式叙事；E2 的质量阈值（PPL、重复率）必须**在跑之前**写死，否则会被问"事后编约束"。
3. 把 [EVIDENCE](EVIDENCE.zh-CN.md) 的"最硬 3 组 / 最脆弱 3 组"抄进论文草稿的 claims 表——先保证不说错，再追求说得多。

> **推荐执行顺序（reviewer 版）**：E13/E14（0.5–1 天）→ **E2（1 周，gate）** → E1（2–4 人日）→ E3/E7/E9 → E5/E6 → 再决定 system vs measurement。若 E2 失败或 E1 延期：P1 降为 CCF-B 测量论文，P2 做负结果论文，不投顶会；不要同时开两篇。

> 附：三份支撑材料 —— [EVIDENCE](EVIDENCE.zh-CN.md)（证据与口径）、[IMPLEMENTATION](IMPLEMENTATION.zh-CN.md)（机制到方法的映射）、[LITERATURE](LITERATURE.zh-CN.md)（新颖性定位与审稿人攻击面）；主推方案的完整写作骨架与审稿人 Q&A 见 [PAPER_PLAN](PAPER_PLAN.zh-CN.md)。

---

## 9. 本版修订说明（对抗性审稿后的修正）

本版经过一轮"假设审稿人会拒稿"的对抗性审查，以下 8 处已修正：

1. **P2 从"并列主推"降级**为"第二篇：负结果/测量体裁"——因为它目前**没有质量可用且省容量**的工作点（1.33× 与 2.0× 配置质量均未通过；质量可用的 centered E4M3 容量无增益），且 E11/E12 未做。
2. **P1 的核心新意加 gate**：E2（BF16→FP8 ring，预注册质量阈值）不过，就删掉"精度旋钮"这条核心新意；E2 前只写 FP32→FP16 的观测。
3. **标题不再承诺未实现系统**：E1 完成前不用 "Decode with Replicated KV" 标题，复制式 decode 只写 design + upper bound；E1 实测后才升级为 system 版。
4. **ring 公式补 ×layers、精度倍率改为 2.04×/1.99×**（纯通信微基准才是 1.96×），并给出 0.6B/b8/28 层的字节复算（1,879,048,192 B 与实测一致）。
5. **decode 四类成本表改为"不可相加"**，明确 per-call 口径、分母（in-situ 0.577/0.419 ms/层）与"净墙钟代价由 CP=1↔CP=2 差值给出"。
6. **ring 重叠数字补口径**：Event 范围减 51.86 ms 但 TTFT 只降 34.9 ms（≈2/3 在关键路径），不再写"完全盖住"。
7. **最小可投集合加 E6（质量）与 E2（gate）**；主表输出限制在 2/8/32，512/8192 移到 limitation；新增 95% CI（E9）。
8. **新增 venue 决策表（§0.2）**，消除"定位与 venue 自相矛盾"；新增 Q15（复制 KV 的并发语义）、Q16（质量约束下的精度决策/Pareto 表）。

# Ascend 910B3 推理时的器件时间占比（CP=2 实测）

日期：2026-11-06。设备：worker03，8× Ascend 910B3（HCCS），容器 CANN 9.0.0 / 驱动 25.3.rc1。
模型：Qwen3-0.6B，CP=2（物理卡 4、7），input 2048 / batch 8 / FP16 KV / 严格 FP32 计算。
方法：Ascend/CANN Profiler（`torch_npu.profiler`，NPU-only、Level1），两 rank 同时采集；
一次 profile "prefill + 0 个 decode step"（outputs=1），一次 profile "prefill + 16 个 decode step"（outputs=17），
用两次相减得到 decode 每步的器件时间。原始输出：`raw/npuprof-out1/`、`raw/npuprof-out17/`；复算脚本 `analyze_hardware.py`；
机器可读结果 `hardware-metrics.json`。

> 口径说明：这里统计的是**设备侧 kernel 在器件上的忙碌时间**（AI Cube / AI Vector / AI CPU / HCCL 引擎），
> 不是 host 侧 Event 的墙钟。多个器件可并行，所以各项占比之和可能略超 100%。
> `Free` 是设备时间轴上空转的时间，包含"等 host 下发任务"和"等对端 rank 到达"。

---

## 0. 结论速览

1. **prefill 是计算密集型、且以 Vector 为主**：设备时间 460 ms 中，
   Computing 401.7 ms（**87.3%**）、HCCL 通信 51.5 ms（**11.2%**）、设备空转 7.0 ms（1.5%）。
   计算里 **AI Vector 210.9 ms（45.8%）> AI Cube 158.6 ms（34.5%）> MIX_AIV 32.1 ms（7.0%）**。
   严格 FP32 的 prefill attention 有大量 Mul/Exp/Sub/MaskedFill 逐元素算子，softmax/mask 比矩阵乘更占设备时间。
2. **decode 不是计算密集型**：每步（未开 profiler 的同会话参考 57.9 ms）中，
   器件忙碌计算约 **25.2 ms（43.5%）**、HCCL 引擎约 **3.3 ms（5.8%）**、设备空转/等待约 **29.4 ms（50.7%）**。
   计算里融合的 Cube+Vector attention kernel（MIX_AIC）占 15.3 ms（步骤的 26.5%）、AI Cube 线性层 3.8 ms（6.5%）、
   AI Vector 5.5 ms（9.5%）。
3. **通信器件本身占用不高，但它的"等待"很大**：decode 的 all-gather 在 HCCL 引擎上每步只忙 3.3 ms
   （每次约 0.115 ms），而软件 Event 观测到的每层 all-gather 范围是 0.52 ms —— 其中约 **0.4 ms/层、
   合计约 11.3 ms/步（~20% 的 decode 步）是等对端到达的设备空转**；其余空转是 host 逐 kernel 下发间隙。
4. **prefill 的 ring 不同**：HCCL 引擎 51.5 ms ≈ 软件 Event 的 51.0 ms，说明 prefill ring 是**实打实的通信器件忙碌时间**
   （与之前"ring 是带宽型"的结论一致），它被重叠掩盖的余量取决于本地 attention 计算能否盖住这 51.5 ms。
5. **优化含义**：
   - prefill 的主战场不是通信，而是 **Vector 算子（FP32 softmax/mask/online update）** 与 Cube 利用率；
     native fused prefill 同时能减少 Vector 小算子和 ring 暴露。
   - decode 的主战场是 **设备空转（约 50%）**：一半来自每层跨卡同步等待，一半来自 host 下发小算子；
     对应解法是"消除每层同步（全量 KV 复制/PD）"和"图执行/减少 kernel 数"，而不是继续压通信字节。
   - AI CPU 只在 prefill ring 的 P2P 启动上出现（28 次共 16.9 ms），decode 基本为 0；它不是主瓶颈。

---

## 1. prefill 的器件时间占比（设备时间轴 460.1 ms）

| 器件/类别 | 忙碌时间 | 占 Stage | 主要算子 | 说明 |
| --- | ---: | ---: | --- | --- |
| **AI Vector**（AI_VECTOR_CORE） | 210.9 ms | **45.8%** | Mul 53.5、MaskedFill 34.3、Exp 29.1、Sub 25.1、Transpose 14.3、Add 12.1、Greater 5.7、Slice 5.3 | FP32 softmax/因果 mask/online update 的逐元素算子占大头 |
| **AI Cube**（AI_CORE） | 158.6 ms | **34.5%** | MatMulV2 102.3（197 次，QKV/O/MLP/LM head）、BatchMatMulV2 56.4（336 次，attention 的 QK/PV bmm） | 矩阵乘只占 1/3 |
| **MIX_AIV**（Cube+Vector 混合） | 32.1 ms | 7.0% | ReduceSum 15.4、ReduceMax 12.5、ReduceMean 4.0 | norm 与在线统计类融合算子 |
| **AI CPU** | 16.9 ms | 3.7% | batch_send_recvAicpuKernel 28 次 | prefill ring 的 P2P 启动任务（与通信引擎并行） |
| **HCCL 通信引擎**（COMMUNICATION） | 51.5 ms | **11.2%** | 28 次 batch_send_recv（每层一次）+ 4 次小 collective | 与软件 Event 的 51.0 ms 吻合 → 真正的通信忙碌时间 |
| **设备空转（Free）** | 7.0 ms | 1.5% | — | prefill 期间 host 基本跟得上，气泡很小 |

校验：`Computing 401.7 + Communication 51.5 + Free 7.0 = 460.2 ms`（= Stage）；
engine 忙碌时间相加 470 ms 略大于 Stage，因为 AI CPU / 混合算子可与其它引擎并行，不能重复相加。

**怎么读**：严格 FP32 下，prefill 的 attention 用 Torch tiled BMM + online softmax 实现，
QK/PV 矩阵乘只有 56.4 ms，而围绕它的 Mul/Exp/Sub/MaskedFill 等逐元素算子合计约 150 ms+。
这解释了为什么 4B/8192、严格 FP32 计算的 prefill 能到约 14.9 s —— 不是 Cube 不够，而是 Vector 侧小算子太多。
通信（51.5 ms）只排第四，但它是"整段暴露"的，所以仍然值得用重叠盖掉。

## 2. decode 的器件时间占比（每步，profiled 61.6 ms → 归一到非 profiler 57.9 ms）

profiler 对 decode 有约 3.7 ms/步的开销（同会话非 profiler decode 步长 57.9 ms，profiled 61.6 ms），
下表把这份开销从 Free 中扣除后再算占比（不做这一步会把空转高估到 54%）：

| 器件/类别 | 每步时间 | 占步长 | 主要算子 | 说明 |
| --- | ---: | ---: | --- | --- |
| **MIX_AIC**（融合 Cube+Vector attention） | **15.3 ms** | **26.5%** | `PspkvFp32CubeAttention` 28 次/步，每次约 0.55 ms（profiled） | decode 单个最大器件时间项 |
| **AI Vector** | 5.5 ms | 9.5% | Mul 2.2、Pows 0.9、Add 0.5、MergeF32CubeSplits 0.7、Slice 0.3… | Cast/softmax 合并/逐元素 |
| **AI Cube**（线性层） | 3.8 ms | 6.5% | MatMulV2 197 次/步（QKV/O/MLP/LM head） | 小 batch 下权重读取主导，每次约 0.019 ms |
| **MIX_AIV** | 0.6 ms | 1.0% | ReduceMean（RMSNorm 等） | — |
| **AI CPU** | ≈0 ms | 0% | — | decode 无 P2P 启动（all-gather 走 HCCL 引擎） |
| **HCCL 通信引擎** | **3.3 ms** | **5.8%** | 28 次 all-gather + 1 次 broadcast/步；每次约 0.115 ms | 与纯 HCCL 微基准的 0.110 ms/call 吻合 |
| **设备空转/等待（Free，归一后）** | **29.4 ms** | **50.7%** | — | ≈11.3 ms 是等对端到达（每层约 0.4 ms），其余约 18 ms 是 host 逐 kernel 下发间隙 |
| 合计 | 57.9 ms | 100% | | 计算 43.5% + 通信器件 5.8% + 空转 50.7% |

**空转的拆分依据**：
- 软件 Event 里 decode all-gather 的平均暴露是 **0.52 ms/层**；同一层 HCCL 引擎实际忙碌只有 **0.115 ms**，
  差出的 ~0.4 ms/层 × 28 层 ≈ **11.3 ms/步**是"先算完的 rank 等另一张卡"的设备空转（到达差/同步）。
- decode 每步约有 **1,547 个 kernel**（`kernel_details` 统计），按每个 kernel host 下发 5–10 µs 估算，
  约 8–15 ms/步是 host 下发能力上限；加上 Python/框架开销，与剩下的 ~18 ms 空转吻合。
  这也解释了为什么 decode 的 CPU+NPU 全量 profiler 会让空转从 29 ms 涨到 ~50 ms/步（host 更慢，设备更闲）。

## 3. 与软件组件口径的交叉对照（2026-11-05 profile）

设备时间占比回答"器件在忙什么"，软件组件回答"哪个阶段在花时间"；两者要分开看：

| 阶段 | 软件 Event 口径（11-05 profile，0.6B FP16） | 设备器件口径（本报告） |
| --- | --- | --- |
| prefill | attention 48.6%、MLP 15.3%、**ring 11.3%**、QKV 6.0%、norm 3.8%、其余 ~15% | Vector 45.8%、Cube 34.5%、**HCCL 11.2%**、AI CPU 3.7%、空转 1.5% |
| decode | **all-gather 32.1%**、attention 23.2%、norm 21.4%、QKV 7.8%、MLP 7.0%、merge 0.7%、其余 | **HCCL 引擎只 5.8%**、attention+线性+norm 共 43.5%、**空转 50.7%** |

关键差异：**软件口径的"通信 32.1%"是等待墙钟，不是通信器件忙 32%**。器件上 HCCL 每步只忙 3.3 ms；
多出来的约 11.3 ms/步是设备空转在等对端。这个区别决定了优化手段：压缩通信字节只减少 3.3 ms 里的那部分，
要拿回 11.3 ms 必须消除每层同步（全量 KV 复制/PD），要拿回 ~18 ms 的 host 间隙必须靠图执行/减少 kernel 数。

## 4. 测量方法与误差

- 采集：`torch_npu.profiler`（NPU-only、`ProfilerLevel.Level1`、`tensorboard_trace_handler`），
  两个 rank 都开 profiler；prefill 和 decode 在同一进程内连续执行，用"outputs=1 / outputs=17 相减"分离 decode。
- 校验：prefill Stage 460.1 ms vs 软件 TTFT 456.6 ms（+0.8%）；16 步 profile Stage 1445.8 ms vs 请求 1443.2 ms（+0.2%）。
- 误差：decode 的 profiler 开销约 3.7 ms/步（61.6→57.9 ms），按同会话非 profiler 步长归一；
  `Free` 含真实等待与我方 profiler 开销，两者已在表 2 中分开估算。
- 未包含：HBM 带宽/utilization（需要 `aic_metrics=MemoryAccess` 的 Level2 采集）、host CPU 核占用；
  这些不影响本报告的器件时间占比结论，但会影响"HBM 是否饱和"的判断，后续可补。
- 采样窗口是 0.6B/2K/b8/CP=2/FP16 KV 的一次请求，不代表 4B、长上下文或 FP32 KV 的绝对数字；
  但器件结构（prefill Vector 主导、decode 空转大）与 11-05 的组件 profile 一致。

## 5. 产物

| 内容 | 路径 |
| --- | --- |
| 原始 profiler 输出（rank0，含 op_statistic/kernel_details/step_trace_time/communication.json） | `raw/npuprof-out1/ascend-profile/rank0/ASCEND_PROFILER_OUTPUT/`、`raw/npuprof-out17/...` |
| 复算脚本（生成下表与 hardware-metrics.json） | `analyze_hardware.py` |
| 机器可读结果 | `hardware-metrics.json` |
| 软件组件 profile（对照） | [`../2026-11-05-cp-profile/REPORT.zh-CN.md`](../2026-11-05-cp-profile/REPORT.zh-CN.md) |
| 采集补丁（`--ascend-profile` 等开关） | `ascend/context_parallel_overlap/experiment.py` |

---

## 6. 补充：多 batch（一个 batch 内多个请求）下的器件占比与空转

第 1–2 节是 batch=8 的结果。为回答"一个 batch 里放更多请求，能不能在某个请求 all-gather 时让其它请求继续算、从而降低空转"，
补充了 batch=1 / 8 / 32 三组（0.6B、输入 2048、CP=2、FP16 KV；同一份代码；batch 内是 8/32 条独立请求，
本实验用相同 prompt 复制，kernel 形状与同长度多请求等价）。方法相同：profile outputs=1 与 outputs=17 相减，
另跑不开 profiler 的 control 得到真实 decode 步长。

### 6.1 prefill 的器件占比随 batch 变化

| batch | Stage | Computing | HCCL 通信 | 设备空转 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 197.9 ms | 79.4（40.1%） | 103.7（**52.4%**） | 14.6（7.4%） |
| 8 | 460.1 ms | 401.7（87.3%） | 51.5（11.2%） | 7.0（1.5%） |
| 32 | 2116.9 ms | 1870.0（88.3%） | 231.8（10.9%） | 15.2（0.7%） |

- batch=1 的 prefill 是**延迟受限**：ring 每层只有 4 MiB 载荷，但 28 次 P2P 共 85.2 ms（约 3.0 ms/次），
  纯线速只需约 6 ms → 大部分是每次 P2P 的固定延迟与两 rank 的 host 到达差。
- batch≥8 后 prefill 变成**计算受限**（87–88%），通信占比稳定在 11% 左右；batch 32 的相对占比与 batch 8 接近，
  但绝对时间增长（batch 32 的 prefill 2100 ms，per-request 66 ms；batch 8 为 57.5 ms/请求，更大 batch 反而略差，
  说明 prefill 在 batch 32 下并行度/带宽已接近拐点）。

### 6.2 decode 每步的器件占比随 batch 变化（关键结果）

| batch | decode 步长 | 器件计算 | HCCL 引擎 | 设备空转/等待 | 计算占比 | 每请求步长 | 每步吞吐 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55.0 ms | 9.7 ms | 45.2 ms | ≈0 | **17.6%** | 55.03 ms | 18.2 请求/s |
| 8 | 57.5 ms | 25.2 ms | 3.3 ms | 29.0 ms | **43.8%** | 7.19 ms | 139 请求/s |
| 32 | 75.6 ms | 71.7 ms | 3.8 ms | ≈0 | **95.0%** | **2.36 ms** | **423 请求/s** |

计算内部的器件拆分（每步，ms）：

| batch | MIX_AIC（attention） | AI_CORE（线性层） | AI Vector | MIX_AIV |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.55 | 3.67 | 2.97 | 0.47 |
| 8 | 15.33 | 3.76 | 5.51 | 0.57 |
| 32 | **59.79** | **3.44** | 7.40 | 1.12 |

读法：

1. **batch 从 1 加到 32，decode 步长只从 55.0 涨到 75.6 ms（+37%），而工作量涨了 32 倍**。
   原因是小 batch 下每步的固定成本（28 次跨卡同步 + ~1,500 个 kernel 的 host 下发）与 batch 大小无关；
   这些固定成本在 batch=1 时把设备时间占满（HCCL 任务里等对端，45.2 ms/步），在 batch=32 时被计算摊薄到几乎为零。
2. **batch=32 时 decode 已经变成"计算受限"（95.0%）**：attention kernel 随 batch 近似线性增长（2.55→59.79 ms），
   而线性层的 AI Cube 时间几乎不变（3.67→3.44 ms，权重读取受限），因此大 batch 下 dense 层被完全摊薄，
   attention 成为 main cost。这解释了"多请求"确实能降低空转，但机制是**固定同步/调度成本被计算摊薄**。
3. **不是"一个请求 gather、另一个请求计算"**：当前实现每层只有**一次涵盖整个 batch 的 all-gather**
   （`statistics [B,H,144]`），不存在 per-request 的 collective；所以请求之间没有互相填充空转。
   batch=8 的空转 29 ms 中，约 11 ms 是等对端、其余是 host 下发；到 batch=32 时，每层计算长到
   ~2.56 ms，host 有足够时间把所有卡送到同一层，等待/空转就消失了。
4. 如果要在**小 batch**下也拿到这种填充，需要真正的请求级并发：micro-batch/layer 流水（把 batch 拆成两个
   micro-batch，用独立 stream 让 A 的 all-gather 与 B 的计算重叠）或连续批处理（请求处于 prefill/decode 不同阶段）。
   但拆分会把每层的 collective 次数翻倍（每次仍有 ~0.1–1.2 ms 固定成本），按本报告数据预估净收益很小甚至为负；
   **更划算的做法是提高 batch，直到 decode 变成计算受限**。
5. prefill 的结论相反：batch=1 时 comm 占 52.4%（P2P 固定延迟主导），batch≥8 后稳定在 11%；
   所以"多请求"对 prefill 的通信占比改善主要发生在 batch 很小时。

### 6.3 口径说明与限制

- 三组都是同一份 `context_parallel_overlap` 代码、同一对卡（4/7）、同一形状（input 2048、outputs 32、FP16 KV）；
  batch 内是相同 prompt 复制，kernel 形状与同长度的多请求等价，但不同于真实 vLLM continuous batching
  （没有请求级调度、prefix cache、变长 padding）。
- batch=1 的 profiler 开销约 7.8 ms/步（55.0→62.8），batch=8 约 3.7 ms/步，batch=32 约 0.2 ms/步；
  表中已按"先扣 Free、不够再扣 Communication"归一（batch=1 的 profiler 开销主要落在 HCCL 等待里，
  这也是为什么它的 Communication 是 45.2 ms 而不是 52 ms）。
- 设备时间轴里"Communication"与"Free"的归属会随 host 调度变化（batch=1 等待落在 HCCL 任务内，batch=8 落在 Free）；
  跨 batch 比较时应看 **计算 vs 非计算** 的总量（17.6% vs 43.8% vs 95.0%），不要只看 comm/free 的拆分。
- batch=32 的 KV 约 3.8 GB/rank（0.6B、2K、CP=2），仍在 64 GB HBM 内；更大 batch 需重新评估显存和 prefill 效率。
- 原始数据：`raw/batch1-*`、`raw/batch32-*`、`raw/npuprof-*`；复算脚本 `analyze_batch.py`；结果 `batch-metrics.json`。

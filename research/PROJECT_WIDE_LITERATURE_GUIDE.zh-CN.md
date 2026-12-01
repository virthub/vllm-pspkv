# PSP-KV 全项目论文定位与文献讲解提纲

日期：2026-11-06。范围：NVIDIA/CUDA PSP-KV、vLLM/Virthub集成、Ascend实现与实验。本文扩展上一份Ascend侧复核；不把NVIDIA部分排除在论文之外。以下以源码中的实际调用为准，未重跑GPU/NPU实验。

## 1. 可以怎样介绍整个项目

> 我们研究精度可扩展的分页KV缓存。系统需要回答四个问题：哪些KV需要较高精度、不同精度的页如何存放、attention怎样直接读取这些页，以及这些选择在不同硬件上何时能带来真实收益。NVIDIA和Ascend是这一设计的两个实现与验证平台。

这是项目的研究对象陈述，不等于已经证明了全部创新或跨平台性能收益。

KV体积可近似写为：

`M_KV = 2 × 层数 × KV头数 × head_dim × 缓存token总数 × 平均每元素字节`。

2表示K和V。在GQA中应使用KV头数，而不是query头数。实际内存还包含scale、偏移、精度表、对齐、空闲页、残差及工作区。

例如仅为说明：32层、8个KV头、head_dim128、8192缓存token、BF16时，单序列K/V有效数据为1 GiB；FP8为512 MiB，FP4为256 MiB，均未计附加状态。它不是本项目实测配置或性能结果。

### 四层关系

```mermaid
flowchart TD
  A[质量与任务约束] --> B[精度策略：页/层/头/通道及K/V]
  B --> C[存储：页表、格式、字节偏移、尺度与生命周期]
  C --> D[执行：解码、布局、attention融合与硬件流水]
  D --> E[服务：显存、TTFT、TPOT、并发与有效吞吐]
  E --> B
```

“能编码”不等于“有质量”；“payload更小”不等于“进程显存更少”；“单算子更快”不等于“服务吞吐更高”。

## 2. NVIDIA源码复核：哪些东西已经在代码中

本轮发现旧格式文档与当前源码不一致，因此不能直接沿用旧研究审计对CUDA的全部描述。

| 机制 | 本轮源码依据 | 可写内容 | 尚不能据此断言 |
| --- | --- | --- | --- |
| 两轴精度 | `psp_kv_attn.py`、`quantization_utils.cuh` | query/output精度与每页KV精度分开 | 所有组合都质量合格、硬件执行效率相同 |
| 逐块格式与变长偏移 | `psp_kv_wrapper.cu`、`psp_kv_virthub.py` | `precision_table`配合`block_offsets`；CUDA wrapper要求uint8缓冲 | 完整服务分配器已兑现压缩率 |
| 紧凑FP8/FP4读写 | `common/quantize_and_scatter_kernel.cu`及`psp_packed_quantize/dequant` | 根据精度计算块字节数，FP4两个元素打包一字节 | 当前CUDA只能使用固定16-bit容器——这一旧说法与新路径不符 |
| Basic | `psp_kv_attn.py`中format0分支 | 先反量化到staging，再调用uniform consumer | staging代价已经很低 |
| Enhanced | `enhanced/paged_attention_enhanced.cu` | 在attention内按块读取并解码，K/V布局不同 | 它已是充分warp协作/Tensor Core优化的高性能kernel |
| BT-KV | `btkv/paged_attention_btkv.cu`、wrapper约345行 | 布局接口与reference实现存在 | TMA高性能路径已生效：wrapper明确说明当前reference不消费描述符 |
| 元数据批量更新 | `gpu_model_runner.py::initialize_psp_kv_tables/_sync_dirty_blocks` | 预分配、pinned host staging、dirty blocks分批刷新 | 可以忽略更新开销、所有图重放场景都已验证 |
| 策略/数值语义适配 | `psp_kv_virthub.py` | 明确区分Virthub策略层级与kernel基础格式 | FP8Residual残差已经参与计算，或Pruned等价于实际head剪枝 |

### 重要的接口边界

`VirthubPrecisionLevel`的四级是策略类别；kernel的`PspKvBasePrecision`四级是数值编码。这不是同一张表：

- 策略中的`Fp8Residual`目前映射为基础FP8；文件说明残差页尚未由kernel消费。
- 策略中的`Pruned`目前映射到FP4代理，不是实际执行head pruning。
- `gpu_model_runner.py::_update_tma_descriptor_host`仍是placeholder。
- `initialize_psp_kv_tables`的静态表与backend要求的字节偏移，需要进一步追踪完整分配/connector链路；仅有接口和kernel不能证明服务闭环。

因此，论文可以描述“统一策略/存储/执行接口及已有实现”，但残差修正、剪枝、TMA加速须分别提供代码路径和实验。

## 3. 文献按问题排列，而不是按名字排列

| 要回答的问题 | 优先阅读 | 阅读时抓住的一句话 |
| --- | --- | --- |
| KV为何要分页？ | [PagedAttention](https://arxiv.org/abs/2309.06180) | 分页解决动态分配与共享，不自动减少每元素位宽 |
| 低比特怎样不损伤质量？ | [KIVI](https://arxiv.org/html/2402.02750v2)、[KVQuant](https://arxiv.org/html/2401.18079v6) | 量化轴、RoPE、异常值和附加状态决定结果 |
| 哪些位置值得保留更多精度？ | [MiKV](https://arxiv.org/html/2402.18096v1)、[KVTuner](https://arxiv.org/html/2502.04420v5) | token重要性与层级灵敏度是不同分配轴 |
| 混合精度怎样形成可执行页？ | [Kitty](https://arxiv.org/html/2511.18643v1)、[Minima-KV](https://arxiv.org/html/2608.23834v1) | 页内通道混合与页间格式混合都已有研究 |
| 误差还可以如何补偿？ | [GEAR](https://arxiv.org/html/2403.05527v3) | 量化残差修正不同于保留近期原始KV |
| GPU上为什么更少bit也会更慢？ | [QServe](https://arxiv.org/html/2405.04532v3) | 解包、转换和尺度处理可能耗尽普通计算单元 |
| 长上下文如何多卡分摊？ | [Ring Attention](https://arxiv.org/html/2310.01889v4)、[推理CP](https://arxiv.org/html/2411.01783v3) | 通信对象与新旧上下文比例相关 |
| 如何用近似减少prefill工作？ | [Star Attention](https://arxiv.org/html/2411.17116v3) | 其上下文编码包含近似，须与精确CP区分 |
| 低精度通信与重叠能组合吗？ | [FastUSP](https://arxiv.org/html/2602.10940v1) | 扩散推理已有组合先例，不能直接外推到自回归质量 |
| NPU有哪些额外限制？ | [HiFloat](https://aclanthology.org/2026.acl-industry.57/)、[MSD](https://arxiv.org/abs/2605.13915) | 数值格式适配与分离计算单元的数据路径要同时考虑 |

Kitty、Minima-KV、FastUSP、MSD在本文按所核查预印本讨论，不因arXiv页面存在便推定已正式发表或所有性能结果可靠。

## 4. 向别人讲论文时，几个概念必须区分

### 4.1 层级混合、页级混合、通道级混合

- 层级：第3层K8V4，第4层K4V2。KVTuner主要讨论这种分配。
- 页级：同一层，第0页FP8、第1页FP4。与本项目逐块表直接相关。
- 通道级：同一页，大多数通道2-bit、少数通道4-bit。Kitty主要处理这种混合。

这些是不同维度，可以组合。更细粒度通常增加元数据、分支和实现成本，不能简单说粒度更细就更优。

### 4.2 三种常被混称的“残差”

| 叫法 | 实际内容 | 不能混淆的点 |
| --- | --- | --- |
| KIVI的residual cache | 尚未进入完整量化组的原始KV尾部 | 不是对历史量化误差逐项补偿 |
| 本项目BF16 tail128 | 额外保存近期原始KV窗口 | 不是全历史的高精度shadow |
| GEAR误差补偿 | 原值减量化重建后的误差，再用低秩/稀疏表示补救 | 需要明确补偿数据如何存储、寻址和参与计算 |

“FP8+residual”只有在说明残差具体是什么后，才是可评估的设计。

### 4.3 数值格式与计算单元

FP8字节被存入显存，不意味着attention正在用原生FP8 Tensor Core做乘法。可能先解码成FP16/BF16/FP32，再执行普通指令或矩阵计算。

同样，内核接收TMA描述符不意味着实际发出了TMA数据搬运指令。当前BT-KV reference便是例子。

### 4.4 多种softmax输出不能随意平均

假设两个分片的未归一化权重总和为9和1，其局部归一化输出是2和10，则全局输出是：

`(9×2 + 1×10)/(9+1)=2.8`，而非`(2+10)/2=6`。

实际kernel还需用最大值/log-sum-exp防溢出。混合格式分池attention和分布式attention都依赖这一类合并，合并公式本身不是本项目的原创贡献。

## 5. 放回整个项目，哪些贡献最值得争取

### 方向A：精度可扩展分页KV的系统设计

建议题目：*PSP-KV: Precision-Scalable Paged KV Caching for LLM Serving*。

需要论证：在给定质量约束下，策略、变长存储与attention执行共同设计，比固定FP8/FP4、层级混合、分格式pool等方案更有效。

可以将NVIDIA作为主要性能平台，Ascend作为第二平台验证。如果NVIDIA性能没有实测，不能用Ascend结果替代；反过来，Ascend上的失败也不否定GPU上的可能收益。

最关键的差异实验：固定相同codec和精度分配，仅改变存储/执行组织；然后固定相同存储/执行组织，仅改变精度策略。否则无法知道收益来自算法、布局，还是换了一个kernel。

### 方向B：存储格式与硬件执行的协同

用Basic“先解码”、Enhanced“融合读取”、BT-KV“目标硬件布局”做设计梯度有解释力，但三者目前不是三个都优化成熟的实现。

研究问题：何时提前解码的复用收益超过额外显存流量？何时融合读取更好？位宽、GQA复用、batch与上下文长度如何改变结论？GPU与NPU上变化是否能由同一模型解释？

必须把“融合收益”与“不同kernel优化程度”分开。尤其Basic若每步重建整个池，会天然成为很弱的基线；应增加只解码live pages、复用解码结果等合理对照。

### 方向C：跨硬件成本模型与精度选择

共同变量：KV读取字节、解码操作、布局转换、元数据更新、临时数据写回、通信字节/次数。

不同硬件以各自的带宽、指令吞吐、矩阵能力和固定启动成本作为参数。**同一个模型配不同硬件参数**比“各平台分别手工调参”更有研究价值，但这仍是待实现方向。

模型要在未参与拟合的长度/batch上预测选择，并优于简单固定策略。跨平台本身是验证覆盖，只有提炼出可迁移的方法或规律才可能成为核心贡献。

## 6. 必须做的实验与对照

| 层面 | NVIDIA | Ascend | 目的 |
| --- | --- | --- | --- |
| 正确性 | 混合页、布局、尺度、不同head_dim、完整模型 | 同语义检查 | 验证共同抽象而非只验证codec |
| 质量 | BF16/FP8/FP4及混合策略，统一任务与配置 | 相同模型和任务 | 不把特定硬件配置质量泛化到另一边 |
| 内存 | active bytes、预分配pool、临时buffer、总峰值 | 同口径 | 验证真实压缩收益 |
| kernel | 本平台成熟BF16/FP8 attention、均匀与混合格式 | 厂商/插件成熟attention | 排除reference基线过弱 |
| 策略 | 均匀、层级、页级；相同字节预算 | 同类可实现策略 | 验证页级选择本身 |
| 存储 | 分格式pool与变长arena，相同codec | 同类组织 | 验证物理管理贡献 |
| 服务 | 长度/batch/并发、TTFT/TPOT、SLO goodput | 同口径 | 从压缩率走到用户收益 |

只有存在可比、可运行实现时才称“与某论文的实测比较”；若自行在同后端复现某类策略，应注明是策略复现，不是该论文官方系统。

## 7. 五分钟讲述顺序

1. KV缓存为何随上下文和并发增长；给出一个内存例子。
2. PagedAttention解决分配，量化解决每个元素的存储；二者互补。
3. KIVI/KVQuant说明如何量化；MiKV/KVTuner说明精度分给谁。
4. Kitty/Minima-KV说明混合精度必须落实到页布局与执行。
5. 本项目已有NVIDIA字节偏移/融合读取框架，Ascend提供第二实现与实验。
6. 目前要证明的差异：统一设计能否在相同质量下改善真实服务收益；不是只证明能表示更多格式。

可用于组会的表述：

> 我的认识是，这个领域已经从“能否把KV降到几bit”发展到“量化策略、分页管理和attention执行如何配合”。我们的项目应放在后一个问题中定位。NVIDIA实现与Ascend实验是同一个系统问题的两个证据来源。当前已有的接口和机制可以进入方法节，但论文核心贡献还需要通过同质量、同预算和强基线实验来确定。

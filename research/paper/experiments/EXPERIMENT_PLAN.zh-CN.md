# PSP-KV 论文完整实验清单与交付规范

版本：2026-11-14。对应初稿：`research/paper/latex/main.tex` §6 RQ1–RQ7。
执行提示词：[DSH_PROMPT.zh-CN.md](DSH_PROMPT.zh-CN.md)。
初稿问题：[DRAFT_REVIEW.zh-CN.md](DRAFT_REVIEW.zh-CN.md)。
本清单定义将要做的实验，不预填结果、不保证压缩必胜，也不把设计项视为已实现。

## 1. 现在能否开跑

**能开始环境、编译、dispatch、算子正确性和小规模请求测试；还不能跳过这些检查直接跑论文主表。**

本轮只读预检事实（资源会变化，正式运行前必须重查）：

- `bupt-gpu2` 可通过已有SSH别名访问。物理设备报告 **RTX 5090 D v2，24455 MiB**，
  查询时显存使用约2 MiB、GPU利用率0%。正式表不能写标准5090/32 GB。
- GPU机器能找到nvcc及用户目录中的uv。未在PATH找到sbatch/srun；
  这不证明没有站点调度规则，执行前确认是否专用机器及资源使用要求。
- Ascend服务器可连通，存在独立decode源码目录；报告8张910B3。
  查询时1–7卡有进程和明显显存占用，未终止任何任务。
  0卡历史上被报告不可用，本轮没有运行算子来证明它已恢复，不自动选择0卡。
- 没有验证目标GPU上的PyTorch/CUDA扩展是否可用，也没有跑模型或baseline。
- 本地没有找到dsh命令及其CLI规范，交付为可粘贴的执行agent提示词，不虚构dsh参数。

旧A100/L40/4090实验全部排除，遵守 [证据范围](../EVIDENCE_POLICY.zh-CN.md)。
本轮已有Ascend结果只作开发线索，论文正式比较按本协议采集，不拼接不同配置。

## 2. 执行阶段与停止门槛

| 阶段 | 实验 | 放行要求 | 不满足时怎么办 |
| --- | --- | --- | --- |
| G0 环境与源码冻结 | E00–E01 | 可重复构建；知道实际执行分支与设备能力 | 修环境/版本并记录，不做性能结论 |
| G1 数值正确性 | E02–E05 | codec、attention、页边界及一次完整请求通过 | 保留失败输入；修复后重跑受影响项 |
| G2 方法是否值得继续 | E06、E08–E12、E15小矩阵 | 有可信质量、选择开销和同kernel对照 | 可继续定位，不能把原生相对收益冒充量化净收益 |
| G3 容量与服务闭环 | E16、E18–E19 | 真实可调度容量和请求生命周期成立 | 标记BLOCKED_IMPLEMENTATION，先实现再测 |
| G4 正式主结果 | E12–E17、E20–E23 | 同配置质量/内存/性能、强baseline、重复统计齐全 | 缩小论文主张，缺失项不填0或预测值 |

状态统一为 `PLANNED / RUNNING / PASS / FAIL / BLOCKED_ENV / BLOCKED_IMPLEMENTATION /
UNSUPPORTED / OOM / INVALID / NOT_RUN`。慢于baseline不是FAIL；通过正确性但性能更差仍是有效结果。

建议先以Qwen3-1.7B做G0–G2，再扩展主模型。阶段结束先汇报累计设备时长和下一阶段估算，
不要一开始铺开所有格式×模型×输入×输出×batch的笛卡尔积。

## 3. baseline清单：必须跟前人比较，但分清比较层次

| ID | 对照 | 优先级/平台 | 目的与公平性 |
| --- | --- | --- | --- |
| B00 | 原生FP16/BF16，最佳可用部署配置 | 必须，两端 | 服务主基线；允许原生使用其支持的graph/连续批处理 |
| B01 | 原生高精度，受控eager配置 | 必须，两端 | 与原型相同执行模式；不要称原生最佳配置 |
| B02 | 同自制reader、同布局、全FP16 KV | 必须，两端 | 隔离量化自身收益；scale/metadata预算也要记账 |
| B03 | 同自制reader，固定完整页INT8/尾页FP16 | 必须，两端可支持部分 | 隔离自适应策略收益；不是整个历史含尾页均INT8 |
| B04 | 同reader自适应f=max(eK,eV) | 本方法 | 固定τ、scale与候选集合；未支持不能自动降级 |
| B05 | 本机原生低精度KV路径 | 必须核实，两端 | GPU的原生FP8/INT8、NPU的C8/FIA等按实际版本验证；没有则记UNSUPPORTED |
| B06 | [KIVI](https://arxiv.org/abs/2402.02750) | 必须优先复现，GPU | K/V不对称量化强基线；原实现支持位宽与模型先验证，质量按有效bits画曲线 |
| B07 | [KVTuner](https://arxiv.org/abs/2502.04420) | 方法主张保留时优先，GPU | 离线层级K/V精度对；同校准集，报告校准时长和在线开销 |
| B08 | [Kitty](https://arxiv.org/abs/2511.18643) | 最近邻系统，优先可运行实现 | 页布局和混合精度；兼容Blackwell/模型不预设 |
| B09 | [Minima-KV](https://arxiv.org/abs/2608.23834) | 最近邻系统，核查代码可得性 | 直接混合格式页；若目标模型/格式不可移植，不能拿论文表格当同机实测 |
| B10 | [QAQ](https://arxiv.org/abs/2403.04643)或其他可运行attention-aware策略 | f主贡献的重要对照 | 比较质量收益和判定成本，不要求其所有kernel都迁移NPU |
| B11 | 分格式pool / fixed span / variable arena | 必须，存储主张 | 同codec、同精度map、同reader，隔离存储组织 |
| B12 | materialize-dequant + vendor attention | 必须，融合主张 | 相同缓存内容和scale；把临时缓冲和读写完整计入 |
| B13 | [QServe](https://arxiv.org/abs/2405.04532) | 条件性补充 | 它也改权重/激活精度；全栈比较须单列，不归因于仅KV方法 |

最低建议：B00–B05 + KIVI + 一个可运行的近邻页级/混合策略方法；
若近邻系统无法复现，保留证据并做同codec结构性对照，明确“受其思想启发的重实现”，不能冒称原实现。
只与原生比较不足以支持优于现有量化方法；只与未经优化的软件参考比较也不够。

B05需使用已验证的校准参数，并通过质量检查；不能用旧固定`scale=0.0625`的未校准fixture代表原生低精度能力。

baseline记录字段：`method_id, original_repo, commit, paper_url, implementation_kind,
target_device, model_support, precision_support, weight_dtype, query_dtype, kv_dtype,
runtime, graph_mode, correctness_status, compatibility_status, adaptation_patch_hash`。
`implementation_kind`必须区分 `original / adapted / inspired_reimplementation / algorithm_only`。
NPU没有原生移植的方法可以只做算法质量比较；这不能生成它的NPU延迟。

## 4. 统一实验设置

### 4.1 模型与显存

- 开发/正确性：Qwen3-0.6B或1.7B；正式性能至少包含一个7B/8B级模型和另一个规模。
- 泛化：至少两个模型族；优先已有Qwen2.5-7B和可合法取得的Llama-3.1-8B，
  具体base/instruct、revision、head_dim、GQA、RoPE、上下文上限必须读config锁定。
- 同一组比较不改权重dtype；FP16和BF16结果分别分组，不能混称16位同一基线。
- 5090 D v2按约24 GiB规划。先计算权重、KV、工作区和元数据上界再选择输入/batch；
  大模型128K不是默认可行。超模型原生长度不随意改RoPE来凑实验。
- OOM是结果，记录发生阶段。不能只对baseline缩短输入、缩小batch或offload权重。

### 4.2 分层形状矩阵

| 级别 | 输入token | 输出token | batch/并发 | 用途 |
| --- | --- | --- | --- | --- |
| Smoke | 135、512 | 8、64、192 | 1 | 形状、跨页、首请求 |
| 同batch核心 | 512、2048、8192、32768 | 128、512 | 1、4、8，内存允许再16 | 短到长、量化净收益 |
| 长输入扩展 | 65536、131072 | 128、512 | 优先1 | 仅模型/实际显存允许时 |
| 长输出 | 固定2048或8192 | 128、512、2048，允许再8192 | 1、4 | KV增长、质量稳定、摊销 |
| 服务负载 | 短/长/混合长度分布 | 长短混合、真实EOS | 逐级到饱和 | TTFT/TPOT/SLO、队列与容量 |

核心小矩阵先选8个固定点：`(512,128,B1/B4), (2048,128,B1/B4),
(8192,128,B1/B4), (32768,128,B1/B4)`；不可运行点保留OOM/UNSUPPORTED，
不能静默消失。随后按瓶颈扩展，不盲目跑完整积。

synthetic固定token数请求用于受控性能；真实数据用于质量和服务负载。
同一模型所有方法的prompt token ID完全相同，保存SHA256；padding不算有效token。
不同tokenizer模型不强求同一段文本恰好相同token数，分别记录。

### 4.3 时间口径

- `load_s`、`compile_s`、`warmup_s`独立记录，不混进稳态请求；冷启动另做指标。
- `ttft_request_s`：请求提交到第一个CPU可见token，包含调度、转换和首token采样；
  HTTP口径包含网络时明确标成`ttft_http_s`，与进程内口径分表。
- `prefill_device_ms`：设备event/trace覆盖prefill计算；writer/selection/conversion另记录。
  当前旧脚本prefill列等于TTFT，不能继续称纯prefill计算。
- `decode_s = last_token_time - first_token_time`；N个输出只有N−1个首token之后的decode间隔。
- `tpot_ms = 1000*decode_s/(N−1)`，N<2记null；batch时记录每请求及批量聚合。
- `total_s = last_token_time - submit_time`；正常请求有 `total = ttft + decode`。
- 批量`decode_tok_s`按所有请求首token之后的有效输出数/共同测量窗口计算；
  `output_tok_s`使用总输出数，不能混用两个分子。
- 耗时降低 `(Tbase-Tmethod)/Tbase`；speedup `Tbase/Tmethod`；吞吐提升 `Qmethod/Qbase-1`。
  图轴和列名写清是哪个，别把19%耗时降低写成1.19×加速。

设备阶段可能重叠，不能把event总和当完整请求；CPU调度、NPU同步及采样另看trace。
Profiler运行与正式延迟运行分离；取得profiling权限失败时报告不可用，不伪造硬件计数。

### 4.4 统计与质量约束

- 正式延迟：至少5个配对轮，方法顺序平衡/随机化并保存；预热与编译完成后开始。
- 服务稳态：每点至少3段独立测量，目标≥1000完成请求后再强调P99；
  若不足1000，仍报告样本数和区间，不把小样本P99当稳定尾延迟。
- 均值/中位数/P95/P99、配对差值或speedup的bootstrap区间；
  服务样本相关时按run或时间块bootstrap，而非假定每token独立。
- 质量允许损失须在最终测试前冻结。可初步讨论任务准确率非劣界1pp，
  但是否能以此下结论取决于样本功效与区间；这里不是默认通过标准。
- calibration/dev/test按文档或题目分开，τ只在calibration/dev选，禁止用测试集反复调。
- f门限是重建误差约束，不是任务SLO或语义无损保证。

## 5. 逐项实验：设置、产物与放行条件

### E00｜环境、资源与源码冻结（P0，G0）

两端记录硬件完整名称/显存、驱动、CUDA/CANN、torch/torch_npu/vLLM版本、编译arch、
git commit与dirty patch哈希、模型revision、运行目录及设备分配方式。
GPU标注是否Windows/WSL或Linux；多租户占用、时钟/温度/功耗可读则记录。
输出 `environment.json`、`source_manifest.json`、表T01“平台与支持范围”。
不能将历史空闲查询当作独占授权；不得终止其他用户任务。

### E01｜低精度路径与dispatch验证（P0，G0）

为每种格式先运行最小算子，确认注册/dispatch/实际kernel名称、数值格式和Q是否量化。
GPU通过可获得的反汇编/trace证据区分原生MMA与软件解码；NPU区分Vector与Cube。
FP4 E2M1、NVFP4、INT4分开登记；BTKV目录或TMA参数不等于TMA生效。
输出 `dispatch.csv`、相关trace/工具版本，表T02“格式—指令—reader”。未验证项记NOT_RUN。

### E02｜codec与误差统计正确性（P0，G1）

使用真实K/V快照加随机、零值、异常值、接近量程边缘数据。
核对rounding、clipping、scale下限、K/V分离及NMSE；测试NaN/Inf应明确回退或报错。
与CPU FP64/可靠参考codec比，报告误差而非假定FP16参考绝对正确。
输出 `codec_cases.csv`、失败输入、表T03“各codec最大误差/溢出/不一致数”。

### E03｜完整attention数值正确性（P0，G1）

对重建后的同一KV，用FP64/高精度dense attention核对完整QK/softmax/PV；
再另测量化相对原始KV的误差。覆盖支持的D/GQA、split、混合页、随机页表、空长度及非法索引。
输出 `attention_cases.csv`、`max_abs/relative_l2/LSE_error`与状态码；表T04。
不同dtype分别给基于基线误差设定的容差，不为通过测试而临时扩大容差。

### E04｜页关闭、尾页和回收正确性（P0，G1）

长度围绕127/128/129/255/256/257，最后token放outlier；
核对仅完整页压缩、新页scale刷新、尾页保留、封闭页不被错误追加、物理页复用状态重置。
后续有并发协议再加入reader与转换交错；当前单stream通过不证明并发安全。
输出 `page_events.jsonl`、`invariants.csv`、表T05“不变量覆盖矩阵”。

### E05｜端到端smoke与路径审计（P0，G1）

Qwen3-1.7B，135/512输入、64/192输出，B01–B04；
检查每层writer/reader调用计数、实际INT8比例、禁止静默fallback。
保存完整生成token、prompt hash与报错；质量不同不立刻算bug，先与量化预期区分。
输出 `smoke.csv`、`generation.jsonl`、表T06“首个完整请求的耗时与路径”。

### E06｜f判据消融与预测能力（P0，RQ2）

在同有效位宽/同FP16 page-head比例下比较随机回退、K-only、V-only、mean、max；
加入固定INT8及可运行attention-aware策略。随机对照至少5个选择seed。
τ候选含0、1e-6、1e-5、1e-4、1e-3；τ产生全FP16必须如实标记。
对冻结K/V与query快照关联f、attention输出误差、下一token NLL变化；
报告分位数和相关性，不能从相关性推导未来query质量保证。
输出 `policy_ablation.csv`、`error_prediction.csv`；图F03“质量—有效bits”、
图F04“误差代理对真实扰动的散点/分箱”、表T07“判定成本与回退比例”。

### E07｜K/V独立控制与粒度（P1，RQ4）

先比较共享/独立scale；再在实现后比较K16V8与K8V16（同平均12bit）；
K8V8是平均8bit，不能直接当它们的等预算对照。
页级、head级、通道/16/32/64维分组按后端支持测试；统计scale元数据和真实有效bits。
未支持独立位宽的Ascend项标BLOCKED_IMPLEMENTATION，不能偷偷改为共享格式。
输出 `kv_asymmetry.csv`；图F05“质量—总有效bits/延迟”，表T08“scale开销”。

### E08｜写入与seal-time成本（P0，RQ3）

同writer输入，分离FP16 scatter、scale reduce、候选量化、f判定、格式发布；
量化写入融合开/关，测试128附近和长prefill。
量化选择只在完整页发生，分别报告普通decode与关页那一步的P50/P99停顿。
输出 `write_profile.csv`、`seal_events.csv`；图F06“写入阶段分解与seal尖峰”。

### E09｜直接reader与materialization（P0，RQ3）

同一KV快照、同scale、同query精度，比较B02/B03/B04/B12；
覆盖B=1/4/8，context=512/8K/32K及允许扩展点。
分别测attention单算子与完整模型，统计临时页容量、实际/估算字节需分列。
输出 `reader_profile.csv`；图F07“reader时延/上下文”和图F08“HBM流量/有效带宽”。
硬件计数器不可得时，只能叫解析字节模型，不能叫实测HBM流量。

### E10｜整请求组件与调度成本（P0，RQ3）

少量代表形状做CPU+设备trace，分离projection/MLP、KV write/select、attention/merge、
sampling、H2D元数据和暴露等待。相比B02只改量化，权重路径不另做独有优化。
输出 `components.csv`及trace；图F09“关键路径分解”，计时范围重叠用时间线而非强行饼图。

### E11｜teacher-forced NLL/PPL（P0，RQ5）

固定文本及document边界、mask和context，使用统一计分代码。
测试必须确实读压缩历史；一整个长prefill绕过KV reader不能证明量化质量。
先核对native参考，再比较B02/B03/B04和算法baseline；保存每文档NLL与预测位置数。
输出 `nll_documents.csv`、`quality_config.json`；表T09“PPL/NLL与paired区间”。
生成出来token自身的logprob不称teacher-forced PPL。

### E12｜标准任务集与标准harness（P0，RQ5）

知识MMLU-Pro、数学GSM8K、代码HumanEval；先小样本验证再尽量全量。
base/instruct与prompt模板分别冻结；代码评测采用可靠隔离harness，不能strip掉缩进。
MMLU生成答案字母是生成式得分，不称候选logit argmax；截断/EOS/解析失败单列。
输出 `task_predictions.jsonl`、`accuracy.csv`、配对差值区间；表T10“质量主表”。
非显著p值不代替非劣检验；多seed用于随机选择/采样，greedy同seed重复不是新独立题目。

### E13｜长上下文质量（P1，RQ5）

选LongBench/RULER中的真实可支持任务，含多needle和证据整合，不只有复制单needle；
8K/32K起，确认模型能力和内存后再64K/128K。
输出 `long_context_quality.csv`；图F10“得分—实际长度”，标原生模型本身失效/OOM。

### E14｜长输出稳定性（P1，RQ5）

固定相同输入2048/8192，输出128/512/2048；允许时再8192。
自由生成记录任务得分、重复4gram、异常结束；另用teacher forcing隔离输出分叉造成的内容变化。
性能checkpoint是同一次生成的前缀，不能把它们当独立重复。
输出 `generation_checkpoints.csv`、`repetition.csv`；图F11“累积延迟/质量随输出增长”。

### E15｜固定batch整请求主矩阵（P0，RQ1）

先跑§4.2核心8点，B00–B05与能运行的强baseline，至少5配对轮。
两类表分开：同batch/相同输入，和固定真实显存预算/各自最大可用batch。
输出 `latency.csv`；表T11“TTFT、prefill_device、decode、total、TPOT及区间”，
图F12“净收益热图”和图F13“延迟随上下文/batch”。
图中区分B04相对B00与B04相对B02，后者才接近量化增量归因。

### E16｜容量是否变成可服务请求（P0，RQ1/RQ7）

固定整个进程显存限制和权重，分别测最大live tokens、最大已接纳并发、可分配物理字节。
内部pool预留可不缩小，但释放空间必须被新页/新请求真实复用；检查scheduler计数。
对同预算固定高精度、固定INT8、adaptive及存储baseline比较。
输出 `capacity.csv`、`allocator_events.jsonl`；表T12和图F14“有效payload/metadata/workspace/碎片分解”。
如果仍是FP16定长槽，报告没有新增调度容量；不能把离线compact结果放进此表。

### E17｜连续服务与SLO goodput（P0，RQ1）

只有continuous batching通过E19后才运行；否则标BLOCKED_IMPLEMENTATION。
准备短、长、混合长度三类请求trace，在calibration负载上选并冻结TTFT/TPOT SLO（毫秒），
然后扫到达率/并发直到饱和；相同trace、输入和调度限制。
独立报告成功率、OOM/拒绝/取消；goodput是单位时间内满足全部延迟SLO的成功请求数。
配置先通过独立质量门槛，不能拿“错误回答更快”当有效goodput。
输出 `requests.jsonl`、`service_summary.csv`、`slos.json`；
图F15“goodput—到达率”、图F16“P95/P99 TTFT/TPOT”、表T13“饱和点及完成率”。

### E18｜在线分配器与存储组织（P0，RQ7）

同codec/精度map比较fixed span、variable arena、分格式pool，避免同时改变策略。
执行长短页混合、随机分配释放、请求取消和持续到达；报告内部/外部碎片、压实搬运和暂停。
输出 `allocator.csv`、`compaction_events.csv`；图F17“可用空间/碎片时间序列”、
图F18“转换/压实P99”、表T14“每token全部字节”。

### E19｜生命周期、共享与graph兼容矩阵（P0/P1，RQ7）

连续batch、页回收、prefix cache/COW、chunked prefill、graph重放、mixed prefills/decode分别测。
未支持就明确UNSUPPORTED；不能传入flag就声称生效。验证是否存在cache-sized dense shadow。
输出 `features.csv`、错误复现；表T15“支持/实测/范围/失败语义”。
并发reader与转换需要验证发布/退休顺序；CPU单元测试不替代目标设备race检查。

### E20｜跨GPU/NPU共享语义与各自最优配置（P1，RQ6）

第一层：同FP16→INT8、页大小、scale轴、rounding、τ、相同attention输入，
对比精度选择及相对各自高精度的质量，不要求跨设备逐bit一致。
若CUDA还量化Q，单列为优化配置，不能声称只比较KV。
第二层：各平台自己最佳可支持格式，在近似质量/真实内存约束下比较本机相对收益。
输出 `cross_backend.csv`；图F19“质量—内存—延迟Pareto”、表T16“共同/专属配置”。

### E21｜前人baseline主比较（P0，RQ1/RQ2）

完成兼容性登记后，KIVI及至少一个可运行近邻混合方法走相同prompt/质量数据和负载。
同时给原实现最佳部署与同一后端的策略/codec控制，不能让强baseline只能跑慢参考。
比较不同bits需用Pareto曲线或matched-quality/matched-memory，不直接比INT8和2bit单点。
输出 `baselines.csv`、`baseline_compatibility.csv`；表T17“方法/实际bits/质量/实际内存/TTFT/TPOT/goodput”，
图F20“相同质量和预算下的方法前沿”。不能运行的前人方法只填原因，不抄论文数字当本机结果。

### E22｜参数敏感性与不获益区域（P1，RQ2/RQ3）

扫τ、page size（支持64/128/256）、split、scale group和INT8比例；
短输入B1作为必要负对照，测试低压缩比例与高选择成本情形。
一次只改一个因素，保留全部点，调参预算对baseline公平。
输出 `sensitivity.csv`；图F21“门限/页大小/选择成本敏感性”，列出实际不获益区间。

### E23｜代价模型与外推（P1，RQ3/RQ6）

分离一次性编码/决策摊销、每次read转换/寻址、读取节省和暴露同步。
只在部分模型/形状拟合，在未见过的长度/batch和至少一个新模型验证交叉点。
避免用实测总时间作为预测输入，避免固定带宽假设掩盖launch受限。
输出 `cost_model_predictions.csv`；图F22“预测对实测与误差”、表T18“交叉点误差”。
模型失败就修正/缩小主张，不写“exactly memory-bound”等未经验证的充分必要结论。

### E24｜多卡/CP扩展（P2，可选）

单卡主线成立后才考虑。必须先有多卡硬件和有效TP/CP基线，不能把两端独立机器当一个heterogeneous request。
若做，分prefill通信、decode同步、端到端和质量；输出单独扩展表。
当前bupt-gpu2仅查到一张GPU，不能把此项安排为必需主实验。

## 6. 最终正文该出现哪些表和图

25项实验不是25张正文图。原始产物全部保留，正文压缩为以下组合：

| 正文位置 | 最终图表 | 来源 |
| --- | --- | --- |
| Motivation | 表示体积/可用容量/耗时差异；同配置对照 | E08–E10、E16 |
| Overview | 系统架构概念图（已生成，非结果图） | `latex/figures/system_architecture.pdf` |
| Policy | f定义与页状态图（已生成，虚线设计项） | `latex/figures/page_lifecycle.pdf` |
| Evaluation setup | 平台/版本/模型/支持范围表 | E00–E01、E19 |
| Main results | 服务吞吐—延迟曲线 + 上下文/batch收益热图 | E15–E17、E21 |
| Quality | 任务准确率/NLL/长文质量 + 有效bits前沿 | E06、E11–E14、E21 |
| Attribution | 判据/KV/kernel消融 + 关键路径分解 | E06–E10 |
| Memory management | 全部字节记账、实际admission、碎片/暂停 | E16、E18 |
| Portability | 各平台相对本机baseline的Pareto及预测边界 | E20、E23 |

避免一张大表同时放不同模型/不同参数的最优数字；每点能追溯一个完整配置。

## 7. 文件组织与机器可读字段

所有新结果放独立版本目录，不能覆盖旧TTFT/CP或已安装插件。
推荐约定（路径为示意，先核实实际项目位置）：

```text
results/osdi-v1/<experiment_id>/<device>/<model>/<config_hash>/<run_id>/
  manifest.json
  command.txt
  config.json
  stdout.log
  stderr.log
  metrics.json
  requests.jsonl            # 若是服务测试
  page_events.jsonl         # 若涉及策略/分配器
  trace/                    # 若是profiling
```

全局 `run_index.csv` 字段：

```text
experiment_id,run_id,status,reason,device_name,device_memory_mib,
method_id,implementation_kind,source_commit,dirty_patch_hash,model_revision,
config_hash,prompt_sha256,round,seed,start_time,end_time,artifact_dir
```

`latency.csv`至少包含：

```text
run_id,device,model,method_id,input_tokens,output_tokens,batch,graph_mode,
ttft_request_s,prefill_device_ms,write_ms,selection_ms,decode_s,total_s,
tpot_ms,decode_tok_s,output_tok_s,actual_int8_fraction,actual_effective_bits,
live_kv_bytes,metadata_bytes,workspace_bytes,arena_reserved_bytes,
peak_allocated_bytes,peak_reserved_bytes,status
```

`quality.csv`：`run_id,dataset,split,sample_count,scored_positions,metric,value,
delta_vs_native,paired_ci_low,paired_ci_high,noninferiority_margin,truncated_count,
parse_failure_count,config_hash`。

所有不可用计数为null且有原因，不填0。估算值单独加`measurement_kind=estimated`。
汇总程序必须校验比较双方的权重、prompt hash、形状、输出工作量、计时边界和源版本。
生成终端Markdown表及CSV/JSON；结果图导出PDF/SVG/PNG，脚本从原始文件重建。

## 8. 开始执行时的第一批交付

第一批只要求：`environment.json`、`dispatch.csv`、`baseline_compatibility.csv`、
E02–E05正确性结果、一张核心小矩阵的原生/同reader-FP16/固定INT8/adaptive对照，
以及“可继续/需要先实现”的明确清单。
之后再安排耗时任务集、服务负载与baseline移植，避免在未验证路径上浪费设备时间。

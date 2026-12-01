# 910B3 KV 量化：质量修复与性能复测

本轮在华为 910B3 上修复了已复现的 FP8 严重质量退化，并为 FP4 增加可用的质量配置。长输入 FP4 编码获得约 32.5 倍算子加速，但整模型单请求延迟仍未稳定优于原生 BF16。质量改善、存储容量收益与推理加速是三个不同结论，不能相互替代。

实验目录：服务器 `/root/zhang/pspkv-quality-20261027`；本地分支 `ascend`，修改前提交 `14c2fce04375fa18ed1ca4fdf5b2c460ed2324a6`。实验跨 UTC 10 月 27 日与北京时间 10 月 28 日。本目录保留请求、输出、NLL、服务日志、配置、内核结果及源码校验记录；动态库和大型捕获张量留在服务器。

## 1. 本次具体完成的内容

| 问题 | 修改 | 实际作用 |
| --- | --- | --- |
| FP8 K 异常大值扰动 attention | 序列级 K 中心化；每层、每 KV head、每通道一个 FP32 均值 | 在不改变精确 softmax 分布的前提下缩小被量化的残差 |
| 旧 FP4 的数值集合、溢出行为不适合作为有限 E2M1 | 新增显式 `finite` 编码，保留 `legacy` 兼容路径 | 有限值 0/.5/1/1.5/2/3/4/6，最近偶数舍入、有限饱和 |
| K/V 共享尺度掩盖局部信号 | FP4 使用独立的 K/V 逐通道尺度 | 每层 `[kv_heads,2,128]`，整条序列共享，不增加每 token scale |
| 极短 prompt 的校准不足，后续生成范围变化 | 最近 128 token 原始 BF16 环形窗口；进入第 129 个 token 前重校准并重写首个压缩页 | 避免用 3 个 token 的范围约束整段长生成；全部 28 层执行一次刷新 |
| FP4 prefill 标量逐元素编码 | BF16 tile 批量搬入；向量比较/Select 编码与双 nibble 打包；按 token/head 分核 | 8192-token 算子 7.375 → 0.227 ms/层 |
| decode LUT、缩放、舍入及元数据重复处理 | FP8 缩放/舍入折进 LUT；FP4 256 项双值查表；scale/center 在 UB 按 head 复用 | 减少逐元素指令和元数据读取 |
| 无效 GQA 行和空 split 搬运 | 仅搬运有效行，padding 延迟初始化；空任务用单次分段 DMA 输出中性结果 | 减少逻辑 GM 传输；整模型收益需实测，不能按字节数推断 |
| UB 容量紧张 | score 缓冲按真实 GQA group 分配；group≤12 用 64-row 解码，否则 32-row | 留出 SDK/编译器保留空间，覆盖更多 GQA 形状 |
| 仅凭可读短句判断质量 | 增加 teacher-forced decode NLL、自由生成、短输入长生成和精确检索检查 | 直接测试压缩缓存读路径，保留可复查的逐 token 分数 |

这些是量化配置与公共 Ascend 执行路径的修改。Basic / Enhanced / BTKV 仍是归一化到共同 Ascend 实现的三个格式名，不是三套独立的原生 NVIDIA 硬件算法。旧 CUDA 格式默认解释保持不变；新有限 FP4 不会隐式重解释既有缓存。

## 2. 为什么原来的 FP8 会重复

原来编码器与 CPU 参考可逐字节一致，但这只能证明实现遵守原量化规则，不能证明规则保留模型质量。捕获的真实 Qwen K 存在约 170～400 的大通道值；少量相对误差经过 QK 点积、softmax 放大后足以改变输出。

对同一个序列，取每个 KV head/channel 的均值 `μ`，保存 `K'=K-μ`。因为每个 query 的 `Qμ` 对所有历史 token 相同，`softmax(Q(K-μ)^T)=softmax(QK^T)`。中心必须跨全序列一致，不能每页各自减不同均值后直接混用。新代码对后续 token 使用同一个中心，并在新请求 prefill 更新；FP4 短前缀只在仍保有完整原始前缀时统一重校准。

离线捕获诊断使用第 0 层最后一个 prefill query 对整个前缀的 attention，不应称为真实 decode query 的性能/质量测试。8192-token 捕获中，实际旧 E4M3 attention 输出相对 RMSE 为 **0.3979**，中心化模拟降到约 **0.0245**；最差 head 的 softmax KL 从 **14.162** 降到 **0.02696**。见 `raw/attention-8192.json`。同时修复新请求复用物理页时旧尺度残留，防止跨请求校准污染。

原始 Alice 文本诊断的四个相同窗口中，BF16 PPL 为 1.605/1.344/2.644/1.948，旧 E4M3 为 147.795/16.579/1146.459/504.243，中心化后约 1.628/1.336/2.721/1.968。原始日志在 `raw/diagnostic/audit-v1`、`center-v2`。这是配对诊断结果，不是完整语料 PPL。

## 3. FP4 为什么需要额外处理

历史 helper 对部分 4-bit 编码的解释含非有限数；新 `finite` codec 明确区分于旧格式，使用有限 E2M1 数值集合，数值集合可核对 [NVIDIA Model Optimizer 源码](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/torch/quantization/qtensor/nvfp4_tensor.py)。编码器对所有 65536 个 BF16 bit pattern 进行 CPU/NPU 校验，分别验证标量和向量路径。不是只用少量随机输入检查。

逐通道尺度与中心化能修复较长 prompt 的质量，但只有 3-token 输入时，校准范围不代表后续生成。仅这些处理的 FP4 在固定 WikiText 窗口综合 PPL 仍达 **17.832**，3-token 子集约 **436.8**，不能作为可用方案。这个失败结果也保留在 `raw/previous-wiki/final-fp4`。

新增的 128-token BF16 环形窗口保留**原始** RoPE 后 K 和原始 V，而非量化后再解码的值。attention 读取压缩历史 tile 时解码，读取最近窗口时覆盖为 BF16。全部来自尾窗口的 tile 可直接跳过 FP4 解码。历史 K 恢复中心后再舍入到 BF16，与原始 BF16 尾窗口保持同一坐标系。

对 prompt≤128 的序列，长度进入 129 时，在 graph replay 前于同一当前 stream 重新计算全部层的 prefix 均值/尺度，并重写首个压缩页。随后固定这些统计量，ring 继续覆盖最近 128 token；日志应出现 `PSPKV_RESIDUAL_CALIBRATION prefix_tokens=128 layers=28`。这不是全上下文 BF16 shadow，也没有在每步分配整个 BF16 KV。

保留近期全精度残差的思路可参见 [KIVI 原文](https://arxiv.org/html/2402.02750v2)。本实现不是完整 KIVI：当前 K/V 都按通道缩放，也不是其非对称 2-bit 格式。

## 4. 测试条件与指标口径

- 单张物理 NPU 4：Ascend 910B3，64 GB；容器内逻辑设备 0。其他业务和其他卡未重置、未停止。
- Qwen2.5-7B **基础版**，BF16 权重，TP=1，head_dim=128，28 层、4 KV heads、28 Q heads。
- vLLM-Ascend `v0.20.2rc1`，Torch 2.10.0、torch_npu 2.10.0、CANN 9.0.0、ARM64，编译目标 dav-2201。
- block_size=128，max_model_len=8320，gpu_memory_utilization=.35，max_num_seqs=1；关闭 prefix caching、chunked prefill。decode graph 打开，split=4。
- 原生 BF16 使用插件默认编译配置 mode=3；候选默认 mode=0 加完整 decode graph。不是强行声称两边编译设置完全相同；另测 mode=3 注册 RoPE overlay，在3/135/8192输入、各1窗口、128输出的质量子集通过，但没有观察到整模型收益，默认未启用。该子集不等于主表12窗口/512输出的完整复测。
- 延迟：相同物理卡上依次启动独立进程，BF16 在候选前后夹测，每种 3/135/8192-token 输入生成 32 token，各 6 次，取均值，并保留全部原始请求。不是两个模型同驻留，也不是同一次请求的配对。
- 本轮主表使用均值与同轮BF16；上一份10月27日报告用中位数且主结果来自物理卡6，不把跨报告几毫秒差别当成新优化收益。本轮微基准对照也保留各自的BF16参考。
- 质量：使用 [Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext) 的 wikitext-2-raw-v1/test 前 600 行拼接文本，SHA256 记录在 JSON。每个输入长度 3/135/1024/8192 各取三个固定窗口，token offset=2000/12000/22000；不在本轮重新训练权重。
- teacher forcing：先记录模型**原始** logits 的 NLL/top1，再强制喂入真实下一个 token。排除第一步 prefill 预测，后续 decode 真正读取量化 KV。不能使用只走 BF16 prefill 的 prompt_logprobs 代替。
- 公共 128-token 对照每窗口计 127 个 decode token，共 1524 token；另对 3-token 输入延长到 512 个输出，单独报告 511 个 decode token，避免混淆样本权重。
- FP4的短输入128输出大部分仍能命中BF16尾窗口，所以不能单靠该项验证历史FP4质量；512输出会明确超过尾窗口并消费量化历史，且跨过129处的校准边界。长prompt测试则从第一步decode就读取大量压缩历史。
- 自由生成的重复 4-gram 比例、135/8192 输入六个精确检索样本作为补充。检索仅一个固定 key/value 与三个插入位置，不等于完整 LongBench，也不能证明所有中文问答、推理能力已通过。
- 质量 hook 涉及 CPU 同步/文件写入；计时前创建 disable 标记并还原原始 compute_logits，避免把诊断开销计入性能。

## 5. 质量结果

| 最终配置 | 公共127步 PPL | 相对 BF16 | 3-token输入，511步 PPL | 检索 |
| --- | ---: | ---: | ---: | ---: |
| BF16-before | 6.30111 | +0.00% | 5.36261 | 6/6 |
| E4M3-centered | 6.33394 | +0.52% | 5.39604 | 6/6 |
| BF16-middle | 6.30111 | +0.00% | 5.36261 | 6/6 |
| FP4-channel-tail128 | 6.34382 | +0.68% | 5.38988 | 6/6 |
| BF16-after | 6.30111 | +0.00% | 5.36261 | 6/6 |

此前 128-token 测试（Native7/Cube7，12 个相同窗口）已得到：BF16 **6.30111**、中心化 E4M3 **6.33394**（+0.52%）、中心化 E5M2 **6.55676**（+4.06%）、有限 FP4+channel+tail128 **6.34382**（+0.68%）。六个精确检索样本各配置均 6/6。旧纯 FP4 的短前缀失败没有从证据中删除。前轮结果用于消融解释，最终版本的独立复测见上表及 `raw/final11`。

512-token 自由生成也发现剩余问题：3-token 输入的 window=0，中心化 FP8 的重复4-gram比例约 **0.735**，BF16约 **0.352**。原始文本显示 FP8 后段反复生成数字档案/公共访问的句子。因此主要数值退化已修复，但“FP8重复全部解决”仍不成立；不能仅用接近的teacher-forced PPL忽略自由生成退化。最终FP4+tail128在相同window=0的重复比例为 **0.314**，但window=2仍为 **0.122**，高于BF16的 **0.053**。因此FP4也只能说通过了本轮损失/检索检查并修复严重乱码，不能宣布所有自由生成质量问题都已解决。两种方法在极少上下文、禁用EOS时都可能自行重复，原始输出全部保留。

PPL 越低越好。接近 BF16 表示这些固定窗口的语言建模损失接近；不能据此宣布部署质量认证完成。自由生成重复也可能来自基础模型、提示与禁用 EOS；必须对照同一 BF16，而非将所有重复归因于量化。

## 6. 整模型速度

| 最终独立进程 | 3-token输入 s | 135-token输入 s | 8192-token输入 s | 长输入 TPOT ms |
| --- | ---: | ---: | ---: | ---: |
| BF16-before | 0.506839 | 0.502612 | 1.098195 | 15.222 |
| E4M3-centered | 0.518505 | 0.518940 | 1.151105 | 17.238 |
| BF16-middle | 0.494049 | 0.493645 | 1.088684 | 15.056 |
| FP4-channel-tail128 | 0.526519 | 0.528942 | 1.144284 | 16.840 |
| BF16-after | 0.505371 | 0.493211 | 1.089485 | 15.099 |

相对前后 BF16 均值，正数表示更慢：

- E4M3-centered：3/135/8192 token 分别 +3.61%/+4.18%/+5.27%。
- FP4-channel-tail128：3/135/8192 token 分别 +5.36%/+7.20%/+5.07%。

标准差与95% t区间见 `summary.json`。这些区间仅描述同进程6次请求的波动，不包含进程重启/运行时漂移；例如本轮BF16前后短输入均值就相差约13ms。不能把不足该量级的跨轮差异宣称为确定收益。

这一轮没有证明单请求量化已经快过原生 BF16。此前优化没有白做：标量编码瓶颈已消除，极端乱码得到修复，原先每层完整 BF16 临时页被限制为 tile 工作区；但矩阵乘权重成本和 Vector/Cube 读端、桥接、同步仍然存在。不能为了表明压缩有效而选取不同输出长度或不同模型的数字。

## 7. 算子耗时与瓶颈位置

最新 Native9 的 8192-token 有限 FP4 prefill 编码：标量 **7.37509 ms**，SIMD **0.226882 ms**，约 **32.5×**，28 层对应纯 writer 总成本约 206.5 → 6.35 ms。这是单算子测量，不等于整个 prefill 同比例加速。

最终 Cube11 的独立 graph attention 微基准如下。均为相同输入随机张量、同长度、同 split=4；FP4 这一表是 **legacy uniform** 路径，不能冒充质量配置。

| 输入 KV token | 原生 BF16 ms | lossless 自定义 ms | E4M3 ms | E5M2 ms | legacy FP4 ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.01814 | 0.03195 | 0.03310 | 0.03324 | 0.03233 |
| 135 | 0.01990 | 0.03226 | 0.03617 | 0.03618 | 0.03397 |
| 8192 | 0.04742 | 0.06720 | 0.11083 | 0.11090 | 0.08317 |

FP4 有限 codec+channel+tail128 的独立 checker 在 8192 token 为 **0.10068 ms**。融合 RoPE writer 加尾窗口为 **0.010751 ms**，不加为 **0.010643 ms**；约 0.108 μs/层的差值，不能解释毫秒级整模型差距。

与本轮前面的 Cube6 对比，Cube11 8k E4M3 0.10914 → 0.11083 ms，没有改善；BF16 同时 0.04655 → 0.04742 ms。有效行搬运/空 split/UB 形状修正没有带来稳定的额外计时优势，应作为已验证的实现与资源修正记录，不宣称进一步加速。

8k E4M3 内部 cycle 累加：decode=11643，QK+transport=11124，softmax+transport=9981，PV+transport=38713，job_total=74190，K prefetch=34306，V wait=356（原 JSON 最后两列历史字段名仍写 reserved，此处按代码解释）。**PV 时间区间包含 K 预取工作**，这些计数有重叠，不能按相加比例称为纯 Cube 计算占比。旧 uniform FP4 相应为 6362/11106/9998/22242，说明缩短 reader 后仍有相当的传输、softmax 与同步底座。

短上下文主要仍是模型 matmul/权重读取与固定调度开销，attention 优化可改善的比例有限。长上下文的自定义 lossless 都比原生 attention 慢，说明差距不仅是 FP8 编解码，公共 tile 桥接和调度也有成本；FP8 再叠加 LUT/反量化与搬运，读端更慢。

量级核对：8k E4M3 attention 相对原生多约 `0.11083-0.04742=0.06341 ms/层`，28层约 **1.78 ms/decode token**；31个后续生成步约 **55 ms**。FP4质量reader相应约 **1.49 ms/token**。这个估算已能解释整模型长输入中大部分剩余差距，支持继续优化reader/bridge，而非继续将重点放在已降到0.227ms的prefill编码。它来自独立微基准，不是整模型各阶段硬件trace的精确归因。

## 8. 实际硬件路径与 UB 使用

910B 所属架构 2201 的 AIC/AIV 分离，配比 1:2，官方定义二者经 Global Memory 通信。当前实现利用两个 Vector workers、异步 Cube QK/PV、V 双缓冲及 PV 区间 K 预取；不支持直接宣称用户示意图中的零 GM UB→L1 全片上链路。依据见 [Ascend 架构 2201 文档](https://asc.gitcode.com/guide/programming_guide/advanced_programming/hardware_implementation/architecture_spec/npu_arch_2201.html)。

实际路径为：压缩 KV → Vector UB 查表/缩放/舍入 → 有界 GM BF16 tile → Cube QK → GM score → Vector online softmax → GM P → Cube PV → split 合并。Cube 输入仍是 BF16，不是 NVIDIA Blackwell 原生 FP4/FP8 Tensor Core/TMA。

同一 KV head 的多个 Q head 共用解码 tile，避免每个 Q head 重解码。scale、center 与 LUT 在一次 kernel 内驻 UB，并在下次调用重载，保证图重放期间尺度改变不会读取旧统计量。它们不是跨层通用数据：每层 K/V 分布不同，不能错误地跨层共享中心/尺度。

Qwen 的 GQA group=7，而当前 QK/PV matmul 按 M=16 做 tiling，因此只有7行是真实Q head，余下9行为padding；按行数算有效比例为 **43.75%**。本轮缩小GM拷贝并没有消除Cube计算本身的padding。这是源码层面可确认的结构性浪费，不是实测Core利用率；进一步优化可考虑任务重组或短上下文使用更适合小M的路径，且需正确处理graph捕获/重放，不能仅在Python按长度分支就宣称实现了动态调度。

UB 总量 192 KiB；本构建没有关闭 SDK 保留，实际用户预算为 `192 KiB - 256 B - 8 KiB = 188160 B`。按有效 GQA 行收缩 score buffer 后，Qwen group=7 的分配约 176224 B，group=12 约 186464 B；更大 group 回退到 32-row 解码，避免占满保留区。并非把所有历史 KV 留在 UB。

共享 32 MiB 工作区由每层顺序复用，包含有界 GM staging 与 CANN workspace；8k 层级全量 BF16 KV 为 16 MiB，如 tile 全部经过 bridge，逻辑上会有相应 BF16 GM 写/读。L2 可能命中，**本轮未采集硬件 HBM 带宽、L2 命中率或 Core 利用率计数**，因此不能将 GM 字节数直接当 HBM 访问量，也不能据 cycle 证明“已充分利用全部硬件”。

## 9. 压缩、容量与总显存

以 8192 token、28 层、4 KV heads、head_dim=128 计：

| 配置 | 实际数据与附加状态（理论 MiB） | 相对 BF16 |
| --- | ---: | ---: |
| BF16 K/V | 448 | 1× |
| E4M3 K/V payload | 224，另有少量中心及页尺度 | 约 2× |
| FP4 payload | 112 | 4× payload |
| FP4 + BF16 tail128 + channel scales + centers | 112 + 7 + 0.109375 + 0.054688 = 119.164 | 约 3.76× |

尾窗口是额外 ring，不扣掉重复的压缩槽，所以按实分配统计。整模型权重约 14.279 GiB；固定 memory utilization 下，分配器通常把相近大小的池换算为更多 token 容量，而不是把整个进程显存减半。不同配置校准/工作区额外开销还会影响最终池大小。精确分配器数字应读取本次 server 日志，不能只把历史表的倍数套用到新配置。

| 配置 | 本次分配器 KV token容量 |
| --- | ---: |
| BF16-before | 113,664 |
| E4M3-centered | 218,880 |
| BF16-middle | 113,664 |
| FP4-channel-tail128 | 437,632 |
| BF16-after | 113,664 |

当前 backend 仍限制单请求，因此尚未把增加的 token 容量兑现为更高并发吞吐；本报告不提供未测过的吞吐收益。

分配器容量表示整个KV池可分配的token槽总数，不是当前单条请求的最大上下文。本次max_model_len仍为8320；即使池容量超过二十万，也没有测试二十万上下文。固定比例预分配时，池中大量槽在单请求8k测法下闲置，不能据此声称整个进程显存减半。

## 10. 验证与剩余工作

已完成 CPU 68 项回归，Native9 NPU 263 项回归，有限 FP4 全 BF16 bit pattern 检验、中心化 writer 检验、Cube11 四精度×3长度×4 split 校验、动态 graph replay、混合两序列独立 kernel 检验，以及 tail 的 3/127/128/129/135/255/256/8192 边界与 GQA group 1/7/12/13/16。独立 kernel 多序列验证不等于服务 backend 已支持 batching。

格式兼容默认值保持 legacy；质量修复 profile 需要显式参数。幅值自适应 selector 保留兼容验证，但没有与新中心化/有限 FP4 混用，也未被本轮认证为可部署质量配置。

下一步最有价值的是压缩 tile reader 与 GM bridge 的联合优化、按上下文调整 split/任务大小，以及接入多请求后在相同显存约束下评估吞吐与最大上下文。FP4 还需更多独立文本、中文与推理任务、远超 512 token 的生成测试。单token prompt、chunked prefill、prefix cache与多请求服务不在这次已验证范围；不能外推本轮短输入3-token结果。当前结果足以否定“旧格式逐字节正确就能保证模型质量”，也能确认修复后固定窗口质量明显改善；不足以宣布所有策略迁移、性能目标与部署质量已经完成。

构建、启动与复算方式见 [COMMANDS.zh-CN.md](COMMANDS.zh-CN.md)，逐文件说明见 [CHANGES.zh-CN.md](CHANGES.zh-CN.md)。

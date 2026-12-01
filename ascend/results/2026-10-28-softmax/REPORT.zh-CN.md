# Cube 消费端消融、UB 向量 softmax 与 FP8 读端优化

本轮完成向量 online softmax 和 FP8 LUT 结果的 Vector Cast，并在华为 910B3、Qwen2.5-7B base 上复测。FP8 单层 attention 耗时下降约 6%～17%；8K 输入、32 并发、512-token 输出的整波耗时从 72.15 降至 65.13 秒，下降约 9.7%。这轮取得了相对旧 FP8 的收益，仍未达到原生 BF16 的推理速度。

完整 BF16 / 旧 FP8 / 新 FP8 结果、尾段活跃请求数、容量和诊断 PPL 见[实测表格](TABLES.md)，图见[性能对照](softmax-ablation.png)。[修改说明](CHANGES.zh-CN.md)逐项解释代码，[复现命令](COMMANDS.zh-CN.md)说明环境、执行顺序和统计口径。

## 1. 本轮解决的具体问题

### 向量 online softmax

旧实现每个 512-token tile、每个 Q head 分别把 ReduceMax 结果读回标量，更新最大值，再把差值写回 UB，执行 Exp，再读 alpha 和 ReduceSum。Qwen 每个 KV head 对应 7 个 Q head，这些反馈被重复执行。

新实现用 WholeReduce + BlockReduce 合并每行，将 FP32 running max、alpha、denominator 保留在现有 UB scratch 中；Brcb 和 repeat stride 同时更新多个 head。仅在向 split merge 输出最终 header 时读取标量状态。不完整 tile 保留必要的长度掩码和 Scalar/Vector 依赖。

这不是减少了 attention 的数学步骤，而是减少了向量与标量之间的往返、逐 head 调用和同步。Qwen 的静态 UB 分配仍为 176,224 bytes，未增加 buffer。原有 V 双缓冲、K 在 PV 期间预取、共享元数据、图重放、中心化、FP4 有限编码与 BF16 尾窗口继续保留。

### FP8 reader 的 Vector Cast

FP8 reader 的 LUT 已将缩放后的值舍入为 BF16，再以 FP32 保存。原来的 GatherMask 抽取上半字，同时产生标量计数结果；现在用 Vector Cast 转回 BF16。有限值在这一步的转换是精确的。FP4 packed-pair Gather 不变。

曾尝试同时替换 reader 的 PIPE_ALL 为定向事件，合并版本在混合精度图重放时出现 NaN，因此没有进入最终代码。分开检查时 Cast 和同步版本都能通过该项检查，但同步版本反而更慢。最终保留原同步，只采纳 Cast；合并异常的底层原因仍需单独定位，不能由两项单独通过推断组合也安全。

## 2. 三路消融：不只有量化转换的开销

使用相同 28 Q head、4 KV head、head dimension 128、随机种子和 graph 计时：

| 单层输入 / batch | 原生 BF16 | 自定义 Cube 读 BF16，修改前 | 自定义 Cube 读 FP8，修改前 |
| --- | ---: | ---: | ---: |
| 8K / 32 | 0.5354 ms | 1.4993 ms | 2.5912 ms |
| 128K / 1 | 0.2395 ms | 0.8410 ms | 1.4292 ms |

自定义路径即使读取 lossless BF16 也较慢，说明不能把差距全部归因于 FP8 解码。它仍包含 tile 整理、GM bridge、Cube API 生命周期、score / probability 搬运与 split merge。两种自定义存储分支的时间差同时受到数据量、缓存、布局和转换影响，不能直接相减称为纯解量化耗时。

## 3. 每一步的单层收益

每个点为 5 轮中位数、每轮 10 次 graph replay，split=4。计时不开 instrumentation。

| 输入 / batch | 旧 FP8 | 仅改向量 softmax | 再加 Cast，最终版本 | 相对旧版耗时下降 |
| --- | ---: | ---: | ---: | ---: |
| 8K / 1 | 0.1219 ms | 0.1180 ms | 0.1142 ms | 6.3% |
| 8K / 32 | 2.5912 ms | 2.4127 ms | 2.1925 ms | 15.4% |
| 32K / 32 | 9.7965 ms | 9.0403 ms | 8.1774 ms | 16.5% |
| 128K / 1 | 1.4292 ms | 1.3192 ms | 1.2565 ms | 12.1% |
| 128K / 2 | 2.9914 ms | 2.7652 ms | 2.5035 ms | 16.3% |

8K / 32 的独立阶段计数，按 job 取均值：

| instrumentation 区间 | 旧版 | 仅 softmax | 最终版本 |
| --- | ---: | ---: | ---: |
| 第一 K tile 解码及传输 | 784.94 | 784.33 | 679.14 |
| QK 及 score 传输 | 694.05 | 698.55 | 699.77 |
| softmax 及 probability 传输 | 623.89 | 266.17 | 265.32 |
| PV、下一 K 预取及传输 | 2583.06 | 2579.58 | 2268.59 |
| 其中下一 K 预取区间 | 2313.38 | 2309.65 | 1998.02 |
| V producer 等待 | 22.00 | 22.00 | 21.76 |
| job 总区间 | 4867.83 | 4510.08 | 4100.61 |

softmax 区间下降约 57%，QK 区间基本不变。Cast 主要减少第一 K 解码和下一 K 预取，符合代码改动的作用位置。PV 区间包含 K 预取，这些数值存在重叠；它们不是纯计算时间，不能相加当成利用率，也不能直接等同整个 NPU kernel 的事件耗时。

## 4. 整模型能得到多少收益

三种配置使用独立进程、同一卡、同模型、相同 AOT mode3 和 FULL_DECODE_ONLY；graph batch 为 1/2/4/8/16/32，max model 131072，max seq32，显存比例0.85。FP8 使用上一轮已验证的 Native3 writer，中心化和 batch 路径不变，仅替换 Cube 库。

| 输入 / 提交并发 / 输出 | 旧 FP8 整波 | 新 FP8 整波 | 旧 FP8 decode 尾段 | 新 FP8 decode 尾段 |
| --- | ---: | ---: | ---: | ---: |
| 8192 / 1 / 64 | 1.766 s | 1.721 s | 55.04 token/s | 57.10 token/s |
| 8192 / 32 / 64 | 25.928 s | 25.259 s | 329.22 token/s | 368.48 token/s |
| 130944 / 1 / 64 | 42.575 s | 42.094 s | 18.30 token/s | 20.97 token/s |
| 130944 / 2 / 64 | 84.521 s | 83.623 s | 20.46 token/s | 23.82 token/s |
| 8192 / 32 / 512 | 72.152 s | 65.133 s | 313.91 token/s | 363.40 token/s |

8K / 32 / 512 的 decode 尾段吞吐提高约 15.8%，整波耗时下降约 9.7%；约 128K / 1 的尾段吞吐提高约 14.6%，整波仅下降约 1.1%。长输入仍需约 39 秒 prefill，而本轮改动主要作用于 decode；把上下文加长，同时只生成64 token，会让 prefill 掩盖消费端的改进。

最终原生 BF16 对照单列于[实测表格](TABLES.md)。提交并发、尾段活跃请求数、实际每步 batch 不是同一指标。本轮固定负载比较的尾段活跃请求数见表，不能用提交并发直接推断每步设备 batch。每组整波仅一次，是探索性复测，不是带多轮置信区间的正式吞吐基准。

本轮原生 BF16 在 8K / 32 / 512 下为36.465秒、尾段999.52 token/s；新 FP8 为65.133秒、363.40 token/s。新 FP8 的整波耗时仍高约78.6%，尾段吞吐仅约为原生的36.4%。约128K单请求，BF16为40.376秒、52.14 token/s，新 FP8为42.094秒、20.97 token/s。不能因为长 prefill 稀释了总耗时差距，就称 FP8 decode 已接近 BF16。

## 5. 质量与正确性

旧 / 新 FP8 使用相同 WikiText 文本 hash、135/8192 输入各3窗口，每窗口128步，只统计127个 decode 分数，共762个。原始分数在强制目标 token 前采集，计时前关闭 hook。

| 配置 | 诊断 PPL | 135/8192 固定检索 |
| --- | ---: | ---: |
| 原生 BF16 | 6.416592 | 6/6 |
| 旧 FP8 | 6.433006 | 6/6 |
| 新 FP8 | 6.422919 | 6/6 |

新旧平均 NLL 差为 −0.001569，整体诊断 PPL 未恶化；8/762 个位置的 top1 发生变化，最大单步 NLL 差约0.455，因此不能称为位级无损。归约树与有限精度计算改变了部分结果。这个小样本不足以证明通用质量提升或全面无损，也不是完整 WikiText 或长上下文基准。

最终 FP8 的诊断 PPL 比本轮 BF16 高约0.10%。这个差异来自受限窗口，不能推广为任意任务或128K质量保证。

约128K检索在旧 / 新 FP8 中均为单请求0/1、双请求1/2，不能宣布128K质量问题已解决。BF16 同组结果也保留在原始输出和汇总表中，应将模型/长上下文基线问题与量化额外误差分别排查。

最终版本的检查：

- 原始 lossless / E4M3 / E5M2 / FP4，9个长度 ×4种split，共144个 Cube 点；对 develop 解码参考最大绝对误差0.0078125。
- 混合物理精度、非连续页、动态图长度交换：16组通过。
- 有限 FP4、独立 K/V channel scale、BF16 tail：9种长度通过；向量 softmax 另覆盖 GQA group 1/8/12/13/16，共15个分组长度点。
- 完整 batch adapter：独立中心化、重排并跨128边界、padding隔离、混合 prefill/decode 与页面复用，4项通过。
- 4种编码各65536个 BF16 输入、32个 RoPE 场景及自适应混合页检查通过；Native writer 未更换。
- CPU 72项通过，源码 pre-commit 与 `.asc` 显式 clang-format 通过。

Basic / Enhanced / BTKV 共用当前 Ascend 规范化消费路径。这些结果不能解释为三套独立硬件 kernel 的优化，更不能解释为 NVIDIA 实测。高并发整模型仍使用固定中心化 E4M3；batch FP4 没有在本轮新增支持。

## 6. 仍影响速度的部分

首先是 FP8 reader 的转换与 tile 搬运。最终版本中，下一 K 预取区间仍约1998个计数单位，显著大于 softmax 的265；它包含读取、解码、舍入与 GM 写入，尚需更细的 kernel trace 才能分解。V worker 的等待计数较小，不支持把全部差距归因于等待 V producer。

其次是共同的自定义流水线成本。原生 BF16 能在同一卡上更快完成 attention，已经说明不是简单增加并发就能消除问题。当前路径仍将 FP8 解码为 BF16 tile，再经过 GM 交给 Cube；score 和 P 也有传输。GM 地址空间中的读写不等于实际 HBM 流量，L2 可能命中，不能仅按逻辑字节数宣称 HBM 搬运翻倍或减半。

另外，当前 QK/PV 使用 M=16，Qwen GQA 只有7个有效 Q 行，且最多20个 Cube job 并行。M维填充和 split 的调度粒度都是结构性成本；不能把有效行比例直接等同整体耗时比例，也不能只根据利用率估算提速。

补充扫描了 split=4/5/10/20，使用相同最终库，在所有模型退出后执行：

| 单层输入 / batch | split4 | split5 | split10 | split20 |
| --- | ---: | ---: | ---: | ---: |
| 8K / 32 | 2.1887 ms | 2.6660 ms | 2.8657 ms | 3.2501 ms |
| 32K / 32 | 8.1719 ms | 8.2312 ms | 8.9381 ms | 10.5202 ms |
| 128K / 1 | 1.2537 ms | 1.0267 ms | 1.0344 ms | 1.0441 ms |
| 128K / 2 | 2.5047 ms | 2.0289 ms | 2.0523 ms | 2.0640 ms |

128K单请求时 split4只有16个job；split5为20个job，每个job约51/52个tile，能更好匹配本 kernel 的20个并行分组。双请求时 split5为40个job，也减少任务波次的不均。这与实测18%～19%的额外单层改善一致。但8K / 32的 split5明显更慢，因此没有改成全局默认；这是固定形状微基准结果，不能直接乘到主表的整模型吞吐上。后续需要根据上下文和batch选择 split，并验证同一graph中长度变化的安全性。

接下来仍应优先减少 reader 转换链和 tile 交接成本。若尝试 L1/TSCM 等交接路径，应先验证生产者/消费者的所有权与图重放，再逐步接入。直接用 FP8/FP4 编码整数做矩阵乘、事后乘一个 scale，不能保持这些浮点格式的数学含义；本轮没有实现原生 FP8 Cube matmul，也没有新增 INT8 主策略。

KV 容量收益继续保留：模型几何下 BF16 K/V 约56 KiB/token，FP8 约28 KiB/token，分配器容量约翻倍。全进程显存仍受权重、activation、图工作区及按预算填满的 KV 池影响，容量收益不能直接等同全进程减半或吞吐翻倍。

## 7. 证据与版本

服务器根目录 `/root/zhang/pspkv-softmax-20261028`，未覆盖原项目；最终库为 `libpspkv_cube_cast.so`，源码冻结于 `native-cast`，SHA256 见 `manifest.json`。本地当前 `pspkv_cube.asc` / `pspkv_tiled.h` 与该冻结版本一致。

`raw/operator` 是三阶段单层结果，`raw/trials` 保留未采纳的同步消融，`raw/checks` 是正确性输出，`raw/serve-before` / `raw/serve-after` 是旧 FP8、新 FP8 和最终原生 BF16 的服务与客户端证据。`summarize.py` 从 JSON 复算表格；动态库不入 Git。

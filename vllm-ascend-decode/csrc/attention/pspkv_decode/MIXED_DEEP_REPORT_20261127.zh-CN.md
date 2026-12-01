# 混合 INT8 decode：深流水与阶段计时实测

在 Ascend 910B3 物理 NPU2 现场编译测试。新预设 `deep` / 3999 与归档上一版 `dual_resident` / 1951 对照。
修改和同步协议见[实现说明](MIXED_DEEP_20261127.zh-CN.md)。旧动态库、旧测试目录保留；未终止其他任务。

固定 split 和精度门限，B1/32K 的 INT8 decode 耗时降低 +4.68%，B8/32K 降低 +5.38%。
逆序复测分别降低 +4.23% / +5.25%。
长输入仍慢于同版自制 FP16 和原生 FIA；本轮没有达到长输入量化净加速目标。

## 测试条件

- Qwen3-1.7B，FP16 模型，28 层，16 Q head / 8 KV head，GQA=2，D=128。
- 原生 FP16 ACL Graph、旧自制 FP16/INT8、新自制 FP16/INT8 五路；同卡串行。
- 原生不加载自制库；没有给原生增加或去除融合。
- KV NMSE 5e-5，Q/P NMSE 1e-4，独立 K/V scale 与单/双分量选择不变。
- 输出 32 token，预热 1 轮；B8/512 正式 5 轮，其他正式 3 轮，各指标中位数。
- B8/512 split=1，其他 split=8；KV 池分别 4/8/4/32 GiB，同一场景各路径一致。
- 输出首 token、真实 batch、无抢占、INT8 实际启用与 device status 都有有效性记录。
- TTFT 取批内最早 CPU 可见首 token；prefill 是全批首 token barrier，包含调度而非纯设备 prefill；decode 是全批后续 31 token 的墙钟时间。
- total 不含模型加载、tokenize、HTTP；各指标独立中位数，不能直接相加。
- 本轮不修改 prefill，prefill 小幅变化不可归因于 decode 流水。
- 当前分配器仍保留 FP16 跨度，不声称实际 KV 池容量翻倍。

旧库 SHA256：`0c67b4878c2a9c2d0864e767fc515a4f9d88607917a30ccd4e1f2387b6150f5a`。
新库 SHA256：`b7b428f22811f22f1f7c3a095ce0aec08f681297abeb70ad4a5049645b245598`。

## 完整模型 decode 对照

单位秒。最后一列是新 INT8 相对旧 INT8 耗时降低；原生对照同样为 Graph。

| B | 输入 | 原生 FP16 | 旧自制 FP16 | 新自制 FP16 | 旧 INT8 | 新 INT8 | INT8 耗时降低 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.247741 | 0.165104 | 0.164056 | 0.170860 | 0.168355 | +1.47% |
| 1 | 32768 | 0.291804 | 0.505457 | 0.503508 | 0.615289 | 0.586497 | +4.68% |
| 8 | 512 | 0.238565 | 0.252115 | 0.246615 | 0.270873 | 0.261216 | +3.57% |
| 8 | 32768 | 1.402624 | 2.531323 | 2.510082 | 3.228715 | 3.054868 | +5.38% |

## TTFT、prefill 与完整请求

单位秒，保留真实请求测量，未用常数修正 total。

| B | 输入 | 旧 TTFT | 新 TTFT | 旧 prefill | 新 prefill | 旧 total | 新 total | total 降低 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.045935 | 0.047157 | 0.045936 | 0.047159 | 0.217073 | 0.215801 | +0.59% |
| 1 | 32768 | 1.543210 | 1.540557 | 1.543212 | 1.540562 | 2.159540 | 2.128270 | +1.45% |
| 8 | 512 | 0.083302 | 0.082912 | 0.083310 | 0.082921 | 0.354037 | 0.344117 | +2.80% |
| 8 | 32768 | 12.949699 | 12.992391 | 12.949711 | 12.992402 | 16.176539 | 16.082456 | +0.58% |

## 32K 完整模型逆序复测

同一 NPU2，输入32768/输出32；每个 batch 按新版INT8→旧版INT8运行，各预热1轮、正式3轮。split、池大小、精度门限与首轮一致。
此表独立报告，不与首轮拼接取最好值；仅比较同一次逆序测试内的旧/新路径。单位秒。

| B | 旧decode | 新decode | decode降低 | 旧total | 新total | total降低 | 旧decode范围 | 新decode范围 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.613623 | 0.587686 | +4.23% | 2.153364 | 2.126945 | +1.23% | 0.613537–0.619884 | 0.581098–0.593292 |
| 8 | 3.235712 | 3.065982 | +5.25% | 16.191182 | 15.956000 | +1.45% | 3.235270–3.238563 | 3.064770–3.066248 |

## 实际精度路径

INT8 页比例与 QK/PV tile 计数来自最后一个活跃 decode batch，不是整请求累计计数；未将 FP16 回退伪装成量化加速。

| B | 输入 | 状态 | 活跃页头 INT8 占比（含 FP16 尾页） | INT8 QK tiles | INT8 PV tiles |
| --- | --- | --- | --- | --- | --- |
| 1 | 512 | int8_compute_active | 77.32% | 866 | 866 |
| 1 | 32768 | int8_compute_active | 99.56% | 57315 | 57315 |
| 8 | 512 | int8_compute_active | 77.41% | 6936 | 6936 |
| 8 | 32768 | int8_compute_active | 99.56% | 458520 | 458520 |

## 量化新增净差

同版 INT8 − FP16 的差额包含编码、恢复、relay、调度和测量波动，不是单个反量化函数的独立计时。

| B | 输入 | 旧 INT8−FP16 / ms | 新 INT8−FP16 / ms | 新 INT8 慢于同版 FP16 | 新 INT8 相对原生耗时降低 |
| --- | --- | --- | --- | --- | --- |
| 1 | 512 | 5.756 | 4.299 | +2.62% | +32.04% |
| 1 | 32768 | 109.832 | 82.990 | +16.48% | -100.99% |
| 8 | 512 | 18.759 | 14.601 | +5.92% | -9.49% |
| 8 | 32768 | 697.391 | 544.786 | +21.70% | -117.80% |

## 不带插桩的 attention-only 对照

随机输入，KV-head=8、GQA=2、split=8，KV NMSE 4.5e-5；五轮×每轮十次 Graph replay，中位数，单位毫秒。
该表同一新库中的两种预设控制编译差异；完整模型表使用真正归档旧库。算子 FP16 与原生 FIA 读取相同选中 KV 重建的 FP16 值，以隔离计算/布局成本；完整模型 FP16 则是真正未量化 KV。128K 仅是 attention-only，不是本轮完整模型请求。

| B | 输入 | 旧预设 INT8 | 深流水 INT8 | 耗时降低 | 深流水 FP16 | 原生 FIA |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 0.0408 | 0.0422 | -3.20% | 0.0386 | 0.0271 |
| 1 | 32768 | 0.5219 | 0.5176 | +0.83% | 0.3897 | 0.1160 |
| 1 | 131072 | 2.0564 | 1.9802 | +3.70% | 1.5760 | 0.6129 |
| 8 | 512 | 0.1368 | 0.1438 | -5.13% | 0.1212 | 0.0423 |
| 8 | 32768 | 3.4332 | 3.3119 | +3.53% | 2.6316 | 1.1201 |
| 8 | 131072 | 13.5298 | 13.0204 | +3.77% | 10.5426 | 4.5329 |

短输入算子表使用 split=8，而 B8/512 完整模型使用 split=1；前者每个分片通常0/1页，后者有4/5页，可运行更深流水。两张表不跨设置拼接收益。B1/512 完整模型 split=8 也缺少多页重叠条件，其小幅差异包含波动和编译影响。

## 无阶段插桩 kernel 的设备 profiling

B1/32K 随机输入，eager 下每 kernel 采样三次取平均；Graph 为另一组未启用 profiler 的墙钟中位数。
活跃周期比例不是整卡占用或峰值吞吐率；MTE2 活跃比例不是 HBM 带宽达成率。不同单元不能简单相加为端到端分摊。

| 路径 | producer / us | Graph / ms | AIC MAC 活跃 | AIC MTE2 活跃 | AIV Vector 活跃 |
| --- | --- | --- | --- | --- | --- |
| same_cube_fp16_dual_resident | 383.068 | 0.4075 | 4.30% | 20.63% | 5.90% |
| same_cube_fp16_deep | 387.996 | 0.4044 | 4.30% | 21.03% | 5.90% |
| selected_int8_pair_qk_pv_dual_resident | 502.157 | 0.5261 | 2.90% | 14.97% | 19.17% |
| selected_int8_pair_qk_pv_deep | 501.917 | 0.5259 | 2.90% | 15.43% | 19.17% |
| stock_fia_fp16 | 91.744 | 0.1129 | 18.33% | 86.10% | 2.67% |

B1/32K 随机输入在这批配套 Graph 测时中，旧/新 INT8 分别约0.5261/0.5259 ms，差距不足0.1%；另一次算子矩阵中为0.83%。该随机负载的收益幅度较小、存在批次波动，不据此宣称稳定的通用提速。完整模型使用实际逐层 Q/K/V，两个数据集分别保留。

## 带插桩的阶段定位

**诊断内核有额外完成屏障和 Scalar 计数，会扰动流水，下面的比例不是无插桩真实请求时间占比。不同 actor 的时间并行，不能相加。**
B1/32K，统计每个 actor 全部 core 的阶段总时间 / 同 actor 的记录区间。QK 包含随后的预取；q_prepare 包含页表/scale、Q 编码与控制写入，不是纯量化指令时间。

| Actor | 阶段 | 旧每次 / us | 旧 actor 区间占比 | 新每次 / us | 新 actor 区间占比 |
| --- | --- | --- | --- | --- | --- |
| aiv1 | q_prepare | 1.456 | 33.1% | 1.462 | 36.3% |
| aiv1 | relay | 0.594 | 13.5% | 0.606 | 15.0% |
| aiv1 | wait_score | 0.039 | 0.9% | 1.409 | 34.9% |
| aiv1 | wait_pv | 1.926 | 43.8% | 0.152 | 3.8% |
| aic | wait_q | 2.261 | 51.5% | 1.553 | 38.7% |
| aic | qk_and_prefetch | 0.949 | 21.6% | 0.934 | 23.3% |
| aic | wait_p | 0.090 | 2.1% | 0.449 | 11.2% |
| aic | pv | 0.860 | 19.6% | 0.844 | 21.0% |
| aiv0 | softmax | 0.323 | 7.3% | 0.324 | 8.0% |
| aiv0 | p_encode | 0.613 | 13.9% | 0.609 | 15.1% |
| aiv0 | p_publish | 0.398 | 9.0% | 0.396 | 9.8% |
| aiv0 | wait_pv | 1.388 | 31.5% | 1.004 | 24.9% |
| aiv0 | pv_restore | 0.367 | 8.3% | 0.363 | 9.0% |

`dual_trace`：Q_(i+2) 与 PV_i 的有效采样 120 对，其中 0 对存在重叠，平均覆盖 Q 准备区间 0.00%。只覆盖每核第一个 job 前八页，且有插桩扰动。

`deep_trace`：Q_(i+2) 与 PV_i 的有效采样 120 对，其中 120 对存在重叠，平均覆盖 Q 准备区间 58.54%。只覆盖每核第一个 job 前八页，且有插桩扰动。

![B1/32K 诊断时间线](results/mixed-deep-20261127/timeline-b1-ctx32768.svg)

## 正确性与输出检查

NPU 主验证 3072 项通过；另有 writer seal/tail、格式转换、Graph 输入就地更新、scratch 哨兵与严格精度回退等检查；见原始 JSON。
本地 CPU 单元测试 44 项通过，修改文件 Ruff 与 shell 语法检查通过，未运行整仓测试。

性能请求全部轮次与原生的 token 一致性：

| 场景 | native | previous_fp16 | optimized_fp16 | previous_int8 | optimized_int8 |
| --- | --- | --- | --- | --- | --- |
| 1x512 | True | True | True | True | True |
| 1x32768 | True | True | True | True | True |
| 8x512 | True | True | True | True | True |
| 8x32768 | True | True | True | True | True |

| 输入 | 任务 | 路径 | 正式轮次 | 192 token 与原生一致 | 与旧 INT8 一致 | 重复 4-gram | 输出前缀 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 135 | arithmetic | native | 2 | True | True | [0.9206349206349207] | ' 42\nThe quick brown fox jumps over the lazy dog. The quick brown fox jum' |
| 135 | arithmetic | previous_int8 | 2 | True | True | [0.9206349206349207] | ' 42\nThe quick brown fox jumps over the lazy dog. The quick brown fox jum' |
| 135 | arithmetic | optimized_int8 | 2 | True | True | [0.9206349206349207] | ' 42\nThe quick brown fox jumps over the lazy dog. The quick brown fox jum' |
| 135 | retrieval | native | 2 | True | True | [0.91005291005291] | ' 7319\nThe quick brown fox jumps over the lazy dog. The quick brown fox j' |
| 135 | retrieval | previous_int8 | 2 | True | True | [0.91005291005291] | ' 7319\nThe quick brown fox jumps over the lazy dog. The quick brown fox j' |
| 135 | retrieval | optimized_int8 | 2 | True | True | [0.91005291005291] | ' 7319\nThe quick brown fox jumps over the lazy dog. The quick brown fox j' |
| 4096 | arithmetic | native | 2 | True | True | [0.8571428571428572] | ' The sum of 17 and 25 is 42.\nThe quick brown fox jumps over the lazy dog' |
| 4096 | arithmetic | previous_int8 | 2 | True | True | [0.8571428571428572] | ' The sum of 17 and 25 is 42.\nThe quick brown fox jumps over the lazy dog' |
| 4096 | arithmetic | optimized_int8 | 2 | True | True | [0.8571428571428572] | ' The sum of 17 and 25 is 42.\nThe quick brown fox jumps over the lazy dog' |
| 4096 | retrieval | native | 2 | True | True | [0.8835978835978836] | ' The access code is 7319.\nThe quick brown fox jumps over the lazy dog.  ' |
| 4096 | retrieval | previous_int8 | 2 | True | True | [0.8835978835978836] | ' The access code is 7319.\nThe quick brown fox jumps over the lazy dog.  ' |
| 4096 | retrieval | optimized_int8 | 2 | True | True | [0.8835978835978836] | ' The access code is 7319.\nThe quick brown fox jumps over the lazy dog.  ' |

135 输入在 NPU2 上测试；另于空闲 NPU3 进行同卡原生/旧INT8/新INT8的 4K/192 对照，不将两张卡的性能拼接。4K 每个分片有4页以上，能覆盖真实深流水；135 输入在 split=8 时通常不能覆盖这个提前准备阶段。
这些是固定输入与精度门限的回归检查，不能替代 PPL/NLL、长文 QA 或通用质量评测；重复模板性能提示本身不用于质量结论。

## 两页矩阵布局实验

独立库与独立 operator，在空闲 NPU3 上进行两路同卡比较，不与 NPU2 数据跨卡拼接；不接入生产路由。只计时预编码 QK/PV；Q/P 编码、softmax、P 打包、页表和跨核握手均未计入，不与完整 attention 混作同一指标。

| Jobs | 每页有效行 | 类型 | 单页 / us | 两页 / us | 乘积阶段耗时降低 |
| --- | --- | --- | --- | --- | --- |
| 64 | 2 | torch.float16 | 17.942 | 15.619 | +12.95% |
| 64 | 2 | torch.int8 | 13.673 | 13.339 | +2.44% |
| 64 | 4 | torch.float16 | 17.928 | 15.759 | +12.10% |
| 64 | 4 | torch.int8 | 14.009 | 13.679 | +2.35% |
| 64 | 8 | torch.float16 | 18.023 | 15.645 | +13.20% |
| 64 | 8 | torch.int8 | 15.309 | 13.790 | +9.92% |
| 512 | 2 | torch.float16 | 68.485 | 55.524 | +18.92% |
| 512 | 2 | torch.int8 | 50.541 | 41.132 | +18.62% |
| 512 | 4 | torch.float16 | 68.815 | 56.068 | +18.52% |
| 512 | 4 | torch.int8 | 51.448 | 41.959 | +18.44% |
| 512 | 8 | torch.float16 | 70.463 | 56.955 | +19.17% |
| 512 | 8 | torch.int8 | 52.663 | 43.758 | +16.91% |
| 2048 | 2 | torch.float16 | 347.769 | 292.386 | +15.93% |
| 2048 | 2 | torch.int8 | 179.529 | 137.179 | +23.59% |
| 2048 | 4 | torch.float16 | 365.938 | 309.801 | +15.34% |
| 2048 | 4 | torch.int8 | 201.809 | 141.202 | +30.03% |
| 2048 | 8 | torch.float16 | 393.148 | 341.250 | +13.20% |
| 2048 | 8 | torch.int8 | 210.031 | 176.465 | +15.98% |

两路都对 K/V 各执行两次独立页 DMA，不用一次连续 KV 搬运偏向合并版本。输入物理页仍为 dense 合成 fixture，未模拟随机页表/混合格式/尾页，不能替代生产 paged attention。两路物理 MAC 相同；合并 P 的输入字节翻倍，且表中不含 P 打包。不能据此声称 M=16 空行问题已解决，或未经实现就将乘积阶段收益外推到模型。

原型首次实验未显式声明 AIC task 类型，发生 AIV/MPU 启动错误；第二次在异步更新打包 P 后 replay 的检查中失败。同一动态库在完成输入更新后通过复测，最终工具显式等待测试输入就绪，并分别校验打包 Q/P。失败日志保留且不作为性能数据；正式深流水库不包含这个独立原型或其测试输入同步。

## 剩余瓶颈与采用范围

- 深流水减少部分串行等待，长输入收益有限。短输入计算页数少，新增调度/编译差异可能带来回退，因此保持显式预设。
- Q 编码与 relay 的时间还在。GM 操作不等于一定发生 HBM 往返，本轮未测 L2 命中与实际 HBM 字节。优先考虑让 AIV0 直接读取不可变 V scale，减少 AIV1 读入后再写 GM relay 的一次中转，并保留 replay 元数据一致性检查。该改动本轮未实现。
- 简单两页拼接无法减少物理 MAC，仍需衡量有效行布局、P 打包、scale 维持各页独立与跨核交接。完整多页融合内核还未接入。小 GQA 的独立请求不共享 KV，拼 batch 不能免费填满 M；可另研究同一 KV 的多 token query 或按有效 M 选择 Vector/Cube 路径。
- 原生 FIA 在长上下文仍明显更快；本轮不是达到原生速度的完成声明。
- 继续用同版自制 FP16 与 INT8 对照区分公共 attention 成本和量化净开销。不要把对旧自制版本的提升说成量化相对原生的净收益。

## 原始数据与复现

- [主验证与无插桩算子数据](results/mixed-deep-20261127/results/)
- [完整模型与短提示质量数据](results/mixed-deep-20261127/model/)
- [4K/192 质量数据](results/mixed-deep-20261127/quality-long/)
- [逆序复测](results/mixed-deep-20261127/audit/)
- [阶段 JSON](results/mixed-deep-20261127/stage-summary.json) · [阶段 CSV](results/mixed-deep-20261127/stage-summary.csv)
- [源码补丁](results/mixed-deep-20261127/changes.patch) · [CPU 检查记录](results/mixed-deep-20261127/cpu-checks.json)
- [复现与修改说明](MIXED_DEEP_20261127.zh-CN.md)

完整控制器退出码、动态库和源码 SHA256 随结果保留；测试结束释放本轮自己创建的 worker。

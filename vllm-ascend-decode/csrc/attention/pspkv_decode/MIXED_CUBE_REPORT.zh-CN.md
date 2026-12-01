# FP16/INT8 混合页原生 Cube：实现与实测

2026-11-24，Ascend 910B3。实现说明见 [MIXED_CUBE.zh-CN.md](MIXED_CUBE.zh-CN.md)。

本轮完成了同一个自制 Cube 的 FP16/INT8 存储对照、带独立误差门限的原生
INT8 QK/PV、双分量 Q/P，以及 mixed writer + attention 的 serving ACL Graph。
原生 FP16 backend 未改动，旧测试目录未覆盖。

**当前不能得出“INT8 量化已带来端到端加速”的结论。** batch=1、512 输入的自制
INT8 路径比原生 FP16 Graph 快 21.73%，但同一个自制 Cube 不量化还要更快。
长上下文主要差距来自自制 attention 流水线本身，量化又增加了一部分开销。
以下保留负结果，区分 attention 实现收益与量化收益。

## 控制变量与计时范围

- 硬件：单张 910B3、64 GiB；batch=1 使用物理 NPU3，batch=8 使用 NPU2。
  同一形状的所有对照顺序运行在同一卡上。两卡只是并行完成不同实验，不是模型并行。
- 环境：CANN9.0.0、torch2.10.0+cpu、torch-npu2.10.0、vLLM0.20.2+empty、
  vLLM-Ascend0.20.2rc1；镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1`。
  交付源码与版本化库的 SHA256 见 [environment.json](results/mixed-cube-20261124/environment.json)。
- 模型：`Qwen3-1.7B`，权重、query 和最终输出均为 FP16，D=128、GQA=2。
- 模型实验：输入 512/32768，batch=1/8，固定生成 32 token，greedy、ignore EOS，
  相同 prompt token SHA、池大小、调度预算、Graph bucket，预热一轮、测量三轮取中位数。
- 原生 FP16 使用未改动的 vLLM-Ascend FP16 attention 与 `FULL_DECODE_ONLY` Graph。
  自制路径同样 capture/replay writer、Cube attention 和 merge；请求期间未出现 host eager decode 回退。
- 所有请求一起 fresh prefill。`max_num_batched_tokens >= input*batch`；
  batch=8、32K 池为 32 GiB。旧的分批 prefill 控制已归档到
  `results/mixed-cube-20261124/sequential-prefill-controls/`，不混入本表。
- TTFT 为最先返回请求的 CPU 可见首 token；prefill 为所有请求得到首 token 的 barrier，
  batch>1 时可能包含少量早期 decode；decode 是 barrier 后剩余阶段。
  总耗时包含调度、prefill、cache 写入/转换和生成，不含加载模型、编译、预热及离线审计。
  各阶段独立取中位数，不能要求其中位数严格相加等于总耗时中位数。
- 主模型配置：KV NMSE≤5e-5，Q/P 计算 NMSE≤1e-4。
  未通过 KV 门限的页及所有未写满尾页保留 FP16；不是全模型强制 INT8。

原始轮次和完整指标：[FIXED_COMPARISON.md](results/mixed-cube-20261124/FIXED_COMPARISON.md)，
以及同目录 `fixed-model-*.json`。正的 reduction 表示耗时减少。

## 最终模型对照

单位 ms，固定输出 32 token。INT8 为最终双分量 QK/PV 版本。

| B | 输入 | 路径 | TTFT | Prefill barrier | Decode | 总耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 原生 FP16 Graph | 51.901 | 51.903 | 235.209 | 286.467 |
| 1 | 512 | 同一自制 Cube，FP16 KV | 51.315 | 51.317 | 167.530 | 218.848 |
| 1 | 512 | 自制 Cube，混合 INT8 KV | 53.598 | 53.600 | 170.705 | 224.211 |
| 1 | 32768 | 原生 FP16 Graph | 1474.196 | 1474.199 | 290.698 | 1764.898 |
| 1 | 32768 | 同一自制 Cube，FP16 KV | 1582.961 | 1582.966 | 786.198 | 2366.307 |
| 1 | 32768 | 自制 Cube，混合 INT8 KV | 1597.641 | 1597.646 | 945.142 | 2540.855 |
| 8 | 512 | 原生 FP16 Graph | 81.572 | 81.580 | 265.335 | 346.915 |
| 8 | 512 | 同一自制 Cube，FP16 KV | 93.913 | 93.922 | 283.715 | 377.648 |
| 8 | 512 | 自制 Cube，混合 INT8 KV | 96.434 | 96.443 | 306.840 | 403.283 |
| 8 | 32768 | 原生 FP16 Graph | 12641.563 | 12641.577 | 1406.000 | 14103.512 |
| 8 | 32768 | 同一自制 Cube，FP16 KV | 13729.504 | 13729.514 | 4407.643 | 18136.620 |
| 8 | 32768 | 自制 Cube，混合 INT8 KV | 13853.598 | 13853.609 | 5451.361 | 19304.751 |

| B / 输入 | INT8 总耗时相对原生降低 | INT8 decode 相对同一 FP16 Cube 降低 |
| --- | --- | --- |
| 1 / 512 | +21.73% | -1.89% |
| 1 / 32768 | -43.97% | -20.22% |
| 8 / 512 | -16.25% | -8.15% |
| 8 / 32768 | -36.88% | -23.68% |

短输入 batch=1 的优势主要来自自制 attention 的调用/计算路径；同一 Cube 的 FP16 KV
总耗时为 218.848 ms，INT8 为 224.211 ms，不能把相对原生的优势归因于量化。
32K 时即使完全使用 FP16，decode 已经比原生慢约 2.70×/3.13×，说明仅减少反量化
不能填平自制 attention 与原生实现的差距。

## 已解决：存储成功但 INT8 计算几乎未发生

此前单分量 Q 方案并未把所有数据强行转为 INT8。它先对 `Q*sK[channel]` 再量化，
实际 Q NMSE 不合格就使用 FP16 QK。真实模型的最后活跃 decode 审计如下：

| B / 输入 | INT8 页/head | 单分量 INT8 QK tile | 单分量 Q 回退 | 双分量 INT8 QK / PV tile |
| --- | --- | --- | --- | --- |
| 1 / 512 | 866 | 35 | 831 | 866 / 866 |
| 1 / 32768 | 57315 | 227 | 57088 | 57315 / 57315 |
| 8 / 512 | 6936 | 288 | 6648 | 6936 / 6936 |
| 8 / 32768 | 458520 | 1816 | 456704 | 458520 / 458520 |

表中是最后一个活跃 step 的跨层总计，不是全请求累计。
单分量 Q 的 32K 回退率约 99.60%；所以“存储是 INT8”与“Cube 实际执行 INT8”必须分别审计。

最终双分量仅扩展小型 Q/P，K/V 仍各保留一份 INT8。利用固定 M=16 的闲置行，在同一次
Mmad 中算高位和残差，再恢复结果 scale。最后活跃 step 审计的 Q/P 实际 NMSE 最大约 5.01e-8，明显低于本轮
1e-4 门限；所有选中的 INT8 页都实际使用 INT8 QK/PV。未选中的页仍执行 FP16。
未以放宽门限实现这项变化。

固定残差 scale 消除了动态残差版本的第二次 max/reduce/div，并省去一次 PV 路由控制读取；
实际 NMSE 检查和跨核握手仍然保留。意外超标会留下 sticky 错误并使审计失败。

## 算子层：量化的额外开销与已获得的局部改善

独立 attention、Graph replay，GQA=2、8 KV heads，Gaussian K/V，KV 门限4.5e-5，
每组五次测量的中位数。writer、CPU 参考和 cache 重建不计时。
算子 FP16 对照预先存放的是**同一份已选择 KV 的重建值**，用来控制数据内容一致；
模型 FP16 对照则保留原始 KV。

| B / 输入 | 同一 Cube FP16 KV | INT8 KV、FP16 算术 | 单分量 INT8 QK/PV | 最终双分量 INT8 QK/PV | 原生 FP16 FIA |
| --- | --- | --- | --- | --- | --- |
| 1 / 512 | 0.0394 | 0.0419 | 0.0452 | 0.0418 | 0.0265 |
| 1 / 32768 | 0.7046 | 0.7903 | 1.0022 | 0.8668 | 0.1130 |
| 1 / 131072 | 2.8609 | 3.3031 | 4.1995 | 3.6420 | 0.6132 |
| 16 / 512 | 0.2425 | 0.2634 | 0.3050 | 0.2752 | 0.0522 |
| 16 / 32768 | 9.5812 | 11.1087 | 13.6615 | 12.0908 | 2.2029 |
| 8 / 131072 | 19.9026 | 22.2235 | 27.8096 | 24.8184 | 4.4913 |

双分量最终方案比本表单分量 QK/PV 快约 7.6%–13.5%，同时大幅降低 Q/P 局部误差。
但它仍比同一 FP16 Cube 慢约 6%–27%，没有实现量化净加速。
单分量 QK-only 在某些分布上更快，但真实模型又大量回退 FP16，不能把合成数据结果直接推广到模型。

旧固定布局 Cube 也补了 FP16/INT8 同算术对照，包含 B=1 的 128K/256K、B=64 短输入、
B=8 的128K。长输入差异约±3%以内，短输入/高 batch 的 INT8 多约10%–16%开销。
见完整对照表。该旧库与新混合页库不同，不混用它们的绝对时间评判改进。

## Profiler：耗时集中在生产者，merge 很小

另一次同形状 B=1、32K、GQA=2 的 profiler 采样如下，单位 µs。
采样执行相同设备 kernel 的 eager 调用，用于归因；上面的性能结论使用未采样的 Graph wall time。
每项三次设备事件取平均，不能直接将两种计时口径相减作为 host 开销。

| 路径 | attention 生产者 | split merge | AIC MAC ratio | AIC scalar ratio | AIV vector ratio |
| --- | --- | --- | --- | --- | --- |
| 同一 Cube FP16 | 698.155 | 3.835 | 0.025 | 0.559 | 0.033 |
| INT8 KV、FP16 算术 | 792.569 | 2.847 | 0.021 | 0.491 | 0.102 |
| 单分量 INT8 QK | 762.663 | 2.887 | 0.021 | 0.473 | 0.130 |
| 单分量 INT8 QK/PV | 1002.795 | 2.947 | 0.016 | 0.368 | 0.115 |
| 双分量 INT8 QK/PV | 857.811 | 2.925 | 0.017 | 0.374 | 0.120 |
| 原生 FP16 FIA | 95.761 | 内部融合 | 0.176 | 0.603 | 0.025 |

原始 CSV 和汇总见 [profile-fixed-summary.csv](results/mixed-cube-20261124/profile-fixed-summary.csv)
及同目录 `profiles-fixed/`。ratio 是 CANN 输出的重叠硬件流水活动指标，不是可相加的端到端时间比例，
不能解读成“模型有37.4%的时间用于标量”。

可确认 merge 不到自制 attention 设备耗时的1%，主要问题在生产者。
MAC 活动比例低，而即使 FP16 对照也远慢于 FIA，说明当前矩阵块流水未发挥硬件能力。
源码仍每128-token页执行地址/格式控制、cache刷新和四阶段跨核握手；AIV1主要平衡标志，
有效计算集中在AIV0；GQA=2下M=16有大量填充行，尚未实现跨tile双缓冲流水。
这些是结合计数器与源码得到的瓶颈判断；本轮没有把每条 DCache/flag 指令的独占耗时单独测出来。

在本次采样中，双分量生产者比单分量 QK/PV 少约14.5%耗时，但仍比 FP16生产者多约22.9%。
因此单靠 INT8 Mmad 的更小操作数，尚不能覆盖 Q/P 重建误差检查、Vector 编码、结果恢复和桥接同步。

## 流量收益的边界

B=1、32K 最后活跃 step 的跨层有效 K/V payload 为：FP16 3,761,651,712 B，
混合 INT8 1,883,553,792 B，约减少49.93%。这是按格式和有效 token 计算的 payload，
不是 profiler 测得的总 HBM 流量。

INT8 QK/PV 通过时 K8/V8 直接 GM→L1→L0→INT8 Mmad，没有历史 FP16 临时页，
输出再恢复 scale。但 Q/P 编码、score/result tile 仍通过小型 GM bridge 与另一类 core 交换，
metadata、workspace、模型权重等也仍有流量。当前 arena 按 FP16 大小预留，因此不能声称
整个进程显存减半或在线 scheduler 容量翻倍。

## 正确性与可复现性

- NPU：576 组检查，覆盖 FP16/INT8/自适应策略、GQA1/2/7/8、split1/4/8/32、
  单/双分量 Q、可选 PV、零预算回退、乱序物理页、非法 metadata、未使用尾部 NaN。
  与独立 CPU 量化参考及重建 KV 的 FP64 attention/LSE 对照，最大绝对输出误差0.002686。
- Graph：修改 Q、length、block table 后 replay；writer 从126→127封页再进入新 FP16 尾页；
  单分量/双分量 QK/PV 均验证；2 MiB scratch 的前后哨兵未改变。
- 模型主矩阵：每个自制模式全部三轮、全部请求的生成 token 与原生相等；没有设备状态或
  sticky budget 错误，没有 host eager decode 回退。
- 最终双分量另测135输入、192输出、两轮算术/短检索。答案分别以42/7319开头，全部192个
  生成 token 与同次原生控制相等。重复4-gram率分别为0.9206/0.9101，两条路径相同；
  这是重复填充prompt、强制ignore EOS的探针，不能把答案后的重复当作已解决一般自由生成质量。
  两项审计实际使用INT8 QK/PV的页/head分别为378/372，不是全FP16回退。
- CPU：11项协议、3项 mixed Graph 生命周期、4项既有 Graph 合约，共18项通过。
  使用文件自带 unittest 入口；普通 pytest 会加载整个仓库的 conftest，本地缺 uvloop，
  因此不能把它报告为完整仓库 pytest 通过。
- 相关 Python Ruff 检查、格式检查和两个 shell 入口 `bash -n` 通过。

上述 token 相等只适用于列出的输入和有限生成长度，不是普遍无损证明。
完整长文本任务、PPL/NLL、长生成退化、生产调度压力测试仍需补齐。

## 本轮修复的底层问题

1. `int32→half Cast` 在 A2 使用 DEQSCALE。writer 与 Q/P 路径显式设为1，修复单独执行时
   可出现全零量化结果、依赖前序算子寄存器状态的问题。增加独立非零 CPU 参考检查。
2. 直接 Mmad 的 scratch 参数移除 `__kfc_workspace__` 标记；该 CANN 版本会对标记参数
   加16 MiB偏移，原2 MiB buffer因此越界。增加带哨兵的有限 view 测试。
3. captured writer 使用固定 shape 候选槽、设备侧判定封页，地址及引用保持到 graph 销毁。
4. 大 batch 统一 fresh prefill 的调度预算；不让不支持的 mixed prefill/decode 静默走错路径。
5. 旧控制库默认文件与历史数值不一致。本轮使用已归档且重新验证的 `libpspkv-pipe.so`，
   复制为独立 control 库；未覆盖原目录中的库或历史测试。

## 使用与下一步

复现命令和文件映射见 [实现说明](MIXED_CUBE.zh-CN.md)。
主矩阵入口为 `benchmarks/run_pspkv_mixed_cube_matrix.sh --int8-pv --int8-pair`；
它新建独立目录，保留同 kernel FP16、原生 FP16、选定 KV 的 FP16 算术、单/双分量 INT8 对照，
最后从 JSON 打印表格。

目前原生 INT8 Cube 与 mixed ACL Graph 已有实测支持，性能目标尚未在长上下文实现。
下一阶段应优先解决跨 Vector/Cube 的每页控制与同步、128-token tile 粒度、流水重叠和
较低 GQA 的有效矩阵行利用率；这些需要新的成块流水设计，不能只继续增加反量化融合开关。
128K已做算子测试，256K仅有旧同算术 Cube 对照；尚未完成新 mixed 路径的128K/256K整模型验证。

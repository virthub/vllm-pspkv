# Cube 与 ACL Graph 解码测试报告

2026年11月23日，在 worker03 的 Ascend 910B3 上完成了矩阵块级 decode attention 和自定义算子 ACL Graph 接入。
短输入已有比原生 FP16 快的整模型配置；接近128K时整请求与原生接近，decode 本身仍慢于原生。
B=8、32K 整请求仍慢12.9%，因此尚未达到所有场景均接近或超过原生的目标。

本轮测试使用历史固定 scale 的 C8 配置。它验证执行路径和性能，不证明量化模型的任务质量达标。
实现、适用范围与复测命令见 [实现说明](CUBE_GRAPH.zh-CN.md)。

## 实现内容

| 部分 | 本轮变化 |
|---|---|
| Cube attention | 新增 `paged_decode_cube.asc`、`pspkv_mmad.h` 与直接 Mmad 编译入口；保留原有 Vector 算子 |
| 矩阵流水 | 256-token tile，L1 ND2NZ、L0A/L0B、Mmad QK、FP32 online softmax、Mmad PV、split merge |
| GQA 与分工 | 一个 KV head 服务一组 Q heads；任务坐标为 sequence/split/KV head；核心间划分上下文 tile |
| scale 处理 | K 的逐维 scale 折入 Q，K offset 作为 softmax 常数位移处理；V scale/offset 在 merge 恢复 |
| 搬运重叠 | QK 执行时准备 V；PV 执行时预取下一块 K；Vector 单侧校验页表并在错误时维持固定握手次数 |
| Graph 接入 | `pspkv_decode_opt.py` 新增可选 `engine="cube"`、`graph=True`，捕获 scatter、attention 和 merge |
| 元数据 | 直接读取 runner 的 NPU 长度、页表、slot；多 batch 屏蔽 slot=-1 的填充行，长度跨层共享 |
| 生命周期 | capture 前分配 scratch/workspace；保留输入与 KV 的引用；同一 bucket 检查地址稳定性；禁止提前释放已捕获资源 |

Cube 的矩阵输入为 FP16、累加为 FP32；INT8 KV 的整数转 FP16 在 Vector 上完成。
没有新增 Q/P 的 INT8 量化，也没有声称使用 INT8 Mmad。
这里仍通过**有界 GM tile**连接 Vector 和 Cube；不会生成整份历史 FP16 KV，但尚不是完全片上的流水。
每层预分配20 MiB scratch，28层约560 MiB，不能将 KV 元素减半理解为整个进程显存减半。

原有 `pspkv_decode.py`、`pspkv_mixed.py`、原生 attention 和历史测试默认保持原路径。
新功能需显式配置；`pspkv_mixed.py` 的逐页 FP16/INT8 选择尚未接入这套 serving graph。
本轮支持 FP16 Q、D=128、GQA=1–8、ND 静态 C8、单 token decode；CP/KV transfer、多 query decode、量化输出需另行适配。

## 测试条件和指标

- 硬件：910B3，64 GiB；完整模型主矩阵在物理卡4，接近128K与短输入 split 消融在卡1。
- 软件：CANN 9.0.0，torch 2.10.0+cpu 配合 torch-npu 2.10.0，vLLM 0.20.2+empty，vllm-ascend 0.20.2rc1。
- 模型计算：FP16；原生对照使用 FP16 KV，自定义路径使用 INT8 KV。没有改写原生 attention。
- 同一配置固定输入 token、32个输出、贪心生成、ignore_eos，关闭 prefix cache 和 chunked prefill；KV 内存预算一致。
- 原生、Vector、Cube 主对照均开启相同框架的 compile/Graph 配置；加载、编译、capture 与预热不计请求时间。
- 主矩阵测3轮取中位数；接近128K测2轮；短输入 split=1 对照在同一卡测5轮。
- C8 延续旧 fixture 的每通道固定0.0625 scale、零 offset，未使用校准 checkpoint。

TTFT 指 batch 中最早可见首 token 的时间。`prefill` 指到所有请求均产生首 token 的时间，
混合调度时包含先到请求的早期 decode；`decode` 是所有首 token 之后、不再包含 prefill 的后缀。
JSON还记录每请求TTFT、后缀实际token数和生成序列。各列分别取中位数，不保证严格相加。
这些是引擎墙钟阶段指标，未包含HTTP传输；不能将 `total - 最早TTFT` 当作高 batch 的纯 decode。

## 四类整模型负载

Qwen3-1.7B，每条输出32 token；此表所有自定义路径统一使用 splits=8。单位秒。
正的耗时降低表示快于同一配置的原生 FP16 Graph。

| B | 输入 | 路径 | TTFT | Prefill | Decode后缀 | 整请求 | 相对原生耗时降低 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 512 | 原生 FP16 Graph | 0.0507 | 0.0507 | 0.2226 | 0.2726 | — |
| 1 | 512 | INT8 Vector Graph | 0.0548 | 0.0548 | 0.1479 | 0.2076 | +23.83% |
| 1 | 512 | INT8 Cube Graph | 0.0541 | 0.0541 | 0.1586 | 0.2127 | +21.96% |
| 1 | 32768 | 原生 FP16 Graph | 1.4830 | 1.4830 | 0.2873 | 1.7759 | — |
| 1 | 32768 | INT8 Vector Graph | 1.4965 | 1.4965 | 0.4870 | 1.9832 | -11.67% |
| 1 | 32768 | INT8 Cube Graph | 1.5001 | 1.5001 | 0.4016 | 1.9020 | -7.10% |
| 8 | 512 | 原生 FP16 Graph | 0.0810 | 0.0810 | 0.2568 | 0.3378 | — |
| 8 | 512 | INT8 Vector Graph | 0.0821 | 0.0821 | 0.2427 | 0.3249 | +3.84% |
| 8 | 512 | INT8 Cube Graph | 0.0826 | 0.0826 | 0.2582 | 0.3406 | -0.83% |
| 8 | 32768 | 原生 FP16 Graph | 1.5054 | 12.1400 | 1.2625 | 13.4025 | — |
| 8 | 32768 | INT8 Vector Graph | 3.0262 | 13.3145 | 2.1822 | 15.4967 | -15.63% |
| 8 | 32768 | INT8 Cube Graph | 3.0455 | 13.4514 | 1.6784 | 15.1298 | -12.89% |

Cube 在 B=1、32K 的 decode 后缀比旧 Vector 降低17.5%，B=8、32K降低23.1%。
后者整请求只改善约2.4%，因为其余约13秒发生在 prefill 屏障之前，本轮没有优化这段执行。
短输入 Vector Graph 比 Cube Graph 更快，说明 Cube 不应成为所有配置的强制选择。

原始数据：[模型CSV](results/cube-graph-20261123/model-comparison.csv)、
[B8长输入Cube](results/cube-graph-20261123/model-cube-graph-b8-32768.json)、
[B8长输入原生](results/cube-graph-20261123/model-native-graph-b8-32768.json)。

## 短输入的 split 选择

另在物理卡1上，以 B=8、512输入、32输出，分别测试原生与 splits=1 的两种自定义路径，各5轮。
此组使用自己的原生控制，不能直接与卡4的微小时间差混为参数收益。

| 路径 | TTFT | Decode | 整请求 | 相对本组原生耗时降低 |
|---|---:|---:|---:|---:|
| 原生 FP16 Graph | 0.0818 | 0.2642 | 0.3460 | — |
| INT8 Vector Graph，splits=1 | 0.0817 | 0.2172 | 0.2989 | +13.62% |
| INT8 Cube Graph，splits=1 | 0.0829 | 0.2291 | 0.3119 | +9.85% |

短输入的过多 split 增加空任务、初始化和归并成本；长上下文仍需通过 split 提供并行度。
本轮没有实现动态 autotuner；调用方可显式选 splits，矩阵脚本支持 `--short-splits` 和 `--long-splits`。
数据见 [短输入split对照CSV](results/cube-graph-20261123/short-split1/model-comparison.csv)。

## 接近128K的整模型对照

Qwen2.5-1.5B，输入131032，输出32，splits=8，物理卡1，2轮。
模型配置上限131072，输入为输出和安全余量留出了空间，因此不是131072个输入token。

| 路径 | TTFT及Prefill | Decode | 整请求 | 相对原生耗时降低 |
|---|---:|---:|---:|---:|
| 原生 FP16 Graph | 13.2851 | 0.2837 | 13.5688 | — |
| INT8 Vector Graph | 13.3097 | 1.7183 | 15.0281 | -10.75% |
| INT8 Cube Graph | 13.2246 | 0.4001 | 13.6247 | -0.41% |

Cube 比旧 Vector 的 decode 降低76.7%、整请求降低约9.3%。
相对原生的整请求差约0.4%，应视为接近；decode 仍慢约41%，没有得到长上下文 decode 胜过原生的结论。
两条路径 prefill 均走原有实现，TTFT的小幅变化不能归因于 decode kernel。
这三种路径在本组两轮生成的token均一致；该输入高度重复，不代替长文任务评估。

数据见 [Cube](results/cube-graph-20261123/model-cube-graph-b1-131032.json)、
[Vector](results/cube-graph-20261123/model-vector-graph-b1-131032.json)、
[原生](results/cube-graph-20261123/model-native-graph-b1-131032.json)。
256K已完成下面的 attention 算子测试，未运行256K完整模型。

## Attention 单算子对照

下表为 D=128、8个 KV heads、GQA=2、splits=8。单位毫秒，Graph回放每轮10次，5轮取中位数。
原生FIA读对应的重建 FP16 KV，自定义两路读同一 INT8 KV；时延包括各路径自己的归并。

| B | 上下文 | Vector Graph | Cube Graph | 原生FIA FP16 Graph | Cube相对Vector耗时降低 |
|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.0308 | 0.0386 | 0.0290 | -25.3% |
| 1 | 32768 | 0.3983 | 0.3164 | 0.1069 | +20.6% |
| 1 | 131072 | 1.6890 | 1.1565 | 0.6044 | +31.5% |
| 1 | 262144 | 3.4418 | 2.2888 | 1.1050 | +33.5% |
| 16 | 512 | 0.1354 | 0.1619 | 0.0552 | -19.6% |
| 64 | 512 | 0.4705 | 0.5440 | 0.0977 | -15.6% |
| 16 | 32768 | 5.1016 | 3.7948 | 2.1844 | +25.6% |
| 8 | 131072 | 11.1501 | 7.3944 | 4.3117 | +33.7% |

更高GQA带来更多KV复用：4个KV heads、GQA=7时，B=16/32K的Vector为6.6071ms，Cube为2.0694ms，
降低68.7%；原生FIA仍只需1.1209ms。B=1/256K为4.1594→1.2180ms，降低70.7%，原生为0.5799ms。
不能把相对旧 Vector 的收益表述为胜过原生，也不能把 attention 时间表述为完整推理时间。

数据见 [算子CSV](results/cube-graph-20261123/attention-comparison.csv)、
[GQA2 JSON](results/cube-graph-20261123/matrix-pipeline-g2-s8.json)、
[GQA7 JSON](results/cube-graph-20261123/matrix-pipeline-g7-s8.json)。

## 消融与剩余瓶颈

在同一卡的独立消融中，B=16/32K保持同样的直接Mmad和tile配置，只开启V预取，
Cube由5.0812ms降为3.7907ms；B=8/128K由9.8297ms降为7.4100ms。
对应 [关闭V预取](results/cube-graph-20261123/matrix-card2-meta.json) 和
[开启V预取](results/cube-graph-20261123/matrix-card2-pipe.json)。
页表读取归并本身没有显著改善这组时延，不能将全部收益归因于减少标量页表读取。

硬件profile对 B=16/32K 的相同 kernel 采用 eager 执行，Level1 PipeUtilization，3个有效样本取中位数。
该runtime的Graph ACL flow解析不稳定，Graph时延使用不带profile的独立测试。

| 设备指标 | 旧Vector | Cube预取前 | Cube预取后 | 原生FIA FP16 |
|---|---:|---:|---:|---:|
| 主kernel设备时间，μs | 5069.5 | 5004.3 | 3933.8 | 2139.1 |
| AIV Vector time，μs | 3925.8 | 313.7 | 311.7 | 28.4 |
| AIC MAC time，μs | 0 | 172.9 | 172.9 | 194.8 |
| AIC MAC ratio | 0% | 3.5% | 4.5% | 9.4% |
| AIC Scalar ratio | 0% | 44.6% | 61.1% | 26.7% |
| AIC MTE2 ratio | 0% | 16.2% | 24.0% | 99.2% |

不同流水指标重叠，不能相加为100%，Scalar指标也不能直接解释成纯标量算术时间；同步等待会影响其解读。
profile确认 Mmad 确实运行，Vector计算量大幅下降，但Cube大部分时间没有持续执行MAC。
结合代码与预取消融，剩余重点是tile准备、GM桥接、L1/L0布局搬运和Cube/Vector逐tile握手，
不是“还没有调用Cube”。原生FIA的MTE2利用率高得多，读取更少INT8字节尚未转化成更高有效带宽。

当前一个AIV负责准备和softmax，另一个主要维持硬件握手；GQA=2时M维只使用16行中的2行。
后续可优先验证两个AIV的生产分工和更深的双缓冲，而不是继续增加拆分或只替换数据类型。
桥接增加的GM读写可能部分命中L2，是否真正减少HBM流量还需专门的带宽计数，不能仅按缓存元素字节数推定。

profile原始CSV保存在 `results/cube-graph-20261123/profiles-eager/` 和 `profiles-pipeline/`，
汇总见 [profile JSON](results/cube-graph-20261123/profile-summary.json)。

Graph与compile启用后，B=1/512的旧自定义Vector从eager的1.5053s降到0.2076s，
同组输出token一致。这里同时改变了compile与Graph，不能把全部差值归因于ACL Graph单一因素。
原生对照也开启了相同框架优化。

## 正确性与质量边界

- 新Cube数值验证：FP16/INT8两种缓存，GQA=1/2/4/8，独立K/V逐维scale、非零offset、随机分页、共享页、空长度和尾页。
  与FP64参考的最大绝对输出误差为0.0009765625；越界长度和中途非法物理页均返回受保护结果。
- Graph：固定地址后原地改变长度、页表、Q、K/V scale；联合writer测试改变slot、物理页和V，回放均观察到新值。
- 完整模型每个自定义Graph配置均记录28层capture绑定，证明没有静默回退stock attention。
- 原Vector回归：16个数值配置，覆盖ND/NZ32、64/128/256 page、不同GQA/splits，另含越界和动态长度Graph检查。
- CPU契约：12项测试、9项子测试通过；Ruff check、format check与shell语法检查通过。

主矩阵 B1/512、B1/32K、B8/512，Cube与同配置C8 Vector生成token一致；
B8/32K只有3/8条序列逐token一致，另外5条分别从第14、16或19个token开始分歧。
FP16概率与FP32累加的Cube路径与全Vector路径存在数值差异，这些分歧尚未通过任务集判定影响大小。
短输入splits=1的Cube与Vector则8/8条一致。

固定scale的Qwen3 C8输出仍有重复，与未量化原生输出不同；本轮未修复量化策略或完成NLL、PPL、长文QA评估。
所以短输入的速度收益是这套固定输出长度测试的性能结果，不能同时宣称无质量损失或可直接部署。

## 复测与文件位置

服务器隔离目录：`/root/zhang/pspkv-cube-graph-20261123/`，源码在 `source/`，库在 `assets/`，原始结果在 `results/`。
最终流水模型/算子数据使用 `libpspkv-pipe.so`；同源码清理后重建的默认入口是 `libpspkv-mmad.so`，
后者重新通过Cube、联合writer和旧Vector回归，并用于短输入split=1的完整模型对照。

`ordered-control/` 保留预取优化前的完整模型结果；`mixed-phase-pilot/` 中的旧阶段统计不作为纯decode数据。
缩小M维的实验未通过数值检查，未作为发布入口或有效性能结果；失败日志仍保留。
软件版本与源码/库哈希见 [environment.json](results/cube-graph-20261123/environment.json)。

运行步骤见 [实现说明中的服务器命令](CUBE_GRAPH.zh-CN.md#在服务器运行)。
矩阵结束自动输出对照表，也可单独汇总：

```bash
/workspace/pspkv-native-build/.venv/bin/python \
  /plugin/benchmarks/summarize_pspkv_cube_graph.py /results \
  --csv /results/model-comparison.csv --operators
```

上述命令在运行器的容器路径中执行。宿主机使用 `run_pspkv_cube_graph_matrix.sh` 自动调用相同汇总。
运行器仅使用指定空闲卡；本轮未停止其他服务，历史测试目录未覆盖。

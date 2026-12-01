# Cube 与 ACL Graph 解码实现和测试

新增路径为静态 C8 INT8 KV 的完整 decode attention 提供 Cube 与 ACL Graph 两个可选功能。
原有 Vector、原生 FP16、C8 FIA、混合页策略和历史测试脚本继续保留。
完整模型的性能收益与 attention 算子的收益分别测量；固定 scale 测试不代替量化质量认证。

## Cube 数据路径

```text
分页 INT8 KV → Vector UB tile → INT8 转 FP16 → 有界 GM tile
                                                   ↓
                     Cube L1 ND2NZ → L0A/L0B → Mmad QK
                                                   ↓
                     FP32 scores → Vector online softmax
                                                   ↓
                     FP16 probabilities → Cube Mmad PV
                                                   ↓
                     FP32 split 累积 → Vector merge → FP16 输出
```

`paged_decode_mmad256.asc` 使用 256-token tile，一块可以跨两个随机映射的128-token物理页。
每个 `(sequence, split, KV head)` 任务共享一组 query heads 的 KV，支持 GQA 1–8，D=128。
K 的 per-channel scale 折入 Q，V 的 per-channel scale 和 offset 在 merge 中恢复；
Q 和 P 不新增 INT8 量化，Cube 的输入为 FP16、累加为 FP32。

`pspkv_mmad.h` 显式执行 L1 搬运、LoadData、Mmad 与 Fixpipe，不使用 Matmul 高阶 API 的调度服务。
两条 Vector 子核和 Cube 的同步信号成对消费，空 split 直接输出中性统计量。
online softmax 使用整组 GQA 的向量归约和广播；QK 期间预取当前 V，PV 期间预取下一块 K。
页表校验由读取缓存的 Vector 侧负责；错误页填零并保持固定握手次数，避免另一侧等待失配。
邻近任务优先读取 ND 布局的相邻 KV heads。128-token 版本和首版 Matmul 原型作为消融对照保留。

这版仍有有界 GM tile 中转。其空间随核心数和 tile 大小变化，不随上下文长度增长；
它不是完全不经过 GM 的 Cube/Vector 链路，也不生成整份历史 FP16 KV。
Cube 不保证在所有长度、batch 和 GQA 下更快，短输入应对照 Vector 路径决定。

## Graph 的元数据和生命周期

`configure_optimized_decode` 新增两个参数，默认值保留旧行为：

```python
configure_optimized_decode(
    layer,
    max_batch=8,
    splits=8,
    fused_write=True,
    engine="cube",  # 或 "vector"
    graph=True,
)
```

必须先显式加载一个 decode 库和 writer 库，并在模型的 graph capture 之前配置各层。
新 decode 库已包含旧 Vector 算子，不能再同时加载另一个注册同名算子的旧 decode 库。
LLM 初始化完成后再用 `apply_model` 改类，不能替换已经捕获的原生图。
模型测试脚本在 `load_model` 返回后、graph capture 开始前启用所有 C8 层。

捕获时直接执行自定义 scatter、attention 与 merge，不回退 C8 FIA。
长度取自 runner 每步更新的 NPU int32 `seq_lens_gpu`，不捕获 CPU 列表的一次性拷贝。
页表、slot mapping 也使用 runner 的设备缓冲区；replay 只更新内容，不更换地址。
多 batch 用 slot=-1 屏蔽填充行的残留长度；这份设备长度每次 forward 只生成一次并跨层共享，
输出存储在 capture 前分配，避免为每层重复生成或重新分配。
workspace、scales、writer coefficients 在捕获前分配，各层保留图输入引用直至模型与图销毁。
Cube 每层额外预留20 MiB scratch；同一 workspace 不支持并发流复用。

当前主仓库 metadata 已有设备长度字段。针对 pinned v0.20.2 的测试脚本使用进程内 builder 子类补充这些字段，
不修改服务器安装的插件文件。prefix/chunked prefill 仍是原有路径；新增 serving graph 只支持 DecodeOnly。
CP、KV transfer、推测多 token decode 和量化输出需要另行适配，不能把混合页格式交给静态 C8 reader。
`pspkv_mixed.py` 的逐页 FP16/INT8 决策与 serving graph 不在本次 C8 接入范围内。

## 在服务器运行

下面使用独立结果目录。`SOURCE` 指向上传的源码，`RUN` 保存新库、JSON、日志和CSV；不覆盖历史测试。
运行器只使用指定空闲卡，不停止其他进程。默认镜像为 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，
使用已有 uv 环境 `/root/zhang/pspkv-native-build/.venv`。

```bash
SOURCE=/root/zhang/pspkv-cube-graph-20261123/source
RUN=/root/zhang/pspkv-cube-graph-$(date +%Y%m%d-%H%M%S)

# 编译默认256-token直接Mmad版本，随后进行数值与动态图重放检查。
bash "$SOURCE/benchmarks/run_pspkv_cube_graph.sh" --card 1 --run-dir "$RUN" build
bash "$SOURCE/benchmarks/run_pspkv_cube_graph.sh" --card 1 --run-dir "$RUN" verify
bash "$SOURCE/benchmarks/run_pspkv_cube_graph.sh" --card 1 --run-dir "$RUN" verify-legacy

# Attention算子矩阵，包含1/16/64 batch、512/32K/128K/256K上下文。
bash "$SOURCE/benchmarks/run_pspkv_cube_graph.sh" --card 1 --run-dir "$RUN" kernel \
  --iterations 10 --rounds 5

# 完整Qwen3-1.7B：B=1/8，输入512/32768，输出32。
# 分别测原生FP16 Graph、原生C8 Graph、自定义Vector Graph、自定义Cube Graph。
nohup bash "$SOURCE/benchmarks/run_pspkv_cube_graph_matrix.sh" \
  --card 4 --run-dir "$RUN" --rounds 3 \
  > "$RUN.matrix.log" 2>&1 < /dev/null &
```

矩阵完成后自动在终端输出模型对照表，并保存 `results/model-comparison.csv`。
相同目录已有非空JSON时会跳过；需要复测时使用新的 `RUN`。
矩阵默认 short/long 都用 splits=8。短输入可指定 `--short-splits 1`；
使用新的 `RUN` 与对应原生对照一起测试，避免复用旧 splits=8 的结果。
旧 C8 fixture 默认使用固定0.0625 scale；若要评估部署质量，需使用校准的 C8 checkpoint 和相应激活方式。

可以只运行一个模型配置：

```bash
bash "$SOURCE/benchmarks/run_pspkv_cube_graph.sh" --card 4 --run-dir "$RUN" \
  --activation-fixture /root/zhang/pspkv-decode-20261113/assets/pspkv_int8_patch.py \
  model --engine cube --graph --input 32768 --batch 1 --rounds 3 \
  --kv-bytes 8589934592 --output /results/cube-one-case.json
```

复现 B=8 短输入的 split=1 对照（原生、Vector、Cube 各5轮）：

```bash
RUN=/root/zhang/pspkv-short-split1-$(date +%Y%m%d-%H%M%S)
bash "$SOURCE/benchmarks/run_pspkv_cube_graph.sh" --card 1 --run-dir "$RUN" build
bash "$SOURCE/benchmarks/run_pspkv_cube_graph_matrix.sh" \
  --card 1 --run-dir "$RUN" --shapes 8x512 --short-splits 1 \
  --modes native-graph,vector-graph,cube-graph --rounds 5
```

接近128K的整模型需换用现有 `Qwen2.5-1.5B`，模型配置上限131072。
在上面的单配置命令中增加 `--model /models/Qwen2.5-1.5B`，使用 `--input 131032 --batch 1`，
为32个输出和8个安全token留出空间。256K目前仅完成独立attention测试。

## 指标与正确性

模型请求不计加载、编译、graph capture和预热时间，固定输入token与生成长度，关闭prefix cache。
`ttft_seconds` 是该 batch 最早可见首 token 的时间，JSON还保存每个请求的TTFT。
`prefill_seconds` 是到所有请求均产生首 token 的墙钟时间；调度混合执行时包含先到请求的早期decode。
`decode_seconds` 是所有首 token 之后、不再有prefill的后缀时间，并保存该阶段实际生成token数。
它们是引擎墙钟阶段指标，不是独占GPU kernel时间，不能用首请求TTFT从batch总时间中简单扣出纯decode。

算子测试以相同的实际缓存内容对照 FP64 attention，覆盖独立K/V scale、非零offset、
随机物理页、共享前缀、空序列、非法长度和非法页。
Graph重放时改变长度、页表、Q、K/V scale；writer联合检查还改变slot、物理页和V输入。
另有CPU契约测试检查设备长度来源、padding和workspace生命周期。
算子输出误差与未量化模型的质量差距是不同指标；生成token一致也不能代替任务准确率或NLL。

## 文件

| 文件 | 作用 |
|---|---|
| `paged_decode_cube.asc` | Cube与Vector数据交换、GQA online softmax、Torch/Meta注册 |
| `pspkv_mmad.h` | L1/L0矩阵布局、QK/PV Mmad、硬件同步 |
| `paged_decode_mmad.asc` | 128-token直接Mmad消融入口 |
| `paged_decode_mmad256.asc` | 256-token直接Mmad入口 |
| `vllm_ascend/attention/pspkv_decode_opt.py` | 可选Cube/Graph、稳定设备元数据与资源保留 |
| `bench_pspkv_cube_graph.py` | 算子正确性、Graph变更、性能、可选Level1 profiler |
| `bench_pspkv_graph_vllm.py` | 在捕获前配置各层的完整模型测试 |
| `run_pspkv_cube_graph_matrix.sh` | 四类模型负载、可恢复运行、终端表格 |
| `summarize_pspkv_cube_graph.py` | 独立汇总模型与算子数据 |

实测结果见 [Cube与Graph测试报告](CUBE_GRAPH_REPORT.zh-CN.md)。

# Ascend 910B3 上 vLLM ACL Graph 推理时间线（Qwen3-1.7B，B=1，512 in / 32 out）

## 1. 目的与结论

本次实验回答两个问题：

1. 在 910B3 上，vLLM 的 graph 模式（Ascend 侧实际是 **ACL Graph**，vLLM 统一叫 CUDA graph）对 batch=1、512 输入、32 输出到底有多少收益？
2. 用 `torch_npu.profiler` 生成 `trace_view.json` 后，在 MindStudio Insight 的时间线上应该看什么、能看到什么？

**核心结论：**

- 同一个请求，graph 模式总墙钟 **713.9 ms**，eager 模式 **2118.4 ms**，graph 约 **3.0×** 加速。
- 两者的设备 kernel 总时间几乎一样（graph 170.9 ms，eager 163.2 ms），说明 graph 的收益几乎全部来自**减少 host/launch/同步开销**，不是 kernel 变快。
- graph 模式下单个 decode token 仍然要 **20.8 ms 墙钟**，其中设备 busy 只有 **5.0 ms**，约 **15.8 ms/token 是等待/空转**；eager 则约 61.5 ms/token 空转。graph 把空转从 61.5 ms 压到 15.8 ms，但没有消灭它。
- 时间线里可以看到 vLLM 采用 **PIECEWISE ACL Graph**：`aclmdlRIExecuteAsync` / `MODEL_EXECUTE` 约 **899 次**（≈ 28 层 × 32 步），不是整个模型一次 replay；因此每层仍有 host 侧 graph replay 与调度间隙。
- 设备侧算子结构没变：graph 的 `MatMulV2` 占 66.0%，`FusedInferAttentionScore` 12.5%，`RmsNorm` 8.6%；优化重点仍是 MatMul/attention，不是通信。

## 2. 实验条件

| 项 | 值 |
|---|---|
| 机器 | worker03，8×Ascend 910B3，CANN 9.0.0，驱动 25.3.rc1 |
| 卡 | 物理卡 7（容器内 `ASCEND_RT_VISIBLE_DEVICES=0`） |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.20.2rc1`（vLLM 0.20.2 + vllm-ascend 0.20.2rc1） |
| 模型 | `/models/Qwen3-1.7B`，FP16，TP=1 |
| 请求 | batch=1，输入 512 token，输出 32 token，greedy，ignore_eos |
| 关键参数 | `enforce_eager=False`（graph）/ `True`（eager）；`max_model_len=552`；`max_num_seqs=1`；`block_size=128`；`kv_cache_memory_bytes=2 GiB`；关闭 prefix caching 与 chunked prefill |
| 采集 | `torch_npu.profiler`，NPU+CPU，ProfilerLevel.Level1；先 warmup 2 次（eager 1 次），再 profile 1 次请求 |
| 图捕获 | 日志：`Capturing CUDA graphs (mixed prefill-decode, PIECEWISE)`；`[acl_graph.py:199] Replaying aclgraph` |

复现脚本：`ascend/eval_mixed/profile_graph_1p7b.py`；远端副本 `/root/zhang/pspkv-graph-profile-20261119/profile_graph_1p7b.py`。

## 3. 总时间对比

`step_trace_time.csv`（单位 µs）：

| 模式 | Stage | Computing | Free | 说明 |
|---|---:|---:|---:|---|
| ACL Graph | 716,729.75 | 170,914.72 | 545,815.30 | profiler 下 32 token |
| Eager | 2,121,908.00 | 163,254.17 | 1,958,653.83 | profiler 下 32 token |

按请求墙钟：

| 模式 | profile 单请求墙钟 | 总设备 busy | 设备 busy 占比 |
|---|---:|---:|---:|
| ACL Graph | 719.1 ms | 170.9 ms | 23.9% |
| Eager | 2124.9 ms | 163.2 ms | 7.7% |

> 注：profile 会引入额外开销；未开 profiler 时 graph warmup 请求墙钟 566.1 ms。这里用同一 profiler 下的 graph/eager 对比，口径一致。

## 4. 每步时间线

把 `_compute_slot_mapping_kernel` 作为每个 model execute 的起点，从 `kernel_details.csv` 聚合出 32 步（step 0 为 prefill，step 1..31 为 decode）：

| 模式 | prefill 墙钟 | prefill 设备 busy | decode 平均墙钟 | decode 平均 busy | decode 平均空转 |
|---|---:|---:|---:|---:|---:|
| ACL Graph | 67.9 ms | 16.0 ms | 20.8 ms | 5.0 ms | 15.8 ms |
| Eager | 65.7 ms | 15.8 ms | 66.2 ms | 4.8 ms | 61.5 ms |

- graph 的 decode 墙钟从 66.2 ms/token 降到 20.8 ms/token，约 **3.2×**。
- 设备 busy 仍是约 5.0 ms/token，和 eager 的 4.8 ms/token 基本相同。
- graph 不是“零开销”：每 token 仍有 15.8 ms 的 gap，时间线上表现为 28 次 graph replay 之间的 host/调度空隙，以及采样/输出处理。

图像：`timeline.png`（同一目录）。

## 5. 算子结构（graph 模式）

`op_statistic.csv` 前 10：

| 算子 | Core Type | Count | Total Time (µs) | 占比 |
|---|---|---:|---:|---:|
| MatMulV2 | AI_CORE | 3616 | 112,806.5 | 66.00% |
| FusedInferAttentionScore | MIX_AIC | 896 | 21,384.3 | 12.51% |
| RmsNorm | AI_VECTOR_CORE | 1824 | 14,702.8 | 8.60% |
| AddRmsNormBias | AI_VECTOR_CORE | 1792 | 4,699.2 | 2.75% |
| SwiGlu | AI_VECTOR_CORE | 896 | 3,877.0 | 2.27% |
| `_compute_slot_mapping_kernel` | AI_VECTOR_CORE | 32 | 3,856.3 | 2.26% |
| `_triton_rope_1` | AI_VECTOR_CORE | 868 | 3,069.6 | 1.80% |
| ReshapeAndCacheNdKernel | AI_VECTOR_CORE | 896 | 2,221.7 | 1.30% |
| `_triton_rope` | AI_VECTOR_CORE | 28 | 964.5 | 0.56% |
| ArgMaxV2 | AI_VECTOR_CORE | 32 | 609.9 | 0.36% |

graph 和 eager 的算子总数/次数几乎一致（如 MatMul 都是 3616 次、FIA 都是 896 次、RmsNorm 都是 1824 次），进一步说明收益来自 launch 方式而不是算子实现。

## 6. MindStudio Insight 查看方法

**当前环境没有安装 MindStudio Insight**：Windows 的 Program Files/AppData 下没有找到，远端只有 `msprof` / `msserviceprofiler` 命令行工具，没有 GUI。因此我没有伪造 GUI 截图；真实 trace 已经生成，可按下面步骤在任一台装了 MindStudio Insight 的机器上打开。

产物：

- 本地（WSL）：`ascend/results/2026-11-19-graph-profile/raw/trace_view.json`（27 MB，graph）
- 本地（WSL）：`ascend/results/2026-11-19-graph-profile/eager-raw/trace_view.json`（60 MB，eager）
- 远端：`/root/zhang/pspkv-graph-profile-20261119/out/graph/996f67fe3158_1_20261119041350863_ascend_pt/ASCEND_PROFILER_OUTPUT/`
- 远端：`/root/zhang/pspkv-graph-profile-20261119/out-eager/eager/1842f082e40c_1_20261119041702795_ascend_pt/ASCEND_PROFILER_OUTPUT/`

打开步骤：

1. 打开 MindStudio Insight，选择 **Import / Open Profiling Data**。
2. 选择 `trace_view.json`；如果工具要求目录，选择整个 `ASCEND_PROFILER_OUTPUT` 目录。
3. 左侧勾选 **Ascend Hardware**（NPU stream/kernel）和 **Python / CANN**（host 侧）。
4. 在搜索框依次输入：
   - `aclmdlRIExecuteAsync`：graph replay 的 host 调用，约 899 次；
   - `MODEL_EXECUTE`：每次 model execute 的标记，约 899 次；
   - `FusedInferAttentionScore`：每层 attention；
   - `MatMulV2`：占比最高的算子。
5. 框选第一个 decode token（step 1）：应看到 28 组 graph replay，每组之间有明显空白；把鼠标放在空白处看 gap，对应本文的 15.8 ms/token。
6. 对照 `step_trace_time.csv` 的 Computing/Free，以及 `kernel_details.csv` 的 `Start Time(us)`/`Duration(us)`，可以量化每个 gap。

如果只想命令行复现，用：

```bash
python -u /work/profile_graph_1p7b.py --output /work/out
# 生成 /work/out/graph/*/ASCEND_PROFILER_OUTPUT/trace_view.json
```

## 7. 解释与限制

1. **graph 的收益是 host 侧，不是 kernel 侧。** 设备 busy 几乎不变，eager 的 1.96 s Free 被压到 0.55 s。
2. **PIECEWISE 仍留有 15.8 ms/token 的 gap。** trace 中每 token 约 28 次 `aclmdlRIExecuteAsync`，对应 28 层；这不是“一次 replay 跑完整个模型”，所以 host 仍要逐层提交。要进一步压，需要减少 replay 次数（整图/更多层合并）、减少 Python 侧逐 token 调度，或把 sampling/输出处理移出关键路径。
3. **batch=1 时 device busy 只有 23.9%。** 对延迟敏感的单请求，继续优化 kernel 的边际收益有限；先压 host gap 更划算。
4. **本实验只覆盖一个模型、一张卡、一个请求。** 不同模型层数、graph capture 模式、vLLM 版本会改变 replay 次数和 gap；结论应作为该配置下的实测，不外推到所有 Ascend 场景。
5. **MindStudio 截图未提供**，因为环境没有安装 GUI；`trace_view.json` 是可被 MindStudio Insight 直接导入的原始 trace，不是二次加工的 CSV。

## 8. 产物清单

| 文件 | 内容 |
|---|---|
| `REPORT.zh-CN.md` | 本报告 |
| `timeline.png` | graph vs eager 的 per-step 墙钟/设备 busy 图 |
| `timeline.json` | 32 步的墙钟、busy、kernel 数 |
| `raw/step_trace_time.csv` | graph 的 Stage/Computing/Free |
| `raw/op_statistic.csv` | graph 算子统计 |
| `raw/kernel_details.csv` | graph 每个 kernel 的起止时间与引擎时间 |
| `raw/trace_view.json` | graph 原始 trace（MindStudio 导入用） |
| `eager-raw/*` | eager 对照的同类文件 |

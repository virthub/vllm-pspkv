# 最新 Cube + ACL Graph 代码的单请求 profiling

## 1. 结论

在同一个 Qwen3-1.7B、B=1、512 输入 / 32 输出、910B3 的请求上，对最新 `vllm-ascend-decode` 的
`engine=cube, graph=True` 与原生 FP16 `graph=True` 各采了一条 NPU Level1 全量 trace：

| 模式 | prefill | decode（31 step） | total | decode/token |
|---|---:|---:|---:|---:|
| Cube Graph（自研 `CubePaged`） | 66.196 ms | 163.473 ms | **229.669 ms** | **5.27 ms** |
| Native FP16 Graph（FIA） | 62.987 ms | 282.295 ms | **345.282 ms** | **9.11 ms** |
| Cube 相对 native | +5.1% | **-42.1%** | **-33.5%** | **-42.1%** |

结论：

1. **最新 cube + graph 路径确实被 graph capture 并执行**：31 个 decode step 对应 31 次
   `MODEL_EXECUTE`；decode 段出现 868 次 `CubePaged`，正好等于 28 层 × 31 step；另有 868 次
   `MergeDecode`。没有出现 decode 回退到原生 FIA。
2. **收益几乎全部在 decode**：decode 从 282.3 ms 降到 163.5 ms（-42.1%）；prefill 反而慢 3.2 ms
   （+5.1%，属于同量级波动，且 cube 的 prefill 仍走原生 FIA，未做 prefill 优化）。
3. **graph 本身不是全部原因**：两条 trace 都开了 graph，差距来自 decode 后缀的 Cube 化 kernel +
   融合 merge；graph 消掉的是 host gap，Cube 化降低的是单层 decode 的 Vector 计算时间。
4. **profiler 会放大绝对时间**：这次 profiled total 229.7 / 345.3 ms，高于未加 profiler 的
   `CUBE_GRAPH_REPORT`（Cube 212.7 ms / native 272.6 ms），但相对趋势一致（profiled 1.50×，
   未 profiled 1.28×）。做性能结论以未 profiler 的 benchmark 为准，trace 用来看结构。

## 2. 实验条件

| 项 | 值 |
|---|---|
| 模型 | Qwen3-1.7B，28 层，16 q heads / 8 kv heads，head_dim 128 |
| 设备 | Ascend 910B3，物理卡 4 |
| 软件 | vLLM 0.20.2 + vllm-ascend 0.20.2rc1，CANN 9.0.0 |
| 请求 | batch=1，input=512 token，output=32 token（31 个 decode step） |
| 执行 | `graph=True`（ACL Graph），`splits=8`，KV 4 GiB，prefix caching / chunked prefill 关闭 |
| 采集 | `torch_npu.profiler`，CPU+NPU，Level1，`AiCMetrics.PipeUtilization`，只 profile `rnd=0` 的完整请求 |
| 轮次 | warmup 1 次 + profiled 1 次（`rounds=1`） |

命令入口（容器内）：

```bash
# Cube Graph
python benchmarks/bench_pspkv_graph_vllm.py \
  --engine cube --graph --input 512 --output-tokens 32 \
  --batch 1 --splits 8 --rounds 1 \
  --profile-dir /results/profile --output /results/model.json

# Native FP16 Graph
python benchmarks/bench_pspkv_graph_vllm.py \
  --engine native --graph --input 512 --output-tokens 32 \
  --batch 1 --splits 8 --rounds 1 \
  --profile-dir /results/profile --output /results/model.json
```

远端 run 目录：`/root/zhang/pspkv-cube-graph-profile-20261123-2`。

## 3. Trace 结构证据

### 3.1 Cube Graph

- `MODEL_EXECUTE`：31 次（每个 decode step 一次 graph replay）。
- `CubePaged`：868 次（28 层 × 31 step），总耗时 23.220 ms，约 0.75 ms/step。
- `MergeDecode`：868 次，总耗时 4.117 ms，约 0.13 ms/step。
- 因此 decode 段每 step 的 attention 主体约 0.88 ms；剩余主要是 28 层 MatMul / RmsNorm / MLP。
- `step_trace_time.csv` 只有一行汇总：Stage 227.907 ms，Computing 177.063 ms，Free 50.844 ms。
  - Computing 占 77.7%，Free 22.3%；说明 graph 下仍有约 50.8 ms 的整芯片空档。
- 顶层 kernel：`MatMulV2` 3616 次 / 111.636 ms；`CubePaged` 23.220 ms；`RmsNorm` 1824 次 /
  10.737 ms；`AddRmsNormBias` 4.782 ms；`MergeDecode` 4.117 ms；`SwiGlu` 3.680 ms。
- Cube trace 中另有 28 次 `FusedInferAttentionScore`，对应 prefill 的 28 层原生 FIA，不是 decode。

### 3.2 Native FP16 Graph

- `MODEL_EXECUTE`：31 次，graph replay 正常。
- decode attention 走 `npu_fused_infer_attention_score` / `FusedInferAttentionScore`，没有
  `CubePaged` / `MergeDecode`。
- 原生 trace 的 `kernel_details.csv` / `step_trace_time.csv` 未生成，profiler 停采时有
  `Stop profiler while current state is RECORD` 警告；但 `trace_view.json` 完整（122,935 个事件），
  MindStudio 可正常打开。因此 native 侧只用请求级墙钟，不用 kernel CSV。
- native 的 X 事件总时长约 1176.6 ms，包含 host/device 重叠，不能与 345.3 ms 的请求墙钟直接相加。

### 3.3 和 MindStudio 对应

- 时间轴上每个 decode step 是一组重复的短促 kernel 簇；31 组对应 31 个 token。
- `Ascend Hardware` 是真实 NPU kernel 泳道；`CANN` 是 host 侧 ACL/CANN 调用；`Python` 是 host
  Python 线程；`Overlap Analysis` / `NPU Metrics` 用于看重叠与利用率。
- 点某个蓝色 kernel，底部 `Slice Detail` 会显示算子名、起止时间、stream、duration。
- 不要按泳道时长直接相加：graph 下 host/device 有重叠，且 profiler 的 X 事件会包含 wrap。

## 4. 解读

1. **Cube 化把 decode 的 Vector 瓶颈降下来了。** 原版自研 decode 的 QK/PV/softmax 全在 Vector，
   batch1 还能靠“只跑一个 token”掩盖；但 decode 每 step 要跑 28 层，Vector 串行累计后成为瓶颈。
   新 kernel 用 Mmad/Cube 做 QK^T 和 PV，attention 主体降到约 0.88 ms/step。
2. **Merge 也进了 graph。** 868 次 `MergeDecode` 说明跨 rank/分块的 merge 是 decode 后缀的一部分，
   不是每步在 Python 里单独 launch；这与 `pspkv_decode_opt` 的 `graph=True` 捕获 scatter/attention/
   merge 的设计一致。
3. **prefill 没有变快。** cube 的 prefill 仍走原生 FIA，66.2 vs 63.0 ms 的差异更像 profiler 噪声；
   如果目标是端到端继续降，prefill 需要单独优化（当前收益都在 decode）。
4. **graph 仍留有 host gap。** Cube 的 Stage 中 Free 50.8 ms（22.3%），说明 31 次 replay 之间仍有
   空档；下一步可以看 replay 是否连续、是否有每 step 的 Python/同步开销，而不是只盯 kernel 时间。
5. **不能把这次 profiled 的 1.50× 当成线上收益。** profiler 会改变调度和频率；线上应使用
   `CUBE_GRAPH_REPORT` 的 1.28×（212.7 vs 272.6 ms），并按 B8/32K 场景分别看。

## 5. 局限

- 只有 1 个请求、1 条 profiled trace；没有 B8、32K、128K 的 trace。
- Native trace 缺 kernel CSV，无法做同口径的 kernel 级拆分；两边只在请求级墙钟上可比。
- profiler 自身开销使绝对时间偏高；相对比例也可能被放大。
- Cube 的 prefill 未优化，当前结论只适用于 decode 后缀。
- 未验证质量/数值；本 profiling 只回答“时间花在哪”，不证明精度。

## 6. 产物

- 报告：`ascend/results/2026-11-23-cube-graph-profile/REPORT.zh-CN.md`
- 对比图：`ascend/results/2026-11-23-cube-graph-profile/profile-compare.png`
- Cube trace：`ascend/results/2026-11-23-cube-graph-profile/profile/cube-graph-b1-ctx512/*/ASCEND_PROFILER_OUTPUT/`
- Native trace：`ascend/results/2026-11-23-cube-graph-profile/profile/native-graph-b1-ctx512/*/ASCEND_PROFILER_OUTPUT/`
- Windows 导入副本：
  `C:\Users\zmh\Downloads\pspkv-traces\latest\cube-graph-b1-ctx512.json`、
  `C:\Users\zmh\Downloads\pspkv-traces\latest\native-graph-b1-ctx512.json`
- MindStudio：两条 trace 均已导入当前实例的 Data Manager（位于旧 graph/eager 条目之后；`latest/cube-graph-b1-ctx512.json` 与 `latest/native-graph-b1-ctx512.json`），可直接单击条目切换。MindStudio 顶部的 trace 窗口跨度分别是 cube 489.5 ms、native 553.8 ms，包含 profiler 的 host 采集窗口，不是请求墙钟；请求级时间以本文第 1 节为准。

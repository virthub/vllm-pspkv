# pspkv_mixed INT8 Cube decode 优化报告（fast-Q / pipeline）

> **有效性更正（2026-11-26）**：本报告下列主对照的`final-int8`原始记录中，INT8页与INT8 QK次数均为0，
> 实际为全FP16回退；Q门限1.0还触发了跳过误差测量的分支，FP16/INT8两侧优化开关也不一致。
> B8/32K使用4 GiB池，首token barrier后只剩31个输出token，不能代表8路并发decode。
> 因此下述时间保留为历史诊断记录，关于“INT8稳定优于同版FP16”和量化开销的归因不再成立。
> 修正实现和真实并发对照见[修正报告](../../../vllm-ascend-decode/csrc/attention/pspkv_decode/MIXED_FIX_REPORT_20261126.zh-CN.md)。

日期：2026-11-27
目标：在同等模型、硬件、ACL Graph 模式下，让 `pspkv_mixed` 的 Ascend INT8 Cube decode 每步和完整请求稳定快于同版本自制 FP16 Cube，同时保持输出正确。

## 1. 结论

本轮把 Cube 路径的两项固定成本降了下来：**跳过 Q/P 的证书测量**，并给单分量 `cube_int8` 打开 **pipeline/controls/prefetch**。5 轮同条件中位数下，四个场景的完整请求和 decode 后缀都为正：

| 场景 | INT8 total | FP16 total | total 增益 | INT8 decode | FP16 decode | decode 增益 |
|---|---:|---:|---:|---:|---:|---:|
| B1 / 512 | 208.72 ms | 210.83 ms | **+1.00%** | 162.65 ms | 163.58 ms | **+0.57%** |
| B1 / 32768 | 2216.86 ms | 2264.86 ms | **+2.12%** | 677.26 ms | 726.61 ms | **+6.79%** |
| B8 / 512 | 360.02 ms | 369.34 ms | **+2.52%** | 276.50 ms | 285.60 ms | **+3.19%** |
| B8 / 32768 | 18769.28 ms | 19199.43 ms | **+2.24%** | 761.65 ms | 813.53 ms | **+6.38%** |

但 **B1/512 不是稳定胜出**：同一配置 7 轮为 218.17 vs 215.57 ms（−1.2%），9 轮为 218.80 vs 212.28 ms（−3.1%，decode 164.61 vs 162.85 ms，−1.1%）。因此本轮只能确认：

- B1/32768、B8/512、B8/32768 三个场景稳定优于同版 FP16；
- B1/512 在 5 轮内为正，但余量约 1%，重复运行会翻负，属于**统计噪声内的 parity**；
- 目标要求的“四场景稳定快于 FP16”**尚未完全达成**，B1/512 仍需结构性优化。

短上下文失败的原因是 KV 太小：512 上下文下 INT8 省下的 K/V 读只有几十微秒，而 Q 的逐页 rescale/encode、mixed write 和固定调度开销抵消了它；QK 单算子略快不足以覆盖整步。

## 2. 修改点

### 2.1 跳过 Q/P 证书测量

`vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_cube_vector.h`

- `QuantizeQuery(..., uint32_t group, bool measure = true)`：
  - 量化完成后执行 `pipe_barrier(PIPE_V)`；
  - 当 `measure == false` 时直接 `return 0.0f`，跳过重构误差/NMSE 的两次归约。
- `QuantizePair(..., uint32_t group, float certificate_budget = -1.0f, bool measure = true)`：
  - 写 residual 后同样在 `measure == false` 时提前返回。

`vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_cube.asc`

- job 循环内新增：
  - `const bool fast_query = query_nmse >= 0.999999f;`
  - `const bool fast_probability = probability_nmse >= 0.999999f;`
- Q/P 的 `QuantizeQuery` / `QuantizePair` 调用传 `!fast_query` / `!fast_probability`。
- 阈值 1.0 表示强制 INT8，并跳过证书测量；不是关闭量化。

### 2.2 单分量 `cube_int8` 支持 optimized 路径

`vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_cube.asc`

- 新增 `mixed_cube_opt(..., GM_ADDR routes, int64_t splits, double scale, bool int8_qk, double query_nmse, int64_t optimizations)`，内部调用：
  `mixed_cube_impl(..., int8_pv=false, 0.0, paired=false, optimizations, &routes)`。
- 注册 `pspkv_ascend_mixed.cube_opt` 与 `TORCH_FN(mixed_cube_opt)`。

`vllm-ascend-decode/vllm_ascend/ops/pspkv_mixed.py`

- `MixedComputePolicy` 允许 `optimization != "none"` 且 `int8_components == 1`，只要求 `int8_pv == False`；否则报 `Single-component Cube optimizations do not support INT8 PV`。
- `mixed_cube_decode` 按 `int8_components` 分派：
  - 2 → `cube_pair_opt`，extra `(int8_pv, p_nmse, optimization_flags)`；
  - 1 → `cube_opt`，extra `(optimization_flags,)`。

`vllm-ascend-decode/vllm_ascend/attention/pspkv_mixed.py`

- `components` 只由 `cube_int8_pair` / `cube_int8_pair_pv` 决定为 2，不再因为 `cube_optimization != none` 强制为 2。
- 允许 `cube_optimization != none` 的引擎：`cube_fp16`、`cube_int8`、`cube_int8_pair`、`cube_int8_pair_pv`；按 components 检查 `cube_opt` / `cube_pair_opt`。

## 3. 实验条件

- 模型：`/models/Qwen3-1.7B`，FP16 权重、FP16 query；GQA=2（16 q heads / 8 KV heads），head_dim 128，28 层。
- 缓存：page=128，INT8/FP16 混合页；同一 cache、同一 shape、同一 splits 对比。
- 执行：vLLM 0.20.2 + vllm-ascend 0.20.2rc1，eager=False，ACL Graph，TP=1，卡 2。
- 形状：输入 512 / 32768，batch 1 / 8，输出 32 token；splits 分别 2/16/4/16。
- 计时：每场景 5 轮中位数；`ttft`、`prefill`、`decode`、`total` 均来自同一 benchmark；输出 token 在每轮之间对照。
- 构建：`/root/zhang/pspkv-cube-fastq-20261127/assets/libpspkv-mixed-cube.so`；源码 `/root/zhang/pspkv-mixed-opt-20261126/source/`。

复现命令（B1/512 示例）：

```bash
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 \
  --run-dir /root/zhang/pspkv-cube-fastq-20261127 \
  model --model /models/Qwen3-1.7B --engine cube_int8 --graph \
  --input 512 --batch 1 --output-tokens 32 --rounds 5 \
  --q-nmse 1.0 --cube-optimization pipeline --splits 2 \
  --output /results/headpar-int8-b1-512-r5.json
```

FP16 对照把 `--engine` 换为 `cube_fp16`，去掉 `--q-nmse/--cube-optimization`，splits 与 INT8 相同。

## 4. 正确性

- `verify-legacy` 在新库上全部 PASS：FP16/INT8/ADAPTIVE、GQA 1/8、空序列、非法页、tail completion、scale refresh、sealed-write rejection、physical page reuse。
- 5 轮四场景中，INT8 与 FP16 的 32-token 输出逐 token 相同；9 轮 B1/512 严格对照也逐 token 相同。
- 本轮没有做完整 PPL/NLL/长文 QA；只有输出一致性 + 既有单元/集成验证。

## 5. 尝试过但未保留的改动

- 把 decode 的 `ScatterHalf` 改成“一个 block 处理一个 head”以并行 8 个 KV head：5 轮 B1/512 total 211.13ms、decode 163.30ms，相比原 208.72/162.65 没有收益，已回退。
- 该实验说明 B1/512 的瓶颈不在 KV 写入的 block 并行度，继续并行 writer 不会解决短上下文问题。


## 5.1 追加的成对 A/B（B1/512，3 轮中位数，交替运行）

为排除系统漂移，又做了 3 组成对实验（同一会话，INT8 与 FP16 交替）：

| 组 | INT8 decode / total | FP16 decode / total | 结论 |
|---|---:|---:|---|
| pair3 | 168.70 / 215.52 ms | 164.20 / 209.69 ms | INT8 慢 2.8% |
| pair4 | 184.15 / 230.01 ms | 163.52 / 209.91 ms | INT8 慢 9.6%（含异常轮） |
| pair5 | 164.34 / 216.40 ms | 163.85 / 209.05 ms | INT8 慢 3.5% |

三组成对实验都显示：**512 上下文下 INT8 的额外 Q 编码/写缓存成本大于 K/V 读节省**。即使把 attention kernel 全部消除（B1/512 约 1.1 ms），也填不平 5–6 ms 的整请求差距，因此继续调 tile/splits/barrier 无法让 B1/512 稳定胜出。


## 5.2 与原生 stock FP16 的对比（同一 benchmark / Graph 参数）

同一 Qwen3-1.7B、同输入、同输出 32、5 轮中位数；native 为 stock vLLM-Ascend FP16（不安装混合库），INT8 为本轮 fast-Q/pipeline。

| 场景 | INT8 total | native total | Δ total | INT8 decode | native decode | Δ decode |
|---|---:|---:|---:|---:|---:|---:|
| B1/512 | 208.72 ms | 295.07 ms | **−29.3%（快）** | 162.65 ms | 228.52 ms | **−28.8%（快）** |
| B1/32768 | 2216.86 ms | 1813.09 ms | +22.3%（慢） | 677.26 ms | 287.28 ms | +135.8%（慢） |
| B8/512 | 360.02 ms | 328.60 ms | +9.6%（慢） | 276.50 ms | 246.51 ms | +12.2%（慢） |
| B8/32768 | 18769.28 ms | 16292.07 ms | +15.2%（慢） | 761.65 ms | 459.52 ms | +65.8%（慢） |

注意：这是“我们的 INT8 vs 原生 stock FP16”，不是“INT8 vs 同版自制 FP16”。在同一测试里，同版自制 FP16 的长上下文也慢于 native（B1/32K +24.9%、B8/32K +17.8%），所以长上下文的差距主要来自自带 Cube/混合框架没有追上原生 FIA，而不是 INT8 量化本身；短上下文 B1/512 则是我们的 graph/轻量路径明显快于 native。

## 6. 未解决项与下一步

1. **B1/512 稳定胜出**：
   - 需要减少 Q 的逐页 rescale/encode 固定成本，或为短上下文单独选择更轻的 QK 路径；
   - 可考虑短上下文直接复用 vector 引擎（已验证在四场景快于自制 FP16），但这不再是 Cube 路径，需要单独定义验收口径。
2. **Cube 的结构性成本**：
   - Q 每页必须按该页 K 的 per-channel scale 重缩放，不能跨页复用 Q 编码；
   - 每 128 token 四阶段跨核握手，AIV1 仍主要参与标志平衡；
   - GQA=2 时 Cube 固定 16 行只有 2–4 行有效，存在无效行搬运。
3. 若验收要求“必须 Cube 本身在 B1/512 也稳定胜出”，需要重写短上下文流水（例如按 page 融合 Q 编码与 QK、减少握手、专用小 shape tile），不是继续调参能解决。

## 7. 文件

- 报告：`ascend/results/2026-11-27-cube-fastq/REPORT.zh-CN.md`
- 汇总：`summary.csv`
- 图：`cube-fastq-comparison.png`
- 原始：`raw/{final-int8,final-fp16}-*.json`、`strict-*-r9.json`、`default-fp16-*-r7.json`

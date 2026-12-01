# Ascend Cube+Graph decode：tile 同步与 prefill 量化写优化报告

- 日期：2026-11-23
- 代码：`vllm-ascend-decode`（Cube+Graph 分支）
- 远端：worker03，910B3，CANN 9.0.0，vLLM 0.20.2 + vllm-ascend 0.20.2rc1
- 模型：Qwen3-1.7B，28 层，16 query heads / 8 KV heads，head_dim=128
- 条件：eager 对照、`--engine cube --graph`、splits=8、block=128、BF16/FP16 模型、INT8 KV；每项 3 轮取中位数，首轮为加载/warmup，不计入摘要
- 基线报告：`vllm-ascend-decode/csrc/attention/pspkv_decode/CUBE_GRAPH_REPORT.zh-CN.md`

## 0. 结论先说

1. **短上下文 prefill 有明确收益**：B=1、512 输入，TTFT 58.79ms → 45.09ms（−23.30%），整请求 218.32ms → 203.91ms（−6.60%）。收益来自把 prefill 的“逐层量化表达式 + npu_scatter_pa_kv_cache”替换成一次融合的 NZ 量化写，减少 host launch 与中间 INT8 临时张量；**不是 attention 数学变快**。
2. **长上下文/高 batch 没有稳定收益**：B=1/32768、B=8/32768 的融合路径反而变慢（per-row 版本 B=8/32768 total 16.11s vs baseline 15.01s）。因此当前代码用 **token 数门控**：只有 `num_actual_tokens <= 1024` 才走 fused prefill；其余自动回退原 C8 路径，保证不回归。B=8/32K 仍约 15.00s，未解决报告里 1.31s 的首 token 前差距；该差距主要不在 writer 本身，而在 C8 prefill attention/调度链。
3. **tile 同步定向化没有可观测的独立收益**：`PIPE_ALL` 改成 `MTE2→V`、`V→MTE3` 定向事件后，B=8/32K 相对旧报告约 −0.77%，但与本轮基线相比仅 −0.10%，属于运行噪声。不能归因于该改动。
4. **bulk writer 没有进入默认路径**：writer 单算子微基准比 torch 量化+scatter 快 8.5–17.9×，但模型端长 prefill 仍不赚；且 K 有 1 LSB 误差，故默认关闭，仅保留为实验实现。

## 1. 修改点

### 1.1 `csrc/attention/pspkv_decode/paged_decode_cube.asc`

`StageCubeTile` / `StageZeroCubeTile` 中每 tile 的 `pipe_barrier(PIPE_ALL)` 改为定向流水事件：

```cpp
SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
...
SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
...
pipe_barrier(PIPE_MTE3);
```

目的：让 tile 的 GM→UB 搬运、Vector Cast、UB→GM 写出只按真实依赖等待，而不是每次阻塞整条流水。代码位置：文件开头 `StageCubeTile`（约 30–58 行）和 `StageZeroCubeTile`（约 60–65 行）。

### 1.2 `csrc/attention/pspkv_decode/paged_quant_write.asc`

新增 NZ 目标 writer：

- `QuantScatterNZ<Index>`：每个 (token, head, K/V) 一个 program，按 NZ `[pages, kv_heads, D/32, page, 32]` 寻址；
- `QuantScatterNZBulk<Index>`：每个 token 一个 program，一次处理全部 heads（实验路径）；
- `validate_nz()`：校验 FP16 K/V、contiguous NZ INT8 cache、int32/int64 slot、status 布局；
- host 侧 `scatter_nz` / `scatter_nz_bulk`，注册命名空间 `pspkv_ascend_write_nz`。

NZ 目标地址公式：

```text
base = (((slot / page) * heads + head) * (DIM / 32) * page + (slot % page)) * 32
chunk c 的地址 = base + c * page * 32
```

量化公式与原路径一致：`Mul → Add → Cast(fp32) → Mins(127) → Maxs(-128) → Cast(Rint) → Cast(fp16) → Cast(int8)`。没有引入新的近似。

### 1.3 `vllm_ascend/attention/pspkv_decode_opt.py`

- `QuantWriteState` 新增 `fused_prefill`；
- `configure_optimized_decode(..., fused_prefill=False)`；
- 新增 `_forward_prefill_fused()`：
  - 用 `torch.ops.pspkv_ascend_write_nz.scatter_nz` 直接写 NZ cache；
  - attention 仍使用原始 FP16 K/V 走 `_forward_c8_fused_infer_attention`（ChunkedPrefill 走 `_forward_c8_chunked_prefill`）；
- 新增 `_nz_cache_view()`，不依赖 C8 子类未暴露的 `_nz_5d_view`；
- `kv_sharing_target_layer_name` 改为 `getattr(..., None)`，兼容 C8 子类；
- prefill 路由加 **token 数门控**：

```python
and (
    attn_metadata.num_actual_tokens <= 1024
    or attn_metadata.num_actual_tokens >= 10**18   # bulk 实验默认关闭
)
```

即：短 prefill 用 fused；长 prefill 回退原 `super().forward()`，不做任何缓存写入改动。

### 1.4 benchmark / runner

- `benchmarks/bench_pspkv_graph_vllm.py`：新增 `--fused-prefill`，透传给 `configure_optimized_decode`；
- `benchmarks/run_pspkv_cube_graph.sh`：
  - 新增 `build-writer` 任务；
  - 新增 `--writer-lib`（默认 `libpspkv-write-nz.so`）；
  - 透传 `PSPKV_FUSED_PREFILL_MAX_TOKENS`；
- 新增 `benchmarks/bench_prefill_writer.py`：writer 单算子微基准；
- 新增/修改 `benchmarks/verify_nz_writer.py`：NZ writer 与 torch 参考、原生 scatter 的逐元素对照。

## 2. 四场景结果

单位 ms。`baseline` = Cube+Graph 原 C8 路径；`final` = 本轮代码（短上下文 fused prefill，长上下文自动回退）。每项 3 轮中位数。

| 场景 | 路径 | TTFT / 首 token 前 | decode | total | 相对 baseline |
|---|---|---:|---:|---:|---:|
| B=1, 512 | baseline | 58.79 | 159.64 | 218.32 | — |
| B=1, 512 | final（fused） | **45.09** | **158.82** | **203.91** | TTFT **−23.30%**，total −6.60% |
| B=1, 32768 | baseline | 1499.15 | 402.58 | 1903.80 | — |
| B=1, 32768 | final（回退） | 1502.20 | 400.56 | 1902.37 | TTFT +0.20%，total −0.08% |
| B=8, 512 | baseline | 82.01 | 259.64 | 341.40 | — |
| B=8, 512 | final（回退） | 81.56 | 257.54 | 339.00 | TTFT −0.55%，total −0.70% |
| B=8, 32768 | baseline | prefill 13346.20 / TTFT 3029.17 | 1667.69 | 15013.89 | — |
| B=8, 32768 | final（回退） | prefill 13334.44 / TTFT 3031.53 | 1665.88 | 14998.98 | prefill −0.09%，total −0.10% |

> 场景命名：第 4 项用户原文写“低 batch，长上下文”，但前 3 项已覆盖低 batch/长上下文，故按 2×2 矩阵理解为 **高 batch、长上下文**；本报告按 B=8/32768 记录。若原意是低 batch，则结果对应表中的 B=1/32768。

### 2.1 被门控排除的 fused 版本（负结果）

为避免“只报好数据”，把 per-row fused 的全矩阵也列出（3 轮，Cube baseline → per-row fused，单位 s）：

| 场景 | baseline TTFT | fused TTFT | baseline total | fused total |
|---|---:|---:|---:|---:|
| B1/512 | 0.058786 | **0.046915** | 0.218320 | **0.207153** |
| B1/32768 | 1.499151 | 1.610986 | 1.903804 | 2.011431 |
| B8/512 | 0.082015 | 0.099779 | 0.341401 | 0.357819 |
| B8/32768 | 3.029175 | 3.265749 | 15.013890 | 16.106625 |

结论：fused prefill 只在 B1/512 赢；其余三种场景都输，所以必须门控。

## 3. 设备耗时、搬运、同步

### 3.1 设备 profile（B=1/512，base vs fused）

用 `--profile-dir` 采 NPU Level1 trace；汇总 `kernel_details.csv`：

| kernel | baseline 调用/时间 | fused 调用/时间 | 说明 |
|---|---:|---:|---|
| MatMulV2 | 3616 / 111703.2us | 3616 / 111583.2us | 主体，基本不变 |
| CubePaged（decode attention） | 868 / 23279.1us | 868 / 23181.7us | 不变 |
| MergeDecode | 868 / 4256.9us | 868 / 4259.1us | 不变 |
| QuantScatter（decode 写） | 868 / 3378.3us | 868 / 3149.7us | decode 路径 |
| **QuantScatterNZ（prefill 写）** | — | **28 / 3159.2us** | 仅 prefill |
| FusedInferAttentionScore | 28 / 1765.3us | 28 / 1708.0us | prefill attention |
| 全部 kernel 合计 | 177353.4us | 176941.0us | **−0.23%** |

设备侧结论：**kernel 总量几乎不变**。B1/512 的 13.7ms TTFT 收益主要来自 host 侧少 launch / 少中间张量，而不是 NPU 计算变快。profile 本身有额外开销，绝对 TTFT 会比不 profile 时略高。

### 3.2 搬运

- 短 prefill fused writer：每层一次 NZ 写；B1/512 共 28 次 `QuantScatterNZ`，合计 3.16ms（约 113us/层）。
- 原先 path：先跑整段量化表达式生成 INT8 临时张量，再 `npu_scatter_pa_kv_cache`；多一次临时张量写 + 读。
- writer 单算子微基准（单卡 1，3 次平均）：
  - tokens=32768：bulk 0.16ms vs torch 量化+scatter 2.86ms（17.9×）
  - tokens=131072：0.58ms vs 12.49ms（21.5×）
  - tokens=262144：1.13ms vs 24.82ms（22.0×）
  说明“量化+写”本身可以做得很快；模型端长 prefill 不赚，瓶颈在 writer 之外。
- tile 搬运仍走原有 GM→UB→GM 桥；本次没有把 K/V 全量 FP16 物化，也没有扩大片上缓存。

### 3.3 同步

- `StageCubeTile` / `StageZeroCubeTile` 的 `PIPE_ALL` 已换成定向事件；其余 Cube/Vector 握手仍是 `CrossCoreSetFlag/WaitFlag`。
- 可观测影响：B8/32K total 15.0139s（旧报告 15.1298s，跨运行参考），本轮 final 14.9990s；相对本轮 baseline 仅 −0.10%。**不能把 −0.77% 全部归因于同步改动**。
- 在 B1/512、B1/32768、B8/512 上没有稳定收益，方向正确但当前 Cube tile 的主要瓶颈仍是逐 tile 的 GM 桥接与 Cube/Vector 分工，而不是单个 `PIPE_ALL`。

## 4. 输出误差

1. **per-row NZ writer（默认 fused 路径）**：
   - 与 torch 逐元素参考：`k_mismatch=0, v_mismatch=0`；
   - 与原生 `npu_scatter_pa_kv_cache` 写出的 NZ cache：K/V 均逐元素一致；
   - 因此短上下文 fused 路径在“写缓存”这一层没有引入误差。
2. **bulk NZ writer（未启用）**：
   - V 完全一致；
   - K 有 `90/1280` 个元素差 1 LSB（max_abs=1）；原生 scatter 与参考一致。原因是 bulk 版把多 head 拼成一条长向量后舍入路径与 per-row 不同。
   - 该路径默认关闭（`PSPKV_BULK_PREFILL_MIN_TOKENS` 默认 10^18），不影响交付路径。
3. **模型输出**：
   - `temperature=0` 下同一模式不同轮次的 token 序列并不完全一致（硬件/调度导致的非确定性），因此不能用 token 字符串相等来判定质量；
   - 本轮没有做 logits/NLL 对照，这是报告的局限；writer 层已做到逐元素一致，但“整模型精度”仍需单独评测。

## 5. 仍未解决 / 建议

- **B8/32K 的 1.31s 首 token 前差距没有消掉**。writer 微基准证明写缓存不是瓶颈；需要继续 profile C8 prefill 的 attention/调度段，而不是继续优化 writer。
- Cube tile 的下一步不是继续换 barrier，而是：
  1. K/V 分阶段乒乓缓冲，复用已消费 UB，避免整块复制；
  2. 两个 AIV 明确分工（一个搬数/转 FP16，一个 softmax/merge），减少 Cube 等 Vector；
  3. 按真实依赖把剩余 `PIPE_ALL` 收敛为定向事件，尤其是 tile 循环外的主流水；
  4. 评估 QK/PV 的 M 维浪费（GQA=2 时 16 行只用 2 行），再决定是否值得 Cube 化。
- fused prefill 只在 <=1024 token 启用；若后续要覆盖长 prefill，需要先定位模型侧额外开销，而不是扩大 writer 的适用范围。

## 6. 复现

```bash
# 短上下文 fused（默认路径）
bash source/benchmarks/run_pspkv_cube_graph.sh --card 1 \
  --activation-fixture /root/zhang/pspkv-cube-graph-20261123/assets/pspkv_int8_patch.py \
  model --model /models/Qwen3-1.7B --engine cube --graph --fused-prefill \
  --input 512 --batch 1 --output-tokens 32 --rounds 3 \
  --output /results/final-b1-512.json

# 长上下文（自动回退）
bash source/benchmarks/run_pspkv_cube_graph.sh --card 1 \
  --activation-fixture /root/zhang/pspkv-cube-graph-20261123/assets/pspkv_int8_patch.py \
  model --model /models/Qwen3-1.7B --engine cube --graph --fused-prefill \
  --input 32768 --batch 8 --output-tokens 32 --rounds 3 --splits 8 \
  --kv-bytes 38654705664 --output /results/final-b8-32768.json

# writer 单算子
/workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/bench_prefill_writer.py

# 正确性
/workspace/pspkv-native-build/.venv/bin/python /plugin/benchmarks/verify_nz_writer.py
```

原始数据：`ascend/results/2026-11-23-cube-graph/raw/`（四场景 JSON、bulk 负结果）；profile CSV 在 `ascend/results/2026-11-23-cube-graph/{base,fused}/kernel_details.csv`。

## 7. 假设与口径

- 第 4 场景按“高 batch、长上下文”理解（见 2 节说明）。
- 所有对比均为同一模型、同一镜像、同一卡、同一 `--engine cube --graph`；baseline 与 final 的差异只来自本报告的代码改动。
- 3 轮中位数；首轮为加载/warmup，不计入。B8/32K 的跨轮波动约 0.3–0.5%，小于该量级的差异不应解读为收益。
- profiler 会放大 host 开销，profile 表的 TTFT 只用于相对比较，不作为服务性能数字。

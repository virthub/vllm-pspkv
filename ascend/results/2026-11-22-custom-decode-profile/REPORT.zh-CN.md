# 自定义 INT8 decode 的 MindStudio profile 与代码对应关系

本文把 `vllm-ascend-decode` 的自定义 INT8 decode 路径做成可导入 MindStudio 的 trace，
并把 timeline 上的 lane / kernel 与 `paged_decode.asc`、`paged_quant_write.asc`、模型
层的调用对应起来；最后给出按收益排序的优化点。

## 1. 环境与 trace

| 项 | 值 |
|---|---|
| 模型 | Qwen3-1.7B（28 层，16 q heads，8 KV heads，head_dim=128） |
| 硬件 | Ascend 910B3，物理卡 4 |
| 软件 | vLLM 0.20.2 + vllm-ascend 0.20.2rc1，CANN 9.0.0 |
| 形状 | batch=1，输入 512，输出 9（1 prefill + 8 decode） |
| 执行 | eager，TP=1，block_size=128，prefix/chunked 关闭 |
| profiler | torch_npu Level1，NPU+CPU |

已生成/导入的两份 trace：

| 模式 | 本地 trace | MindStudio 头部总时长 | 说明 |
|---|---|---|---|
| custom original | `C:\Users\zmh\Downloads\pspkv-traces\custom-decode\trace_view.json` | 677.8 ms | `PagedDecode` + `MergeDecode`；K/V 量化写走 Python 小算子 |
| custom optimized | `C:\Users\zmh\Downloads\pspkv-traces\custom-decode-opt\trace_view.json` | 672.2 ms | `PagedDecode` + `MergeDecode` + 融合 `QuantScatter` |

原始 profile 输出（远端）：

- `custom-decode`：`/root/zhang/pspkv-batch-profile-20261120/int8/int8/batch-1/full/.../ASCEND_PROFILER_OUTPUT`
- `custom-decode-opt`：`/root/zhang/pspkv-decode-opt-20261113/profile-fused/int8-full/.../ASCEND_PROFILER_OUTPUT`

MindStudio 中 Data Manager 现在有 4 项（graph、eager、custom original、custom optimized），
最后选中的是 **custom optimized**。

## 2. 一屏看懂 timeline

![timeline](custom-decode-timeline.png)

从上到下：

1. **A：一个 decode step 的墙钟 vs 设备忙碌**
   - 原始 custom：墙钟 58.8 ms，设备 busy 5.05 ms，host/launch gap 约 53.8 ms。
   - 融合写 custom：墙钟 57.6 ms，设备 busy 4.63 ms，gap 约 53.0 ms。
   - 结论：**decode 的 90% 以上时间不是 NPU 在算，而是在等 host 下发/调度。**

2. **B：设备 busy 里的 kernel 构成（每 step）**
   | 组成 | 原始 custom | 融合写 custom |
   |---|---:|---:|
   | MatMulV2 | 3.133 ms | 3.155 ms |
   | PagedDecode（自定义 attention） | 0.481 ms | 0.482 ms |
   | MergeDecode（split-K 合并） | 0.134 ms | 0.144 ms |
   | 量化 KV 写 | 0.477 ms（286 个小 launch） | 0.098 ms（28 个 `QuantScatter`） |
   | 其他（RmsNorm/rope/SwiGLU/Add 等） | 0.823 ms | 0.752 ms |
   | **合计** | **5.05 ms** | **4.63 ms** |

3. **C：完整请求（512 in + 64 out）**
   - native FP16 FIA：3099.82 ms
   - 原始 custom：3223.12 ms
   - 仅 dispatch 优化：3121.66 ms
   - 融合写 custom：2628.09 ms
   - 融合写比 native 快 **15.22%**，比原始 custom 快 **18.46%**。

## 3. MindStudio 里怎么读

| 区域 | 含义 |
|---|---|
| `Python` | 请求处理、采样、同步的 host Python 线程，不是 NPU 计算 |
| `CANN` | host 侧 ACL/CANN 调用（kernel launch、sync、`aclmdlRIExecuteAsync`） |
| `Ascend Hardware → Stream` | NPU stream 上真实 kernel；每个色块是一个 kernel |
| `Overlap Analysis / NPU Metrics` | 重叠与利用率分析 |

操作：

- 左键点任意 kernel 色块，底部 **Slice Detail** 显示 kernel 名、起止时间、stream、duration；
- 底部 **Slice List** 可以按 kernel 名过滤（例如 `PagedDecode`、`QuantScatter`、`MatMulV2`）；
- 横向放大后，一个 decode step 内会看到 28 组“PagedDecode + MergeDecode + QuantScatter + MatMul/RmsNorm”的重复；
- 不要把不同 lane 的 duration 直接相加（有并发）；以步骤边界（`_compute_slot_mapping_kernel`）切分后，用 `full - prefill` 求 decode 每步。

## 4. kernel 与代码的对应关系

| timeline 上的名字 | 代码位置 | 作用 | 每 step 调用数 | 每 step 设备时间 |
|---|---|---|---:|---:|
| `PagedDecode` | `vllm-ascend-decode/csrc/attention/pspkv_decode/paged_decode.asc:37`（host 入口 `:335`，launch `:353`） | 自定义 paged INT8 attention：读 INT8 K/V → Vector 反量化 → QK → online softmax → PV → 写 partial | 28（每层 1 次） | 0.482 ms |
| `MergeDecode` | `paged_decode.asc:211`（launch `:354`） | 合并 split-K 的 partial `[B,H,144]`，归一化输出 | 28 | 0.144 ms |
| `QuantScatter` | `vllm-ascend-decode/csrc/attention/pspkv_decode/paged_quant_write.asc:15`（launch `:141`） | 把当前 token 的 K/V 量化并 scatter 进 INT8 paged cache；融合了 Round/Clip/Cast/Mul/Add | 28 | 0.098 ms |
| `MatMulV2` | 模型层 QKV/O/MLP 投影，vLLM linear | 非自定义 attention；每层约 4 个，另有 lm_head | 113 | 3.155 ms |
| `RmsNorm` / `AddRmsNormBias` / `SwiGlu` / `_triton_rope` / `ReshapeAndCacheNdKernel` | 模型层归一化、激活、RoPE、cache 写入 | 非自定义 attention | 57/56/28/28/28 | 合计约 0.75 ms |
| `_compute_slot_mapping_kernel` | vLLM 调度 | 每个 step 的边界标记，用于切分 prefill/decode | 9（1 prefill + 8 decode） | — |

### 4.1 `PagedDecode` 内部对应

`paged_decode.asc` 是手写 Ascend C 融合 kernel，不是图编译器生成：

```text
q (GM) ──load──┐
               ├─► 读 INT8 K/V tile → Vector 反量化
KV cache (GM) ─┘
               │
               ├─► QK^T（Vector reduce）
               ├─► online softmax（max/sum）
               ├─► PV accumulate（Vector）
               ├─► partial [B,H,144] 写回 GM
               └─► MergeDecode 合并 split-K
```

所以 MindStudio 里看到的 **一个 `PagedDecode` 色块 = 一层、一次完整 decode attention**；
28 个色块 = 28 层。它不是把 QK/softmax/PV 拆成多个 kernel，内部是循环 + `pipe_barrier`。

### 4.2 为什么原始 trace 里有一堆小算子

原始路径在写当前 token 的 K/V 时，逐层执行：

```text
Cast → Mul → Add → Round → Clip → Cast → ... → scatter
```

每层约 10 个小 launch，28 层约 **286 个 launch/step**；在 timeline 上就是
`Stream 314/317/319` 里密密麻麻的细条。融合写把它们变成 **28 个 `QuantScatter`/step**，
这是 15.22% e2e 收益的主要来源。

## 5. 优化点（按收益排序）

### P0：继续减少 host launch / 抓 decode graph

- 现状：57.6 ms/step 里 53 ms 是 gap，占 92%；`CANN` lane 的空白就是 host 下发。
- 已经做的：融合量化写，286 → 28 launch/step；完整请求 3223 → 2628 ms（−18.5%）。
- 下一步：
  1. 对 decode 固定形状做 ACL Graph / `torch.npu.graph` capture（batch/context 分桶），把 28 层 × 多个 launch 折成少量 replay；
  2. 把 `MatMulV2`、`RmsNorm`、`QuantScatter`、`PagedDecode`、`MergeDecode` 的 launch 合并到同一 capture；
  3. 目标：先把 gap 从 53 ms 压到 20 ms 级，e2e 还能再降 30% 以上。
- 限制：`pspkv_mixed` 当前直接拒绝 graph；optimized 在 capture 时会回退 vendor FIA。需要先让自定义 kernel 支持静态 shape 的 graph。

### P1：融合 `MergeDecode` 或 `QuantScatter`

- `MergeDecode` 每 step 28 次、0.144 ms；`QuantScatter` 28 次、0.098 ms。
- 方案：
  - 把 split-K 合并放进 `PagedDecode` 的最后一个 split（atomic add 或单 kernel 内跨 split 归约），去掉 28 个 launch；
  - 把 `QuantScatter` 与前一层的 `ReshapeAndCache`/attention 合并，或让 `PagedDecode` 直接消费未写回的 K/V；
  - 预计再省 0.1–0.2 ms/step 的设备时间，并减少 28–56 个 host launch。

### P1：减少模型层 launch（非 attention）

- `MatMulV2` 113 次/step、3.155 ms，是设备 busy 的 68%；每次只有约 28 µs，launch 开销占比高。
- 方案：QKV 融合、O/MLP 融合、`AddRmsNormBias` 与相邻 MatMul 融合；或直接用 graph 吃掉 launch。
- 这不是 attention kernel 本身的问题，但对 e2e 最大。

### P2：`PagedDecode` 内部优化

- 现状：0.482 ms/step，17.2 µs/层；只占 e2e 0.84%，占 busy 10.4%。
- 可做：
  1. KV tile 双缓冲：当前 `paged_decode.asc` 仍有 55 处 `pipe_barrier`，MTE2 与 Vector 没有重叠；双缓冲可把 KV 读隐藏在计算后；
  2. 调 `TILE_N`/`splits`/`MAX_CORES`，让 28 层的小 kernel 更好填满 AI Core；
  3. 高 batch 下把 QK/PV 从纯 Vector 改成 Cube（910B3 的 Cube 目前闲置）；batch=1 收益有限，batch≥16 更值得；
  4. 减少 partial 写回/`MergeDecode` 的 GM 流量。
- 预期：单层 17 µs 很难再降一个数量级；即使减半，e2e 也只省约 0.4%。

### P2：KV 压缩本身

- 512 上下文、batch=1 时 KV 读取只占 e2e 约 0.1%，减半理论上限约 0.05%；
- 当前收益来自“少 launch + 少写量化算子”，不是“少读 KV”；
- 长上下文/大 batch 才需要继续压 KV 字节（见 `2026-11-16-kv-transfer` 报告）。

## 6. 复现

```bash
# 远端：对 optimized custom 路径采 trace
# 已有：/root/zhang/pspkv-decode-opt-20261113/profile-fused/int8-full
# 或重新跑：
cd /root/zhang/vllm-ascend-pspkv-decode
bash benchmarks/run_pspkv_decode.sh --card 4 --results /root/zhang/<new-dir> profile \
  --model /models/Qwen3-1.7B --precision int8 --optimized \
  --writer-library /assets/libpspkv-writer.so

# 本地：导入 MindStudio
# Import Data → C:\Users\zmh\Downloads\pspkv-traces\custom-decode-opt\trace_view.json
```

## 7. 结论

1. 自定义 attention 本体只占 e2e 约 1%，不是当前瓶颈；
2. 最大瓶颈是 host launch gap（约 92% 的 step 时间）；
3. 融合量化写已经从 286 launch/step 降到 28，带来 15.22% e2e 提升；
4. 下一步优先级：**graph / launch 合并 > MergeDecode/QuantScatter 融合 > 模型层 MatMul 融合 > PagedDecode 内部双缓冲/Cube 化 > KV 压缩**。

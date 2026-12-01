# KV 传输时间占比与压缩收益上限

**模型/环境**：Qwen3-1.7B（28 层，8 个 KV head，head_dim=128），Ascend 910B3，CANN 9.0.0，batch=1，输入 512 token，输出 64 token，INT8/FP16 KV，自研融合 decode kernel。

## 0. 结论

1. **512 上下文、batch=1 时，KV 历史读取只占端到端 decode 的约 0.10%。** 每步读 INT8 KV 29.36 MB（FP16 为 58.72 MB），实测 `PagedDecode` 的 MTE2 时间 41.14 µs/step；而 mixed_fp16 的端到端 decode 为 39.24 ms/step。
2. **把 KV 再减半，端到端最多快约 0.052%；把 KV 读取完全消除，最多快约 0.105%。** 即使把整个 attention（PagedDecode + MergeDecode）全部消除，上限也只有 1.58%；把 attention 减半的上限是 0.79%。所以“量化 KV 在 512/batch1 比 lossless 更快”在带宽维度上不成立。
3. **量化版没有更快，不是实现退步，而是 KV 根本不是瓶颈。** mixed_fp16 39.24 ms/step，fullpage_int8 39.45 ms/step（慢 0.53%），adaptive_1e-4 41.05 ms/step（慢 4.6%）。省下的约 0.04 ms KV 传输时间，被反量化/scale 运算和原有 host 下发开销吃掉。
4. **长上下文才是 KV 压缩的战场。** 按同一有效带宽外推：8K 时 KV 传输约占 1.68%（减半 0.84%），32K 约 6.71%（减半 3.35%），128K 约 26.8%（减半 13.4%）。注意这是固定 39.24 ms step 的估算；实际长上下文 step 会变长，占比会被摊薄。

## 1. 测量来源与方法

使用已有的自研 decode 设备 trace：

`vllm-ascend-decode/csrc/attention/pspkv_decode/results/opt-20261113/profile/full-kernel_details.csv`

- 该 trace 为 Qwen3-1.7B、512 prompt、8 个 decode step、28 层、INT8 自制路径；
- `PagedDecode` 出现 224 次 = 28 层 × 8 步；
- `MergeDecode` 出现 224 次 = 28 层 × 8 步；
- 从 `kernel_details.csv` 取 `Duration(us)` 与 `aiv_mte2_time(us)`，MTE2 即 AI Vector 引擎的 GM→UB 搬运时间；
- 端到端 step 时间取未开 profiler 的 `MIXED_REPORT`：mixed_fp16 2.472268 s / 63 步 = 39.242 ms，fullpage_int8 2.485285 s / 63 步 = 39.449 ms。

**口径说明（重要）**：`aiv_mte2_time` 是 MTE2 管道 busy 时间，可能和 Vector 计算重叠；本报告把 `PagedDecode` 的全部 MTE2 都当作 KV 读取时间，因此得到的是**偏大的上界**。query/metadata 的搬运量很小（每层 Q 约 4 KB，28 层合计约 0.1 MB），不影响量级。

## 2. 每步实测数据

| 指标 | 每 decode step（28 层） |
|---|---:|
| `PagedDecode` kernel 时间 | 482.04 µs |
| `PagedDecode` MTE2（KV 读取，上界） | 41.14 µs（占 kernel 8.53%） |
| `PagedDecode` Vector 时间 | 128.51 µs |
| `MergeDecode` kernel 时间 | 138.02 µs |
| `MergeDecode` MTE2（split 合并，非 KV 历史） | 9.83 µs |
| attention 合计（PagedDecode + MergeDecode） | 620.07 µs |
| decode 设备 computing | 5.059 ms |
| 未开 profiler 的 mixed_fp16 decode | 39.242 ms |
| 未开 profiler 的 fullpage_int8 decode | 39.449 ms |
| 未开 profiler 的 native FP16 decode | 51.123 ms |

> `decode_computing = (58.259996 ms − 17.786136 ms) / 8`，来自 `full-step_trace_time.csv` 与 `prefill-step_trace_time.csv`。注意 profiler 的 Stage 包含大量 Free，不能拿 Stage 当端到端 step。

## 3. KV 字节与有效带宽

Qwen3-1.7B：L=28，Hkv=8，D=128，K 和 V 两份。

```text
B_KV(ctx) = L × Hkv × D × 2 × bytes × ctx
INT8: 28 × 8 × 128 × 2 × 1 = 57,344 B/token
FP16: 28 × 8 × 128 × 2 × 2 = 114,688 B/token
```

512 token 时：

| KV 精度 | 每步读取量 |
|---|---:|
| INT8 | 29,360,128 B = 29.36 MB |
| FP16 | 58,720,256 B = 58.72 MB |

用实测 `PagedDecode` MTE2 反推有效搬运速率：

```text
BW_eff = 29.36 MB / 41.14 µs ≈ 713.7 GB/s
t_FP16 ≈ 58.72 MB / 713.7 GB/s ≈ 82.28 µs
```

这个 713.7 GB/s 是**该 kernel 在该访问模式下的有效带宽**，不是 910B3 的峰值 HBM 带宽；它已经包含了小 tile、paged 访问、指令开销等因素。

## 4. 最大加速上限

设降低 KV 后每步节省 `ΔT`，端到端 step 为 `T`，加速比上界为：

```text
Speedup_max = 1 / (1 − ΔT/T)
```

小量近似就是 `ΔT/T`。按 mixed_fp16 的 `T = 39.242 ms`：

| 优化假设 | 节省时间/step | 端到端加速上限 |
|---|---:|---:|
| KV 读取减半（INT8 再压一半） | 20.57 µs | **0.052%** |
| FP16→INT8（字节减半） | 41.14 µs | **0.105%** |
| 完全消除 KV 读取 | 41.14 µs | **0.105%** |
| 完全消除 PagedDecode + MergeDecode | 620.07 µs | **1.58%** |
| attention 整体减半 | 310.03 µs | **0.79%** |

结论：**512/batch1 下，任何只针对 KV 字节的优化，理论上限就是 0.1% 量级；即使把整个 attention 干掉也不到 1.6%。**

## 5. 上下文扩展

按 713.7 GB/s 有效带宽、固定 39.242 ms step 外推（仅用于量级判断）：

| 上下文 | INT8 KV/step | KV 传输时间 | 占 e2e | 减半可省 |
|---:|---:|---:|---:|---:|
| 512 | 29.36 MB | 41.1 µs | 0.105% | 0.052% |
| 4K | 234.9 MB | 329.1 µs | 0.839% | 0.419% |
| 8K | 469.8 MB | 658.2 µs | 1.677% | 0.839% |
| 16K | 939.5 MB | 1.316 ms | 3.355% | 1.677% |
| 32K | 1.879 GB | 2.633 ms | 6.709% | 3.355% |
| 64K | 3.758 GB | 5.266 ms | 13.42% | 6.709% |
| 128K | 7.516 GB | 10.532 ms | 26.84% | 13.42% |

实际长上下文时 attention 计算和 step 时间也会增长，所以表中占比应视为“KV 传输占固定 39.24 ms step”的上界估计；分母变大时占比会更低，但 KV 压缩的**相对**收益仍随上下文线性增长。

## 6. 为什么量化版没有比 lossless 更快

1. `PagedDecode` 每步 482 µs，其中 KV MTE2 只有 41 µs；真正占时间的是 Vector 计算（129 µs）和其余指令/调度开销（约 312 µs）。
2. 端到端 39.24 ms 中，设备 computing 只有 5.06 ms，其余约 34 ms 是 host 下发/调度/等待；省 0.02–0.04 ms 的 KV 时间对总时长几乎不可见。
3. INT8 还要多做反量化、scale/offset、clamp/round 等 Vector 操作，正好抵消了 KV 字节减半带来的 41 µs。
4. 现有数据直接证明：fullpage_int8 39.449 ms vs mixed_fp16 39.242 ms，量化版慢 0.53%；adaptive_1e-4 41.049 ms，慢 4.6%。
5. 自研 kernel 相对 native FP16 的 +11%~19% 收益，来自把 308 个 writer kernel 融成 28 个、减少 launch 和中间写回，而不是来自 KV 带宽。

## 7. 建议

- **512 上下文、batch=1：不要再为 KV 带宽做优化。** 优化方向应是 host 下发、kernel 数量、graph/流水线、Vector 指令效率；INT8 只作为显存容量选项。
- **32K 以上再考虑 KV 压缩**：32K 理论上限约 6.7%，128K 约 26.8%；到那时 per-block 混合精度/INT8 才有明显空间，但仍要和 attention 计算增长一起算。
- 如果目标是在 512/batch1 让量化版**快于** lossless，必须减少非 KV 开销（融合、少 kernel、graph），而不是继续压 KV 字节；按本测量，KV 维度最多只能贡献约 0.1%。

## 8. 复现

```bash
.venv/bin/python ascend/results/2026-11-16-kv-transfer/analyze_kv_transfer.py
```

脚本读取 `vllm-ascend-decode/.../profile/full-kernel_details.csv`，输出 `kv-transfer-metrics.json`。原始 trace 的 8 个 decode step 与 `profile.json` 的 `decode_steps=8` 一致。

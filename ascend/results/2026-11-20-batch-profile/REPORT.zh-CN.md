# 多 batch 推理 profiling：FP16 与自研 INT8 decode

日期：2026-11-20  
实验机：Ascend 910B3（物理卡 4），CANN 9.0.0  
模型：Qwen3-1.7B（28 层，16 query heads / 8 KV heads，head_dim 128）  
软件：vLLM 0.20.2 + vllm-ascend 0.20.2rc1  
profile：`torch_npu.profiler`，NPU-only Level1  
输入 512 token，输出 9 token（prefill 产生第一个 token，之后 8 个 decode step；batch=32 的调度实际产生 9 个 decode step，表中单独标注）

## 1. 结论摘要

1. **在这组 512 上下文的 eager profile 中，KV 读取不是整步的瓶颈。**  
   batch=1 时 FP16 decode 一步约 58.4ms，attention 只有 0.58ms（0.99%）；batch=32 时 decode 一步约 53.3ms，attention 2.89ms（5.42%）。INT8 的 attention 占比也只从 1.05% 升到 10.16%。
2. **真正占满一步的是 host/调度空档。**  
   FP16 batch=1 的 58.4ms 里 free 53.8ms（92.0%）；batch=32 的 53.3ms 里 free 44.9ms（84.3%）。INT8 batch=32 的 80.3ms 里 free 60.9ms（75.8%）。在 eager 下，这个空档比 KV 读取大 1～2 个数量级。
3. **attention 的形态随 batch 变化明显，但方向不同：**
   - FP16 原生 FIA：attention 内 MTE2（KV/数据搬运）占 attention 的比例从 19.4% 升到 84.4%，说明高 batch 下 FIA 变成**访存受限**；
   - 自研 INT8 decode：同一比例只有 8.0%→15.5%，说明它是**向量计算受限**，不是 KV 带宽受限；batch=32 时 `PagedDecode` 每步 7.23ms，而 MTE2 只有 0.83ms（11.4%）。
4. **INT8 自研 kernel 没有随 batch 扩展。**  
   完整 decode step：batch=1 时 FP16 58.4ms、INT8 59.0ms（基本持平）；batch=32 时 FP16 53.3ms、INT8 80.3ms（INT8 反而慢 50.7%）。INT8 的 attention 从 0.62ms 涨到 8.16ms（13.2×），而 FP16 FIA 只从 0.58ms 涨到 2.89ms（5.0×）。
5. **有效 KV 带宽约 500～770GB/s，没有看到“打满 HBM”的硬等待。**  
   这里的有效带宽 = `batch × 28层 × 2(K/V) × 8 KV heads × 128 × 元素字节 × 512` ÷ attention MTE2 时间；FP16 为 522→771GB/s，INT8 为 592→744GB/s。是否接近 910B3 的 HBM 峰值，需要用带宽 microbench 单独确认；但在这组数据里没有出现“KV 读不动导致 step 时间暴涨”的证据。

## 2. 实验条件

| 项 | 值 |
|---|---|
| 模型 | Qwen3-1.7B |
| 精度 | FP16 权重/激活 |
| KV 精度 | FP16（原生 FIA） / INT8（自研 C8 decode，原始版本，非 optimized 融合写版本） |
| batch | 1, 2, 4, 8, 16, 32 |
| 输入/输出 | 512 / 9 token |
| max_model_len | 529 |
| block_size | 128 |
| enforce_eager | True（便于 Level1 逐 kernel 归因） |
| TP | 1 |
| KV cache | 4GiB |
| prefix caching / chunked prefill | 关闭 |
| profiler | NPU-only Level1，prefill 与 full 各一条 trace |

## 3. 方法

每个 batch 采集两条 trace：

- `prefill`：`max_tokens=1`，只包含 prefill 段；
- `full`：`max_tokens=9`，包含 prefill + decode。

对 Step 级数据做 `(full - prefill) / decode_steps`，得到每个 decode step 的 `Stage/Computing/Free`。decode step 数不直接相信 `engine_steps`（会多计一个终止 step），而是用 attention 主 kernel 的调用次数推断：

- FP16：`FusedInferAttentionScore` 每层每 step 一次；
- INT8：`PagedDecode` 每层每 step 一次；`MergeDecode` 是第二个 launch，只计入 attention 总时间，不用来数 step。

batch=1..16 推断为 8 个 decode step；batch=32 因 chunked prefill 调度，推断为 9 个，表中保留该差异。

KV 字节数按固定 512 上下文估算：

```
KV bytes = batch × 28 × 2 × 8 × 128 × bytes_per_element × 512
```

FP16 每元素 2B，INT8 每元素 1B。实际 decode 时上下文从 512 增长到约 520，因此这是略保守的固定值；用于比较数量级足够。

## 4. 结果

### 4.1 FP16（原生 FIA）

| batch | decode steps | prefill (ms) | decode step (ms) | compute (ms) | free (ms) | attention (ms) | attention / step | attention / compute | KV bytes/step | attn MTE2 (ms) | MTE2 / step | MTE2 / attention | effective BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 65.49 | 58.421 | 4.647 | 53.773 | 0.5793 | 0.99% | 12.46% | 58.7 MB | 0.1125 | 0.19% | 19.43% | 521.8 |
| 2 | 8 | 58.76 | 57.915 | 4.985 | 52.930 | 0.6779 | 1.17% | 13.60% | 117.4 MB | 0.2015 | 0.35% | 29.73% | 582.8 |
| 4 | 8 | 56.10 | 65.132 | 5.478 | 59.655 | 0.9390 | 1.44% | 17.14% | 234.9 MB | 0.4486 | 0.69% | 47.77% | 523.6 |
| 8 | 8 | 73.33 | 57.721 | 6.090 | 51.630 | 1.3359 | 2.31% | 21.94% | 469.8 MB | 0.8330 | 1.44% | 62.36% | 563.9 |
| 16 | 8 | 141.14 | 51.663 | 7.039 | 44.624 | 1.9677 | 3.81% | 27.95% | 939.5 MB | 1.4689 | 2.84% | 74.65% | 639.6 |
| 32 | 9 | 280.53 | 53.287 | 8.376 | 44.911 | 2.8900 | 5.42% | 34.50% | 1879.0 MB | 2.4380 | 4.58% | 84.36% | 770.7 |

### 4.2 INT8（自研 C8 decode，原始版本）

| batch | decode steps | prefill (ms) | decode step (ms) | compute (ms) | free (ms) | attention (ms) | attention / step | attention / compute | KV bytes/step | attn MTE2 (ms) | MTE2 / step | MTE2 / attention | effective BW (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 65.59 | 58.963 | 5.059 | 53.904 | 0.6177 | 1.05% | 12.21% | 29.4 MB | 0.0496 | 0.08% | 8.03% | 591.9 |
| 2 | 8 | 62.71 | 60.849 | 6.268 | 54.580 | 1.0895 | 1.79% | 17.38% | 58.7 MB | 0.1162 | 0.19% | 10.67% | 505.3 |
| 4 | 8 | 63.71 | 71.920 | 7.108 | 64.812 | 1.7164 | 2.39% | 24.15% | 117.4 MB | 0.1924 | 0.27% | 11.21% | 610.5 |
| 8 | 8 | 80.10 | 58.929 | 8.701 | 50.228 | 2.9871 | 5.07% | 34.33% | 234.9 MB | 0.3567 | 0.61% | 11.94% | 658.5 |
| 16 | 8 | 150.22 | 60.800 | 11.818 | 48.983 | 5.5280 | 9.09% | 46.78% | 469.8 MB | 0.6507 | 1.07% | 11.77% | 721.9 |
| 32 | 9 | 297.36 | 80.285 | 19.418 | 60.868 | 8.1567 | 10.16% | 42.01% | 939.5 MB | 1.2620 | 1.57% | 15.47% | 744.4 |

## 5. 怎么读这组数

### 5.1 先看 free：eager 下 KV 被 host 空档盖住了

FP16 batch=1：decode step 58.4ms，其中 compute 4.65ms、free 53.77ms。  
FP16 batch=32：decode step 53.3ms，其中 compute 8.38ms、free 44.91ms。  
INT8 batch=32：decode step 80.3ms，其中 compute 19.42ms、free 60.87ms。

也就是说，**从整步 e2e 看，KV 读取即使完全消失，最多也只省 attention 那一段（FP16 2.89ms，INT8 8.16ms）**；而 host/调度空档有 45～61ms。这个结论只对“当前 eager + Level1”成立，不能直接当成 graph 服务的结论。

### 5.2 attention 内部：FP16 变成访存型，INT8 仍是计算型

- FP16：attention 的 MTE2 时间从 0.113ms/step（19.4% of attention）涨到 2.438ms/step（84.4% of attention）。batch 越大，FIA 越接近“读 KV 为主”。但有效带宽只有 522→771GB/s，仍低于通常的 HBM 峰值量级。
- INT8：attention 的 MTE2 时间从 0.050ms/step（8.0%）涨到 1.262ms/step（15.5%）。`PagedDecode` 在 batch=32 时总耗时 65.08ms / 9 step = 7.23ms/step，而 MTE2 只有 7.44ms / 9 = 0.83ms/step（11.4%）。它主要是 vector core 上的计算/反量化/softmax，不是读 KV。

### 5.3 为什么 INT8 在 batch=32 反而更慢

batch=32 的 INT8 attention 总时间 8.16ms/step，其中：

- `PagedDecode`：65.08ms / 9 = **7.23ms/step**；
- `MergeDecode`：4.63ms / 9 = **0.51ms/step**。

同一 batch 的 FP16 FIA 只有 2.89ms/step。INT8 的 KV 字节减半，MTE2 也确实更低（0.83ms vs 2.44ms），但 `PagedDecode` 的向量计算随 batch 放大，抵消了带宽收益。**这不是 KV 等待，而是自研 kernel 在高 batch 下的并行度/向量计算问题。**

因此：

- batch=1：INT8 与 FP16 基本持平（58.96 vs 58.42ms），attention 甚至略慢（0.62 vs 0.58ms）；
- batch=32：INT8 明显更慢（80.29 vs 53.29ms），attention 慢 2.82×；
- 之前 batch=1 的优化版 INT8 能快 19%，靠的是融合写/调度精简，不是高 batch 的 KV 带宽；这组 profile 用的是原始 kernel，所以不能拿它评价 optimized 路径。

### 5.4 prefill

batch=1/2/4/8/16 的 prefill 都在 56～150ms 量级；batch=32 因为 chunked prefill 被拆成 2 个 prefill step，约 280～297ms，不能直接按单 step 比较。INT8 与 FP16 的 prefill 接近，说明这条路径的收益不在 prefill。

## 6. 对“KV 是不是瓶颈”的判断

在当前 512 上下文、batch≤32、eager profile 下：

- **不是“读 KV 把 NPU 卡住了”**：有效带宽 500～770GB/s，MTE2 占整步 0.08%～4.58%，没有出现带宽饱和导致的 step 时间突变。
- **FP16 的 attention 在高 batch 下已经是访存为主**：MTE2 占 attention 84%，如果继续加 batch 或加长上下文，KV 读取会先成为 attention 内部瓶颈。
- **INT8 的 attention 在高 batch 下是计算为主**：MTE2 只占 15.5%，继续压 KV 字节不会让 `PagedDecode` 变快，应该先优化 kernel 的并行粒度和 Cube/Vector 使用。

一个可检验的推论：如果换成 ACL Graph 去掉 host gap，FP16 batch=32 的 attention 2.89ms 会从“整步 5.4%”变成更显眼的比例；那时 KV 读取才可能成为服务 e2e 的主要矛盾。当前数据不足以回答 graph 下的占比，需要补 graph + 多 batch 的 profile。

## 7. 局限

- 单次测量，没有多轮误差棒；batch=4/8 的 step 时间有 10% 级抖动。
- `enforce_eager=True`，host 空档远大于服务态；不能把这里的 step 时间当作线上延迟。
- Level1 profiler 本身有开销；绝对时间只用于同条件比较。
- INT8 使用原始自研 decode kernel，不是 optimized 融合写版本；且全 KV 使用未校准静态 scale，token 质量未在本轮评估。
- 只测 Qwen3-1.7B、512 上下文；长上下文和更大 batch 需另测。
- KV 字节按固定 512 估算，未按每一步实际增长的长度积分；占比是保守量级。

## 8. 产物

本地：

- `ascend/results/2026-11-20-batch-profile/REPORT.zh-CN.md`
- `ascend/results/2026-11-20-batch-profile/summary.csv`
- `ascend/results/2026-11-20-batch-profile/fp16/analyzed.json`
- `ascend/results/2026-11-20-batch-profile/int8/analyzed.json`
- `ascend/results/2026-11-20-batch-profile/fp16/profile.json`
- `ascend/results/2026-11-20-batch-profile/int8/profile.json`
- 本地只保留了每条 trace 的 `step_trace_time.csv` / `kernel_details.csv` / `op_statistic.csv`，完整 trace 在远端。

远端：

- `/root/zhang/pspkv-batch-profile-20261120/fp16/`
- `/root/zhang/pspkv-batch-profile-20261120/int8/`

脚本：

- `vllm-ascend-decode/benchmarks/profile_pspkv_batch_vllm.py`
- `vllm-ascend-decode/benchmarks/analyze_batch_profile.py`
- `vllm-ascend-decode/benchmarks/run_pspkv_decode.sh` 的 `profile` 任务

复现命令：

```bash
# FP16
bash benchmarks/run_pspkv_decode.sh --card 4 \
  --results /root/zhang/pspkv-batch-profile-20261120/fp16 \
  profile --model /models/Qwen3-1.7B --precision fp16 \
  --input 512 --output-tokens 9 --batches 1,2,4,8,16,32

# INT8（原始自研 decode）
bash benchmarks/run_pspkv_decode.sh --card 4 \
  --results /root/zhang/pspkv-batch-profile-20261120/int8 \
  --activation-fixture /root/zhang/pspkv-decode-20261113/assets/pspkv_int8_patch.py \
  profile --model /models/Qwen3-1.7B --precision int8 \
  --input 512 --output-tokens 9 --batches 1,2,4,8,16,32
```

分析：

```bash
.venv/bin/python vllm-ascend-decode/benchmarks/analyze_batch_profile.py \
  --trace-root ascend/results/2026-11-20-batch-profile/fp16 \
  --profile ascend/results/2026-11-20-batch-profile/fp16/profile.json \
  --output ascend/results/2026-11-20-batch-profile/fp16/analyzed.json
```

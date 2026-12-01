# Ascend 910B3 INT8 KV 器件 Profile 与提速分析

日期：2026-11-12  
对象：`ascend/int8_kv_opt/` 的 batch=1 INT8 KV 控制实验  
硬件：worker03，8×910B3（64GB HBM），CANN 9.0.0，torch_npu 2.10。  
采集卡：7B 用卡 1，0.6B 16K 用卡 4。采集期间临时停掉外部 `phase3-v632-state-npu6` 四卡服务，结束后已用原命令恢复（容器内 `/health` = 200，卡 1/4/6/7 四个 `VLLMWorker_TP` 已重新占用）。

## 0. 一句话结论

**batch=1 下 INT8 KV 不可能靠“KV 减半 + 反量化回 FP16”获得加速，这不是实现 bug，而是当前瓶颈不在 KV 带宽**：

1. **prefill 是计算/向量受限**：7B prefill 94.1% 时间在 computing，Cube util 73.6%；0.6B 16K prefill 98.8% 在 computing，Cube util 78.3%。INT8 的额外 Cast / ReduceMax / Sub / Abs / ReduceMean / Clip / 量化写全部落在 Vector 上，7B 多 3.6ms（+5.9% prefill），0.6B 16K 多 15.0ms（+3.1% prefill）；attention 本身（FIA）几乎不变。
2. **decode 是 host/launch 受限**：7B 每步 44.2ms 中 computing 只有 15.5ms（35.2%），free 28.6ms（64.8%）；0.6B 16K 每步 53.3ms 中 computing 7.35ms（13.8%），free 45.9ms（86.2%）。KV 读取不是瓶颈，INT8 省下的 KV 带宽没有机会兑现；7B 的 INT8 FIA 反而比 FP16 FIA 慢 0.281ms/步。
3. **KV 减半的收益是容量/长上下文**：7B KV payload 36.70MB→18.35MB，0.6B 16K 1.94GB→0.97GB，可提升并发/上下文，但 batch=1 速度不变。要提速 batch=1，第一优先级是 **graph/launch 优化**，不是 INT8 KV；要发挥 INT8 KV，必须去 **长上下文 + 大 batch**，并把量化写路径融合掉。

## 1. 实验设置

| 项 | 7B | 0.6B 16K |
|---|---|---|
| 模型 | Qwen2.5-7B | Qwen3-0.6B |
| 输入/输出 | 512 / 64 | 16384 / 512 |
| batch | 1 | 1 |
| KV 精度 | FP16 vs INT8（K/V 都 INT8，K 减共享 center） | 同左 |
| 执行 | eager，同一 FIA，同一静态 BNSD 缓存 | 同左 |
| decode_steps | 16 | 16 |
| 采集 | torch_npu.profiler，NPU-only Level1，outputs=1 与 outputs=17 相减 | 同左 |

说明：profile 本身会拖慢执行（例如 0.6B 的 16K prefill 被拉长到 401–417ms），因此**器件归因看本文，墙钟结论看 `REPORT_CONTROLLED.zh-CN.md`**。控制实验（非 profiler）的权威墙钟是：7B total +0.40%、prefill +5.89%、decode +0.27%；0.6B 16K total +0.83%、prefill +3.09%、decode +0.80%。

## 2. 器件利用率

### 2.1 7B / 512 / 64 / batch1 / prefill

| 指标 | FP16 baseline | INT8 fused | 差值 |
|---|---:|---:|---:|
| Stage | 57.33 ms | 60.95 ms | **+3.62 ms** |
| Computing | 53.95（94.1%） | 56.88（93.3%） | +2.93 |
| Free | 3.38（5.9%） | 4.07（6.7%） | +0.69 |
| AI_CORE | 39.17 | 39.24 | +0.07 |
| AI_VECTOR_CORE | 11.71 | 13.79 | **+2.08** |
| MIX_AIC | 2.04 | 2.03 | -0.01 |
| MIX_AIV | 1.02 | 1.82 | **+0.80** |
| FIA | 2.036 | 2.031 | ~0 |
| MatMulV2 | 39.174 | 39.235 | +0.061 |
| cube_utilization | 73.56% | 69.74% | **-3.82pt** |

INT8 多出来的顶层算子（ms）：`Cast +0.741`、`ReduceMax +0.488`、`Sub +0.460`、`Transpose +0.410`、`Abs +0.398`、`PrefillWrite +0.355`、`ReduceMean +0.314`、`ClipByValueV2 +0.148`、`RealDiv +0.084`。这些是量化 scale/zero-point 的计算和布局转换，全部是 Vector 类工作；AI_CORE 的 MatMul 没变，说明 prefill 的矩阵计算没有受益。

### 2.2 7B / 512 / 64 / batch1 / decode 每步

| 指标 | FP16 baseline | INT8 fused | 差值 |
|---|---:|---:|---:|
| Stage | 44.17 ms | 42.73 ms | -1.44（profile 噪声，见下） |
| Computing | 15.53（35.2%） | 15.90（37.2%） | +0.37 |
| Free | 28.64（64.8%） | 26.82（62.8%） | -1.82 |
| AI_CORE | 12.79 | 12.84 | +0.05 |
| AI_VECTOR_CORE | 1.96 | 2.00 | +0.04 |
| MIX_AIC | 0.49 | 0.77 | +0.28 |
| FIA | 0.489 | 0.770 | **+0.281** |
| MatMulV2 | 12.786 | 12.839 | +0.053 |

关键点：decode 每步 compute 只有 15.5ms，其中 MatMul（线性层）12.8ms，attention/FIA 仅 0.49ms；free 28.6ms 是 host 下发/等待。INT8 把 FIA 从 0.489 拖到 0.770ms/步，而 KV 读取节省的理论时间只有几十微秒量级，因此**decode 不可能加速**。profile 里 INT8 stage 反而小 1.44ms，是 trace 扰动；非 profile 控制实验的 decode 是 +0.27%（更慢），以控制实验为准。

### 2.3 0.6B / 16384 / 512 / batch1 / prefill

| 指标 | FP16 baseline | INT8 fused | 差值 |
|---|---:|---:|---:|
| Stage | 401.86 ms | 416.89 ms | **+15.03 ms** |
| Computing | 397.03（98.8%） | 412.36（98.9%） | +15.33 |
| Free | 4.83（1.2%） | 4.53（1.1%） | -0.30 |
| MIX_AIC（主要是 FIA） | 255.39（63.6%） | 254.99 | -0.40 |
| AI_VECTOR_CORE | 76.69 | 87.87 | **+11.18** |
| AI_CORE | 58.21 | 58.66 | +0.45 |
| MIX_AIV | 6.74 | 10.84 | **+4.10** |
| FIA | 255.394 | 254.99 | ~0 |
| cube_utilization | 78.27% | 75.38% | **-2.89pt** |

INT8 多出来的顶层算子（ms）：`PrefillWrite +4.874`、`Transpose +2.885`、`Cast +2.636`、`ReduceMax +2.408`、`Sub +1.888`、`Abs +1.734`、`ReduceMean +1.689`、`MatMul +0.456`、`Add +0.243`、`AsStrided +0.211`。其中 **INT8 量化写本身 4.87ms** 是最大单项；其次是量化 scale/center 的 reduce 与 cast。16K prefill 的 FIA 255ms 完全不变，说明长上下文 prefill 仍是 attention 计算受限，KV 写带宽不是瓶颈。

### 2.4 0.6B / 16384 / 512 / batch1 / decode 每步

| 指标 | FP16 baseline | INT8 fused | 差值 |
|---|---:|---:|---:|
| Stage | 53.26 ms | 49.88 ms | -3.38（profile 噪声） |
| Computing | 7.35（13.8%） | 7.24（14.5%） | -0.11 |
| Free | 45.91（86.2%） | 42.64（85.5%） | -3.27 |
| AI_VECTOR_CORE | 2.81 | 2.82 | +0.01 |
| MIX_AIC | 2.38 | 2.09 | -0.29 |
| AI_CORE | 1.71 | 1.86 | +0.15 |
| MIX_AIV | 0.45 | 0.47 | +0.02 |
| FIA | 2.382 | 2.091 | **-0.291** |
| MatMulV2 | 1.713 | 1.862 | +0.150 |

0.6B 16K 的 FIA 在 INT8 下略快 0.291ms/步，但 decode 有 86% 时间是 free（host/launch 等待），且 `WriteDecode +0.127ms`、`MatMul +0.150ms` 抵消了收益；控制实验 decode 仍 +0.80%（更慢）。这说明 **不是“INT8 一定慢”，而是 batch1 的负载根本不在 KV 带宽上**：即使 FIA 略快，也无法改变端到端。

## 3. 问题定位

### 3.1 prefill 的 INT8 成本结构

- 7B：量化向量算子约 3.4ms，占新增 3.62ms 的 94%；其中 Cast 0.74ms、ReduceMax 0.49ms、Sub 0.46ms、Abs 0.40ms、Transpose 0.41ms、PrefillWrite 0.36ms。
- 0.6B 16K：量化写 4.87ms、Transpose 2.89ms、Cast 2.64ms、ReduceMax 2.41ms、Sub 1.89ms、Abs 1.73ms、ReduceMean 1.69ms，合计约 19ms，实际 stage 增量 15ms（有并行/重叠）。
- 同期 FIA 完全不变（7B 2.036→2.031ms，0.6B 255.39→254.99ms），AI_CORE MatMul 也不变；Cube 利用率反而下降 3–4 个百分点。**结论：INT8 的 prefill 开销是“量化写”而不是“attention”**。

### 3.2 decode 的 host/launch 瓶颈

- 7B：每步 44.2ms，compute 15.5ms，free 28.6ms；能优化的计算只有 15.5ms，其中 12.8ms 是线性层 MatMul，FIA 0.49ms。
- 0.6B 16K：每步 53.3ms，compute 7.35ms，free 45.9ms。
- `free` 不是断电/空闲，而是“整芯片没有可下发任务”：等 host 构造/下发 kernel、等同步、等 tiling。batch=1 的 kernel 数多、单 kernel 太小，host 下发成为主瓶颈；这也解释了为什么 graph 在 batch=1 能把总时间从 2.39s 降到 1.22s（7B）量级。

### 3.3 为什么“INT8 KV + 反量化回 FP16”在 batch1 不成立

1. 反量化不是免费的：当前路径是 FIA 内部按 `key_antiquant_scale/value_antiquant_scale` 做 INT8→FP16 antiquant；7B 的 INT8 FIA 反而慢 0.281ms/步，说明 antiquant 开销大于 KV 读取节省。
2. KV 读取不是瓶颈：7B 每步 FP16 KV 36.7MB、INT8 18.35MB，差值 18.35MB；按 1.6TB/s 也只有 ~11µs，相对 44ms 是 0.03%，不可能抵消 0.28ms 的 FIA 变慢和 `WriteDecode` 0.09ms。
3. prefill 是计算受限：16K/0.6B 的 FIA 占 255ms，KV 写只占几 ms；把 KV 写减半最多省 ~0.6ms 带宽，但量化计算多 15ms。
4. 显存容量收益仍在：KV 减半可以把 7B 的 36.7MB/序列、0.6B 的 1.94GB/序列减半，提升并发/上下文；这是“容量优化”，不是“batch1 延迟优化”。

## 4. 提速方案（按优先级）

### P0：batch=1 策略上不要用 INT8 KV

- 默认 FP16 KV；只有满足 `长上下文 && 大 batch && KV 流量占比高` 才开 INT8。
- 判据：先算 KV 占 decode 理论流量的比例。72B TP4/b8 的估算：2K 3.3%、32K 35.6%、128K 68.8%；短上下文即使 KV 减半也只省 <2% 流量，必然被 antiquant/量化开销吃掉。
- 对 batch=1：**直接关 INT8 KV**，把精力放在 graph/launch（下一条）。这是当前唯一能显著降低 batch1 延迟的方向。

### P1：batch=1 先开 graph，后谈量化

- 控制实验已测：对称 graph 下 7B total 1.197s（FP16）/1.225s（INT8），0.6B 4.293s/4.354s；graph 把 eager 的 2.39s/26.5s 降到 1.20s/4.35s（7B 约 2×，0.6B 约 6×），远大于 INT8 的 ±0.4–0.8%。
- 先让 FP16 + graph 跑满；如果仍要 INT8（为了容量），再优化量化 kernel。graph 对 FP16/INT8 都有收益，不能把 graph 的收益算成量化的收益。
- 进一步：把 decode 的 28.6ms（7B）/45.9ms（0.6B）free 里的 host 下发用 ACL graph 捕获；目标把 free 压到 5ms 以内，decode 可接近 compute-only。

### P1：融合 prefill 量化写（最大单项优化）

目标：把 `Cast/ReduceMax/ReduceMean/Sub/Abs/RealDiv/Clip/Transpose/PrefillWrite` 合成 1–2 个 kernel。

- 单 kernel 完成 per-head/per-token 的 amax/scale/zero-point 计算，再直接写 BNSD INT8 缓存；避免把 FP16 的 K/V 先 Cast 成**全局 FP32 张量**再做 reduce/div/clip 再写回。注意：这不是“避免 INT8 存储”，也不是把 KV 存成 FP16——存储仍是 INT8；scale 计算可以在融合 kernel 的寄存器/UB 内用 FP32 累加，不产生全局 FP32 临时张量。
- K/V 一次遍历完成量化；K 的 center 用 zero-point 吸收，不再单独 `Sub`；`Clip` 用 `npu_quantize` 的饱和转换替代。
- 写缓存时直接写 INT8 布局，避免 `Transpose`；用 `libint8-prefill64.so` / `libint8-writer.so` 的原生 writer，避免 `PrefillWrite` 4.87ms 的通用 kernel。
- 预期：7B 回收 2.5–3.5ms（prefill -4~6%），0.6B 16K 回收 8–12ms（prefill -2~3%）；仍不足以让 INT8 prefill 快过 FP16，但能把 +5.9% 压到 +1~2%。

> 类型方向说明（避免混淆）：
> - **prefill 写入**：K/V 由 attention 产出时是 FP16；为了写 INT8 缓存，`runtime.py:41` 的 `quantize()` 先做 FP32 计算，再 `.to(torch.int8)` 存储；`runtime.py:126-139` 的 `keys.float().mean()/abs().amax()` 是 scale/center 的 FP32 reduction；`runtime.py:145-153` 的 `pspkv_int8_prefill.write` 才落 INT8。这里的“Cast 到 FP32”只发生在量化预处理，不是把 INT8 转 FP16。
> - **decode 读取**：`runtime.py:332-334` 的 FIA 用 `key_antiquant_scale/value_antiquant_scale` 做 INT8→FP16 的 fused antiquant（在 kernel 内反量化，不物化全局 FP16 KV 张量）；profile 里 7B 的 FIA +0.281ms/步就是这部分开销。
> - 所以两段方向相反：prefill 是 FP16→INT8 写，decode 是 INT8→FP16 读；“避免 Cast 到 FP32”只针对 prefill 量化预处理的全局临时张量。
- 进一步把量化写与上一层 attention/MLP 重叠（双缓冲 + 独立 stream），隐藏剩余 1–2ms。

### P1：decode FIA 的 INT8 antiquant 优化

- 7B 的 INT8 FIA 慢 0.281ms/步，0.6B 快 0.291ms/步；先确认 FIA 的 `key_antiquant_scale` 路径是否走到最优 tiling/layout，尝试 `BNSD`、`sparse_mode`、不同 `block_size`/`num_kv_heads` 组合。
- 去掉独立的 `WriteDecode`（0.089/0.127ms），把量化写融进 FIA 的输出/下一层输入；或 decode 完全不写回 INT8，只保留 FP16 KV（batch1 推荐）。
- 若必须 INT8 decode：试 `attend_cube_opt`（`npu_quant_matmul` 的 INT8 Cube）与 FIA antiquant 两条路，比较精度与 0.1–0.3ms/步的收益；用 `cube_utilization` 与 FIA 时间验收。
- 不建议在 batch1 做“先反量化到 FP16 再算”的显式物化：那会多一次 FP16 KV 写/读，抵消 KV 减半。

### P2：量化参数与数值策略

- 用静态校准 scale/zero-point（msmodelslim 离线）替代每步 `ReduceMax/ReduceMean`；KV 动态范围随请求变化，需要 per-head/per-channel + 离群值保护；先做精度回归（NLL/token 一致率）再上线。
- K/V 可分开：K 对 attention score 更敏感，V 对输出更敏感；尝试只量化 V 或只量化 K（配合 FP16 的另一半），看能否在精度与带宽间折中。
- 保留 sink tokens / 首尾层 FP16；长上下文中间层才 INT8。

### P2：长上下文 + 大 batch 才是 INT8 KV 的战场

- 控制实验：batch8/16 对称 graph 下 INT8 净收益 +3.66%/+1.98%，decode 快 7.04%/5.64%，prefill 仍慢 5.75%；batch1 无收益。
- 继续往 batch32/64、32K/128K 推：KV 流量占比上升后，INT8 的带宽收益才可能覆盖 antiquant；但 prefill 量化写仍要融合，否则 prefill 继续亏。
- 指标：以 `decode step`、`TTFT`、`KV 流量占比`、`cube_utilization`、`free` 四项验收；不要只看 total。

## 5. 建议的下一步实验（需要再次申请卡）

1. 在 `controlled_benchmark.py` 增加 `fused_quant_write` 变体（单 kernel 量化写），同进程四轮交替，对比 baseline/int8_fused/int8_fused_quant；先 7B 512→64 和 0.6B 16K→512。
2. 增加 graph 变体（FP16/INT8 各一组），验证 free 是否从 28.6/45.9ms 降下来；graph 是 batch1 的主收益。
3. batch 8/16/32 + 8K/32K 扫描，画“KV 流量占比 vs INT8 净收益”曲线，确定启用阈值。
4. 精度：token 一致率、NLL、长上下文 needle/召回；INT8 KV 的误差随上下文累积，不能只看 64 token。

## 6. 复现

```bash
# 采集（停 phase3 后，卡 1/4）
PSPKV_INT8_CARD=1 PSPKV_INT8_RESULTS=/root/zhang/.../profile-7b-b1-$(date +%H%M%S) \
  bash run_profile.sh /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-7B 512 64 16

# 分析
.venv/bin/python ascend/int8_kv_opt/analyze_int8_profile.py \
  ascend/results/2026-11-12-int8-opt/profile/profile-7b-b1-130829/profile
```

产物：

- `ascend/results/2026-11-12-int8-opt/profile/profile-7b-b1-130829/profile/int8-profile-metrics.json`
- `ascend/results/2026-11-12-int8-opt/profile/profile-06b-16k-b1-130832/profile/int8-profile-metrics.json`
- 采集脚本：`ascend/int8_kv_opt/profile_int8.py`
- 分析脚本：`ascend/int8_kv_opt/analyze_int8_profile.py`
- 运行脚本：`ascend/int8_kv_opt/run_profile.sh`

## 7. 最终判断

- **batch=1：INT8 KV 没有提速空间**；当前 +0.4~0.8% 的差距不是调参能解决的，是“KV 带宽不在关键路径 + prefill 量化写增加 Vector 工作 + decode host 下发占 65–86%”共同决定的。
- **要提速 batch=1**：先 graph/launch，再考虑量化；不要为了 INT8 而 INT8。
- **要发挥 INT8 KV**：长上下文（32K+）、大 batch（≥8–32）、融合量化写、INT8 FIA/Cube 调优；容量收益（KV 减半）始终成立，但需和精度风险一起评估。

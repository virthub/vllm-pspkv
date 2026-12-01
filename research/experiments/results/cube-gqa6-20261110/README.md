# FP16 KV Cube 内核：GQA=6 支持、decode 段归因与 batch 矩阵

环境：Ascend 910B3（64 GB HBM，单卡），镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，
CANN 9.0.0，静态 batch 的 `ascend/fp32_model_experiment.py` harness：`block_size=128`、
512 ctx + 64 output、greedy、`--quantize-after-prefill`。表中每个数字是 `--rounds` 轮的
**中位数**，百分比是**同一轮内** fp16_cube / fp32_torch 比值的轮中位数（抵消跨 session
的基线漂移，见第 5 节噪声说明）。

## 1. 背景

`psp_kv_fp32_cube.attention` 是 PSP-KV 在 Ascend 上的 fused attention：KV 以 FP16 存、
反量化到 FP32 后在 Cube 单元上做 attention。它的 host 守卫原本只允许
`heads / kv_heads <= 4`，于是 Qwen2.5-1.5B（12 个 query head / 2 个 KV head，GQA=6）
只能退回 vector 内核。

## 2. GQA=6 修复

守卫本身是保守的，内核早就是 16 行宽度的设计（`M=16` 的 Cube tile、softmax 状态按 16
头分配、`Brcb` 一次广播 8 头、V 侧 `ZeroPad` 把 `group..15` 行清零）。放开守卫后暴露了
两个只在 `group > 4` 时触发的真实 bug：

1. **临时区越界**（数值错）。`F32CubeRowReduce` 的第一段把
   `group * (CUBE_TILE / 64)` 个 partial 连续写进 `reduce[0..)`，而 online-softmax 的
   状态数组从 `reduce[128]` 开始：`group=4` 恰好 128 个 float 卡在边界（所以
   GQA 1/2/4 全对），`group=6` 写 192 个覆盖 `rowMax/maxima`，`group=8` 写 256 个覆盖
   到 `denoms`。
2. **repeatTimes 溢出**（硬件异常）。第一段的 `WholeReduceMax` repeatTimes 是 8-bit
   字段，`group * (CUBE_TILE/64)` 在 `CUBE_TILE=2048, group=8` 时等于 256 > 255 → 硬件报
   `VEC instruction error: the ub address out of bounds` / 507015。

修法（`ascend/native/pspkv_fp32_cube_pipe.asc`）：

- 新增 `CUBE_RED_PARTIALS = CUBE_TILE/64`、`CUBE_RED_ROWS = 16`、
  `CUBE_RED_STATE = CUBE_RED_ROWS * CUBE_RED_PARTIALS`、
  `CUBE_RED_FLOATS = CUBE_RED_STATE + 5*32`；UB 里 `InitBuffer(rBuf, CUBE_RED_FLOATS*4)`；
- 状态数组整体后移到 `reduce[CUBE_RED_STATE]` 起；
- `F32CubeRowReduce` 按 `rows_per_call = 255 / CUBE_RED_PARTIALS`（tile 2048 → 7）分批
  调用 `WholeReduceMax/Sum`；
- host 守卫放宽到 `heads / kv_heads <= 8`（`group=16` 时 `group*CUBE_TILE*4 = 128 KB`
  概率缓冲 + decoder staging + q/a 缓冲会超过 192 KB UB）。

算子级门禁 `ascend/check_fp32_cube_gqa_npu.py`（合成张量，batch 4、capacity 4096、
lengths 37/1024/2048/2100，half/float × splits 1/2/4）在修复后 `group ∈ {1,2,4,6,8}`
全部 `max_abs <= 5.96e-8`；修复前 `group=6` 的 `max_abs` 是 5.6e-3、`group=8` 是 NaN 并
崩溃。

## 3. decode 段归因

### 方法

内核自带编译期开关 `PSPKV_CUBE_PROFILE`：置 1 后每个 `(seq, kv_head, split)` job 在
split partial 之后写 8 个 `uint64` 计数器（`GetSystemCycle`）：

| 字段 | 含义 |
| --- | --- |
| 0 | KV decode：K tile 的 MTE2 + FP16→FP32 cast |
| 1 | QK matmul（Cube）+ 分数 tile 拷进 UB |
| 2 | softmax：`Muls(scale)` + `exp` + 两次归约 + 概率 DMA（VEC） |
| 3 | PV matmul（Cube）+ 累加 |
| 4 | total job 周期 |
| 5 | 处理的 page 数 |
| 6 | prefetch：下一页 K tile 的 decode |
| 7 | 等 sibling sub-block 的 V tile |

探针 `ascend/probe_cube_profile_npu.py` 用 Qwen2.5-1.5B 形状（12/2 head、head_dim 128）
的合成张量调用 prof 版本算子，按 `job % cores` 求每个核的周期和取最大得到临界路径。
计数器固定 50 MHz（实测 wall / 周期和的比例随 batch 单调变化，说明差值是 ~42–95 µs 的
launch + merge + sync 固定开销）。msprof 在本机只到 block 粒度（`--aic-metrics=PipeUtilization`
能给出 Cube/VEC/MTE2 利用率），段间细分用的是上面的内核计数器。

### 结果（512 ctx + 64 out，splits=4）

| 段 | fp16 KV B=1 | fp32 KV B=1 | fp16 KV B=16 | fp32 KV B=16 |
| --- | --- | --- | --- | --- |
| KV staging（MTE2+cast） | 24.6% | 18.4% | 22.8% | 18.1% |
| QK matmul | 40.4% | 43.8% | 41.5% | 44.1% |
| softmax（VEC） | 7.8% | 8.6% | 8.1% | 8.5% |
| PV matmul | 27.3% | 29.2% | 27.7% | 29.3% |
| 等 V tile | 0.5% | 0.5% | 0.3% | 0.3% |
| kernel 时间 | 44.5 µs | 41.2 µs | 300.9 µs | 284.1 µs |

整 tile（length = 2048，一次读满 `CUBE_TILE`）时 FP32 走 direct 路径、decode 段为 0，
FP16 仍必须 staging：kernel 302.1 µs vs 234.3 µs（FP16 多 29%），其中 staging 占 23.5%。

### 结论

- KV 读 + cast 约占内核 1/4，其中**纯 cast 约 5–6%**（B=16、512 ctx：68.6 µs vs 51.4 µs）。
- VEC softmax 只占 8%，`Muls(scale)` 是其中 4 个 VEC 步骤之一 → 把 scale 折进 Q 最多省
  1–2%，不值得单独做改动。
- per-page 反量化在当前「全 FP16 + 算子内 cast」下没有收益点：反量化就是已统计的 cast；
  加 per-page scale 只会再多一次乘法。它只在 FP8/FP4 KV 时才有意义。
- 真正的杠杆是 **staging 双缓冲**（分块预取，与 Cube 计算 overlap）：直连路径证明 Cube
  能直接吃 GM，FP16 现在是「整页 decode 完再算」，23% 完全暴露。注意这一项在 512 ctx
  只值 0.1% 的端到端（见第 5 节），要在长上下文才划算。
- 短上下文还有一项：batch=1 时只有 `B * kv_heads` 个 job 有活（1.5B → 2/20 核），
  按 query head 再拆 job 才能把 20 个核用满。
- **batch=1、512 ctx 时 attention kernel 只有 ~44 µs，占单步 ~35 ms 的 0.1%**；launch
  开销本身就和 kernel 一样大。模型级 5–8% 的差别来自「用 1 个 fused kernel 替掉 torch
  每层多个小 kernel」，不是量化省带宽。

## 4. 调参：splits 与 CUBE_TILE（512 ctx）

`cap = ceil((512+64)/128)*128 = 640`，`pages = ceil(576/2048) = 1`，所以 512 ctx 下
`splits > 1` 只是多出空 split 的 partial 写出 + merge；`CUBE_TILE=1024` 与 2048 等价。

A/B（同卡、同 session、rounds=4，每组都是 fp32_torch 与 fp16_cube 同轮对比）：

| model | splits | fp32_torch ms | fp16_cube ms | delta |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | 1 | 2298 | 2138 | −6.6% |
| Qwen2.5-1.5B | 4 | 2444 | 2287 | −7.1% |
| Qwen2.5-1.5B | 8 | 2360 | 2161 | −8.3% |
| Qwen3-1.7B | 1 | 2748 | 2599 | −4.4% |
| Qwen3-1.7B | 4 | 3009 | 2786 | −6.4% |
| Qwen3-1.7B | 16 | 2958 | 2794 | −5.8% |

同一脚本内基线自身就有 2298→2444 ms 的漂移（6%），splits 带来的 1–2 pp 差别落在噪声里。
结论：**短上下文用 `splits=1`**（开销最小），长上下文按 `pages` 给；CUBE_TILE 保持 2048。

## 5. 四 batch 矩阵（512 ctx + 64 out，splits=1，greedy token 100% 一致）

两遍合并（`f-*` rounds=3 与 `m2-*` rounds=2，delta 取两遍轮中位数的平均）：

| batch | model | fp32_torch ms | fp16_cube ms | delta | fp32_cube | KV cache MB | token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Qwen3-0.6B | 2952 | 2781 | −6.2% | – | 140→70 | ✅ |
| 1 | Qwen2.5-1.5B | 2511 | 2301 | −7.7% | −7.8% | 35→18 | ✅ |
| 1 | Qwen3-1.7B | 3258 | 3007 | −6.0% | – | 140→70 | ✅ |
| 1 | Qwen3-4B | 3592 | 3507 | +0.1% | – | 180→90 | ✅ |
| 4 | Qwen3-0.6B | 2876 | 2633 | −7.3% | – | 560→280 | ✅ |
| 4 | Qwen2.5-1.5B | 2449 | 2280 | −6.5% | −7.5% | 140→70 | ✅ |
| 4 | Qwen3-1.7B | 3059 | 2820 | −6.7% | – | 560→280 | ✅ |
| 4 | Qwen3-4B | 3875 | 3731 | −5.3% | – | 720→360 | ✅ |
| 8 | Qwen3-0.6B | 2930 | 2783 | −6.3% | – | 1120→560 | ✅ |
| 8 | Qwen2.5-1.5B | 2511 | 2332 | −5.2% | −4.3% | 280→140 | ✅ |
| 8 | Qwen3-1.7B | 3074 | 2979 | −5.2% | – | 1120→560 | ✅ |
| 8 | Qwen3-4B | 4571 | 4175 | −8.0% | – | 1440→720 | ✅ |
| 16 | Qwen3-0.6B | 3155 | 2887 | −9.1% | – | 2240→1120 | ✅ |
| 16 | Qwen2.5-1.5B | 2865 | 2769 | −5.0% | −6.7% | 560→280 | ✅ |
| 16 | Qwen3-1.7B | 3418 | 3209 | −8.5% | – | 2240→1120 | ✅ |
| 16 | Qwen3-4B | 4927 | 4678 | −5.2% | −5.2% | 2880→1440 | ✅ |

16 格平均 **−6.1%**（最好 −9.1%，最差 +0.1%），KV cache 显存正好减半，token 全部一致。

两个要点：

- **`fp32_cube` 列**（同一个 fused kernel、FP32 KV）也在 −4% ~ −8% ⇒ 速度收益主要来自
  fused kernel 替掉 torch 的逐层小 kernel；**FP16 量化的收益在 512 ctx 基本测不到**
  （对比同格 fp16_cube 与 fp32_cube，差异在噪声内）。KV 量化的速度收益需要长上下文
  （attention 占比上来）才能体现；它稳定拿到的是**显存减半**。
- Qwen3-4B、batch=1 是唯一没收益的格子（两遍 −2.4% / +2.5%）：4B 有 32 个 query head /
  8 个 KV head，torch 的 batched BMM 在这个形状上已经很快，而我们的 `splits=1` 只有
  8 个 job（20 核没用满）。

### 噪声说明

同一配置重复跑，`fp32_torch` 基线总时在 2298–2576 ms 之间漂（6–10%），同 run 内单轮
也有 3–11% 抖动（例如某格 fp32_torch 三轮 2408 / 2971 / 2511 ms）。因此本表一律用
**同轮配对比值的中位数**，且在矩阵进行时另有一组 A/B 在卡 4 上并发（会引入 ±2–3 pp
抖动）；单格差异小于 3 pp 不要当结论。

## 6. 下一步

1. **KV staging 双缓冲**：24% 的内核时间，长上下文才划算，但和 batch 无关，做一次到处受益。
2. **短上下文按 query head 拆 job**：batch=1 时 1.5B 只用 2/20 核、4B 用 8/20 核；
   这也解释了 4B/b=1 没收益。
3. 长上下文矩阵（4K/8K/16K × batch 1/4/8/16），那时 KV 读才是瓶颈，FP16 才有速度收益。

## 复现

```bash
# 算子级门禁
CARD=4 bash /root/zhang/pspkv-gqa6-20261110/run_gqa6.sh   # half-s1 / half-s4 / float-s2

# decode 段归因（需要 prof 版本 .so）
cd /root/zhang/pspkv-gqa6-20261110
CARD=4 BATCHES=1,4,8,16 LENGTHS=512,2048 SPLITS=4 OUT=prof.json bash run_probe.sh

# 四 batch 矩阵（splits=1、rounds=3）
CARD=1 GROUP=06b15b bash run_final.sh
CARD=7 GROUP=17b4b bash run_final.sh
```

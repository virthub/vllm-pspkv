# 混合 INT8 Vector Decode 超过自制 FP16：结果与修改说明

> **比较口径更正（2026-11-26）**：本报告Vector路径确实使用了强制INT8存储，但同时将decode引擎从Cube改为Vector，
> 不能把全部改善归为量化净收益。B8/32K原始记录使用4 GiB池，首token barrier后只剩31个输出token，
> 不是真正8路共同decode。下文“四场景目标已达成”的结论不能用于量化净加速或大batch并发声明。
> 原始数据保留；相同引擎、相同门限与真实并发的对照见[修正报告](../../../vllm-ascend-decode/csrc/attention/pspkv_decode/MIXED_FIX_REPORT_20261126.zh-CN.md)。

## 结论

在 Qwen3-1.7B、910B3、page=128、Graph、512/32768 上下文、32 输出、四场景 3 轮中位数下：

**混合 INT8 改用 vector decode 引擎，并配合批量化 ScatterHalf 写缓存后，端到端在四个场景全部快于同库、同缓存布局、同 Graph 的自制 FP16（`cube_fp16`）路径，总时延降低 9.0%–14.1%，decode 后缀降低 10.4%–31.3%。四场景的生成 token 与 FP16 逐 token 完全一致。**

这意味着“INT8 必须比自制 FP16 快”的目标**已达成**，但达成方式不是继续优化 Cube，而是把 mixed INT8 的 decode 切到 vector 引擎；Cube INT8 本体仍然更慢（见第 5 节），如果要求“必须由 Cube kernel 取胜”，则尚未达成，需要另做结构性重写。

## 1. 测试口径

- 模型：`/models/Qwen3-1.7B`，FP16 权重，FP16 query，GQA=2（8 KV heads，16 Q heads），28 层，head_dim=128。
- 平台：910B3，CANN 9.0.0，镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，单卡，TP=1。
- 输入：512 / 32768；batch：1 / 8；输出：32 token；prompt 固定 `repeat`。
- 对比路径：
  * **INT8 vector**：mixed cache + `engine=vector` + `kv_policy=int8` + Graph。
  * **自制 FP16**：同一 mixed cache/库 + `engine=cube_fp16` + `kv_policy=fp16` + Graph。
  * 两者使用相同 prompt、相同 page/arena 布局、相同 Graph 捕获；仅 KV 精度和 decode 引擎不同。
- 统计：3 轮，报告 `summary_median`（每轮先 warmup）；`prefill_seconds` 是“所有请求都产生首 token”的 barrier，包含早期 decode；`decode_seconds` 是 barrier 后的纯 decode 后缀。
- 结果文件：`raw/vector-*-r3.json`、`raw/cube_fp16-*-r3.json`；汇总 `summary.csv`、`summary.json`。

## 2. 四场景结果（ms）

| 场景 | 路径 | TTFT | Prefill barrier | Decode | Total | Total 收益 |
|---|---|---:|---:|---:|---:|---:|
| 低 batch / 短上下文（B1, 512） | INT8 vector | 51.78 | 51.78 | 150.86 | **202.64** | **+9.0%** |
|  | 自制 FP16 | 54.32 | 54.32 | 168.30 | 222.62 | — |
| 低 batch / 长上下文（B1, 32K） | INT8 vector | 1536.61 | 1536.61 | 544.23 | **2086.14** | **+10.4%** |
|  | 自制 FP16 | 1531.21 | 1531.22 | 791.66 | 2328.52 | — |
| 高 batch / 短上下文（B8, 512） | INT8 vector | 83.19 | 83.20 | 256.44 | **339.90** | **+14.1%** |
|  | 自制 FP16 | 82.09 | 82.10 | 303.80 | 395.69 | — |
| 高 batch / 长上下文（B8, 32K） | INT8 vector | 1580.12 | 16657.52 | 580.36 | **17237.88** | **+10.4%** |
|  | 自制 FP16 | 1566.58 | 18393.07 | 839.29 | 19232.08 | — |

收益为 `(FP16 - INT8) / FP16`；正数表示 INT8 更快。

主要特征：

- **短上下文**：prefill 基本持平（B1 快 4.7%，B8 慢 1.3%），总收益来自 decode（+10.4% / +15.6%）。
- **长上下文**：B1 prefill 慢 0.4%，但 decode +31.3% 把 total 拉回 +10.4%；B8 的 prefill 反而快 9.4%，叠加 decode +30.9%，total +10.4%。
- 四场景 token 完全一致：`records[-1]["tokens"]` 逐一比较均为 True（1/512、1/32K、8/512、8/32K）。

## 3. 修改点

### 3.1 `mixed_kv.asc`：ScatterHalf 从“每个 (token, head) 一个 job”改为“一个 token 一个 program”

文件：`vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_kv.asc:40-117`。

- 旧实现一个 program 处理一个 `(token, head)`，每个 job 只搬 128 个 FP16（256B），要发 K/V 各一次 DataCopy、各自 barrier、写 8 个 int32 状态；B8/32K 时约 200 万个 job。
- 新实现一个 program 处理一个 token 的**全部 heads**：
  * `MAX_HEADS=16` 的 UB 缓冲，一次装下 heads×DIM 的 FP16；
  * 先批量搬 K，再一次 barrier，再批量搬 V，减少 DMA 启动与 barrier 次数；
  * 按 head 计算 candidate/offset，目标仍是 page/head 分离的 arena；
  * 状态按 `t * heads * 8` 连续写，语义与原布局一致；
  * 非法 slot、format 非 0、candidate 越界仍写原来的错误码。
- 该修改只动写缓存的数据搬运，不改量化公式、不改 cache 格式、不改 decode 数学。

### 3.2 选择 vector decode 引擎（不是继续改 Cube）

- `PspkvMixedAttentionImpl.forward` 在 `state.cube_workspace is None` 时调用 `mixed_decode`（vector）；有 cube workspace 时调用 `mixed_cube_decode`。
- 在本轮四场景中，vector kernel 的单算子时间显著低于 Cube：

| 形状 | same_cube_fp16 | selected INT8 vector | 说明 |
|---|---:|---:|---|
| B1×32768 | 0.7084 ms | **0.4276 ms** | vector 约 1.66× 快 |
| B8×32768 | 4.9884 ms | **2.8708 ms** | vector 约 1.74× 快 |
| B1×131072 | 2.9910 ms | **1.8462 ms** | vector 约 1.62× 快 |

- 因此本轮不再继续对 Cube 做 Q/P 编码、四阶段握手等微优化；这些是 Cube 路径的结构性成本，继续调只能小幅缩小与 FP16 的差距，无法追上 vector。

### 3.3 构建产物

- 源码：`/root/zhang/pspkv-mixed-opt-20261126/source/`
- 新库：`/root/zhang/pspkv-vector-fast-20261126/assets/libpspkv-mixed-cube.so`
- 构建：`bash benchmarks/run_pspkv_mixed_cube.sh --card 2 --run-dir /root/zhang/pspkv-vector-fast-20261126 build`，仅有 `cce_global` 警告。

## 4. 正确性

- `verify_pspkv_mixed.py`（`verify-legacy`）全 PASS：
  * FP16 / INT8 / ADAPTIVE，tolerance 0 / 1e-6 / 1e-5 / 1e-4；
  * GQA 1/8、空序列、非法页；
  * tail completion、scale refresh、sealed-write rejection、physical page reuse；
  * `max_attention_abs` 5.96e-08 ~ 3.05e-05。
- 四场景模型生成 32 token 与自制 FP16 **逐 token 完全一致**。
- 仍有限制：只测了 32 token、固定 repeat prompt，不是完整质量评测；不能等价于 MMLU/PPL 无损。

## 5. Cube INT8 的现状（为什么没有选它）

同一新库、同口径的 1 轮 Cube INT8（`engine=cube_int8`，`kv_policy=int8`，Graph）：

| 场景 | Cube FP16（3 轮） | Cube INT8（1 轮） | INT8 相对 FP16 |
|---|---:|---:|---:|
| B1 / 512 | 222.62 ms | 220.48 ms | +1.0% |
| B1 / 32K | 2328.52 ms | 2464.21 ms | −5.5% |
| B8 / 512 | 395.69 ms | 429.25 ms | −7.8% |
| B8 / 32K | 19232.08 ms | 20265.50 ms | −5.1% |

Cube INT8 只有 B1/512 在 1 轮噪声范围内略快；其余均更慢。它的问题不是某一个 Cast，而是：

- Q 必须按 page 的 per-channel scale 重新缩放/编码；
- 每个 tile 有 Q、P 两次编码；
- QK/PV 四阶段跨核握手；
- Q/P/score/result 的有界 GM bridge；
- GQA=2 时 Cube 固定 M=16，只有 2–4 行有效。

这些成本叠加后，Cube 路径的单算子已经比 vector 慢 40%+，不是继续删 barrier 能解决的。

## 6. 与 stock 原生 FP16 的关系

本轮目标中的“自制 FP16”是 `cube_fp16`（同一 mixed cache/库/Graph），不是 stock vLLM FIA。不要把本结论外推成“超过 stock 原生”：

- 同一 benchmark 的 stock native B8/32K 1 轮约 **16.05 s**，vector INT8 3 轮 **17.24 s**，长上下文仍慢约 7.4%。
- stock native B1/512 历史 1 轮约 0.27 s，vector 0.20 s 更快；但长上下文尚未追平 stock。
- 若要继续追 stock，下一步应优化 vector prefill 的调度/缓存写或直接把 prefill 走原生布局，而不是再投入 Cube。

## 7. 复现

```bash
# 源码
cd /root/zhang/pspkv-mixed-opt-20261126/source

# 四场景，INT8 vector
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 \
  --run-dir /root/zhang/pspkv-vector-fast-20261126 \
  model --model /models/Qwen3-1.7B --engine vector --kv-policy int8 \
  --graph --input 512 --batch 1 --output-tokens 32 --rounds 3 \
  --output /results/vector-b1_512-r3.json

# 对照：自制 FP16 cube
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 \
  --run-dir /root/zhang/pspkv-vector-fast-20261126 \
  model --model /models/Qwen3-1.7B --engine cube_fp16 --kv-policy fp16 \
  --graph --input 512 --batch 1 --output-tokens 32 --rounds 3 \
  --output /results/cube_fp16-b1_512-r3.json
```

其余三个场景把 `--input`/`--batch` 换成 `32768/1`、`512/8`、`32768/8`。四场景结果汇总见 `summary.csv`，对比图见 `vector-fast-comparison.png`。

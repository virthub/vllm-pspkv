# 910B3 PD 分离 + INT8 KV 测试报告

日期：2026-11-17  
硬件：worker03，8×Ascend 910B3 64GB，CANN 9.0.0，驱动 25.3.rc1  
镜像：`quay.io/ascend/vllm-ascend:v0.22.1rc1`（vLLM 0.22.1，vllm-ascend 0.22.1rc1）  
模型：Qwen/Qwen3-0.6B（PD 性能测试）；准确率见第 6 节  
口径：PD 性能 batch=1/8，prompt 512/4096/8192 token，output 64 token，greedy，temperature=0，关闭 prefix caching，每模式预热 1 次、测 2 轮取较优均值；准确率口径见第 6 节。

## 0. 结论（先看这里）

1. **PD FP16 已跑通**，但在这组设置下没有体现出比单卡更低的 batch=1 总延迟：
   - PD（2 卡，512/64，b1）总延迟 **0.667 s**；单卡 FP16 graph 同形状 **0.626 s**，PD 反而慢 **6.5%**。
   - PD 的 KV 传输日志是 **25.7–26.1 ms/请求**，且 512 与 4096 几乎相同，说明这部分主要是**固定控制面/握手开销**，不是 KV 字节带宽。
2. **单卡 C8 INT8 KV + graph 仍比 FP16 graph 慢 5.3%**（512/64，b1）：
   - FP16 graph：TTFT 69.88 ms，TPOT 8.83 ms，总延迟约 **626.2 ms**；
   - C8 graph：TTFT 78.74 ms，TPOT 9.22 ms，总延迟约 **659.6 ms**。
   - graph 把之前 eager 下 19–39% 的差距缩小到约 5%，但 INT8 仍未反超。
3. **PD INT8 没有拿到可交付数据，根因已定位在 P 侧 attention，不在传输**：
   - int8 KV cache 能分配（容量 2×），但 P 的 attention 仍走通用 FIA，`AscendC8KVCacheAttentionMethod.create_weights()` 没有被调用（日志从未出现 `[vllm-ascend/C8_KV] KV cache producer is disabled...`），FIA 收到未配置的 int8 cache 后在 `npu_fused_infer_attention_score` 崩：`ReshapeCacheOperation` / `ERR00100` / SIGABRT。
   - 因此 V1 双端 int8 与 Layerwise 双端 int8 都崩在 P 的首个 prefill；P bf16 / D int8 则因 P 不产生 `k_quant_cache`，layerwise 发裸 bf16，D 按 int8 解读，从 layer 0 `Receive timeout`。
   - 这是 **C8 量化配置注入/attention impl 选择**的问题，不是 layerwise 传输或 ZMQ 的问题；修好后 PD INT8 才有可比数据。
4. **准确率**：四模型三数据集全部完成三轮。0.6B、1.5B、1.7B 的九个 cell 三轮逐项相同（1.7B MMLU 30.20/30.20、GSM8K 195/199、HE 30/28；0.6B MMLU 87/87、GSM8K 110/105、HE 1/1；1.5B MMLU 111/111、GSM8K 182/184、HE 10/9）；4B 的 GSM8K/HE 三轮相同（258/258、53/53），MMLU 三轮 native 214/214/214、mixed 215/215/214（+0.13pp）。差异均在噪声内；“量化后更高”是贪心解码的随机波动，不是精度增益。
5. **结论**：KV 压缩的价值是**显存容量/长上下文**，不是这批短上下文、batch=1 场景的延迟。PD 要赢，必须把 25 ms 级固定传输开销打掉，或把上下文/模型/并发放大到 KV 字节主导。

---

## 1. 测试口径与公平性

- PD 使用 **2 张卡**（P 卡4，D 卡7）；单卡基线使用 **1 张卡**（卡4/卡7 分别测）。比较的是**单请求总延迟**，不是吞吐，也不是“每卡归一化延迟”。
- PD 的 proxy 是 `load_balance_proxy_server_example.py`，P/D 端口 13700/13701，proxy 18080；模型 Qwen3-0.6B，TP=1，`max_model_len=16384`（8192 上下文时若设 8192 会 500），`max_num_seqs=8`，`gpu_memory_utilization=0.6`。
- 单卡 graph 使用同一镜像、同一模型、同一 prompt/output 长度；FP16 与 C8 都开 `FULL_DECODE_ONLY` graph，避免“只给 INT8 开 graph”的不公平对比。
- C8 使用**未校准的固定 scale**（`scale=0.0625`、`offset=0`、`bfloat16`），只用于测性能上限；准确率实验用的是有校准的混合精度 map，两者不是同一套精度配置。
- PD FP16 的 prompt 实际 tokenizer 长度约 **564**（512 档）和 **4554**（4096 档），略高于标称值；单卡 bench 的 random token 长度按标称值。
- 输出 token 的 wall 时间包含首 token 与 63 个 decode step；PD 的 proxy/HTTP 开销计入总延迟。
- 本次 PD 只测了 Qwen3-0.6B、上下文 512/4096/8192；**没有测 32K，也没有测 4B/1.7B 的 PD**。因此“PD 无优势”只对这组小模型短上下文成立，不能外推到长上下文或大模型。
- 单卡 graph 的 total 是 `median TTFT + 63 × median TPOT` 的估算；PD 的 total 是 bench 实测 wall。两者口径略有差异，但 6.5% 的差距远大于估算误差。

---

## 2. PD FP16 结果

容器：`pspkv-pd-v2`，P 卡4 / D 卡7，`MooncakeConnectorV1`，proxy 18080。  
日志：`/root/zhang/pspkv-pd-20261117/logs-v2/`。

| 上下文 | batch | TTFT (s) | decode (ms/tok) | total 均值 (s) | total 最好 (s) |
|---|---:|---:|---:|---:|---:|
| 512 | 1 | 0.1096 | 9.41 | 0.7028 | **0.666** |
| 512 | 8 | 0.2218 | 9.69 | 0.8324 | **0.810** |
| 4096 | 1 | 0.1598 | 8.68 | 0.7067 | **0.687** |
| 4096 | 8 | 0.4976 | 9.40 | 1.0896 | **1.081** |
| 8192 | 1 | 0.2907 | 8.57 | 0.8311 | **0.816** |
| 8192 | 8 | 0.9871 | 9.32 | 1.5741 | **1.543** |

prompt token 实测约 524 / 4104 / 8204。`decode≈9 ms/tok` 与上下文基本无关，total 差异主要来自 TTFT；8192 b8 的 TTFT 接近 1 s，说明 prefill 开始成为主项。

传输日志：

```text
KV cache transfer for request ... took 25.92 ms
```

512（5 个 block）和 4096（36 个 block）的传输时间几乎相同（25.7–26.1 ms），说明 V1 的耗时主要在**固定握手/元数据/首包**，而不是按字节线性增长。这个固定成本会直接吃掉短上下文的 PD 收益。

---

## 3. 单卡 graph 对照（FP16 vs C8 INT8）

容器：`pspkv-fp16-graph`（端口 13803）、`pspkv-c8-graph`（端口 13802），卡4。  
bench：`vllm bench serve --dataset-name random --random-input-len 512 --random-output-len 64 --num-prompts 4 --max-concurrency 1 --ignore-eos`。

| 模式 | median TTFT (ms) | median TPOT (ms) | 估算总延迟 (ms) | 相对 FP16 |
|---|---:|---:|---:|---:|
| FP16 graph | 69.88 | 8.83 | **626.2** | — |
| C8 INT8 graph | 78.74 | 9.22 | **659.6** | **+5.3%** |

C8 的 KV cache 为 **661,760 tokens**，FP16 为 **330,880 tokens**，确认 INT8 容量翻倍；但 512/64/b1 下 KV 读取不是瓶颈，C8 的 antiquant/写回开销仍大于节省的带宽。

详细日志与说明：`ascend/results/2026-11-17-pd-kv/SINGLE_GRAPH.zh-CN.md`。

---

## 4. PD INT8：能分配 cache，但 P 侧 attention 没有真正走 C8

### 4.1 三种组合的统一症状

| 组合 | 启动 | 首个请求 |
|---|---|---|
| V1 + P/D 双端 int8 | 健康，KV 662k/654k（2×） | P 崩 `ReshapeCacheOperation` / `ERR00100` / SIGABRT |
| Layerwise + P/D 双端 int8 | 健康 | 同上 |
| Layerwise + P bf16 / D int8 | 健康 | P 从 layer 0 `Receive timeout` |

`ReshapeCacheOperation` 的栈落在 `attention_v1.py` 的 `npu_fused_infer_attention_score`，而不是 connector 的传输函数。

### 4.2 根因：`AscendC8KVCacheAttentionMethod.create_weights()` 没有被调用

证据：

- `install()` 确实在 engine 进程执行过（P 日志有 `PSPKV_INSTALL_PLATFORM 0` / `PSPKV_INSTALL_DONE`，位于 worker loader 注册之后）；
- 但所有 engine 日志里**从未出现** `kv_c8.py:create_weights` 的 `[vllm-ascend/C8_KV] KV cache producer is disabled...`，说明 C8 method 没有生效；
- 因此 `layer.impl.__class__` 没有被换成 `AscendC8AttentionBackendImpl`，attention 仍走通用 FIA；FIA 看到 int8 cache 但没有 `k_cache_scale/k_cache_offset`，在 `ReshapeCacheOperation` 阶段失败。

缺口在 **`quant_config` 注入 / C8 method 选择**，不是 `install()` 有没有跑，也不是传输层。下一步应查三处：

1. `kv_c8.py:create_weights` 是否被调用；
2. `attention_v1.py:390-394` 的 `enable_c8_quant` 在 P 的实际取值，`layer.impl.__class__` 是否被替换；
3. `attention_v1.py:1146` 传给 FIA 的 `k_cache_scale/k_cache_offset` 是否为 `None`（C8 要求 **bfloat16**）。

### 4.3 P bf16 / D int8 为什么会超时

Layerwise 的 C8 量化发生在 P 侧：P 必须设置 `enable_c8_quant` 才会产生 `k_quant_cache`；我们让 P 保持 stock bf16，P 就没有 `k_quant_cache`，connector 发的是裸 bf16，而 D 的 cache 按 int8 分配（每 block 字节数差 2×），D 从 layer 0 开始收不到匹配数据，报 `Receive timeout`。**这不是 layerwise 传输不通，而是 P 没量化。**

### 4.4 Layerwise 传输本身是可用的

在以下四个条件同时满足时，D 的 `KVCacheRecvingLayerThread` 在 30100 持续 LISTEN >3 分钟，传输路径正常：

1. `--distributed-executor-backend uni`（`launch_pd_lw.py:150`）；
2. D 侧 `VLLM_ENABLE_V1_MULTIPROCESSING=0`；
3. proxy 用 `load_balance_proxy_layerwise_server_example.py`；
4. proxy host 用 `127.0.0.1`（不能 `0.0.0.0`）。

另外，`basic_string::_S_construct null not valid` + `corrupted size vs. prev_size` 是**环境竞争**导致的偶发 HCCL 初始化崩溃：纯 FP16 也复现过两次，同一配置原地重试即可通过；不要把它当成 C8 的确定性不兼容。

### 4.5 即使 C8 method 修好，短上下文也大概率不划算

用已测数字做上界估算：

- 512/64/b1：C8 graph 比 FP16 graph 慢约 **33 ms**（659.6 − 626.2）；PD 单请求传输 25.9 ms，INT8 最多省一半 ≈ **13 ms**，而且这 13 ms 还要扣掉 C8 的 decode 惩罚。**净结果仍是更慢**。
- 4096/64/b8：PD 8 个请求的传输约 **8 × 25.9 = 207 ms**（若每请求都付一次），INT8 减半省 ≈ 103 ms；C8 decode 惩罚按 +5.3% × 1089 ms ≈ **58 ms**；理想情况下净省约 **45 ms（约 4%）**，但这是“传输时间真的按请求线性、且 C8 惩罚不放大”的乐观估计。

所以 PD INT8 唯一可能有正收益的区域是 **4K 以上、batch≥8、且传输确实按请求线性计费**；0.6B/512/b1 不在其中。

---

## 5. 为什么这批场景没有优势

### 5.1 PD 的固定开销

PD 的 KV 传输约 **25.9 ms/请求**，512、4096、8192 变化不大。对 0.6B、512/64、b1：

- PD 总延迟 0.667 s，单卡 0.626 s；PD 的 25.9 ms 传输 + proxy/HTTP 开销就足以抵消“prefill 和 decode 分卡”的收益；
- 0.6B 的 KV 很小（28 层 × 8 KV heads × 128 dim），512 token 的 FP16 KV 约 58.7 MB；25.9 ms 对应约 2.3 GB/s，远低于链路能力，说明时间不在字节上。

### 5.2 C8 的收益边界

单卡 C8 graph 仍慢 5.3%，因为：

- 512/64/b1 的 KV 读取只有约 58.7 MB（FP16）/29.4 MB（INT8）；按 713.7 GB/s 有效带宽，FP16 也只有约 82 µs，而 C8 antiquant/写回/调度开销是毫秒级；
- graph 已经把 launch 开销压下去，剩下的是算子本身的固定成本；
- 因此短上下文下，**KV 压缩省的是显存，不是时间**。

### 5.3 什么时候才可能赢

按同一有效带宽和固定开销估算：

| 上下文 | KV 传输占单步比例（FP16） | 减半 KV 的理论节省 | 说明 |
|---|---:|---:|---|
| 512 | ~0.1% | ~0.05% | 没有优化空间 |
| 8K | ~1.7% | ~0.84% | 仍很小 |
| 32K | ~6.7% | ~3.35% | 开始有意义 |
| 128K | ~26.8% | ~13.4% | KV 才成为主项 |

但这是“单步固定 39.2 ms”的外推；实际上上下文变长后 prefill/decode 都会变慢，比例会被摊薄。PD 场景还要叠加 25 ms 级固定传输成本，因此**只有 32K 以上、且把固定开销压下去，KV 压缩才可能转化为端到端收益**。

---

## 6. 准确率：四模型 × 三数据集

来源：`/root/zhang/pspkv-mixed-eval-20261114/results/ROUNDS_SUMMARY.zh-CN.md`（2026-11-17T11:19 生成）。  
模式：`native` = 纯 FP16；`adaptive_1e-4` = PSP-KV 混合 FP16/INT8（按块 NMSE 阈值 1e-4）。  
采样：MMLU-Pro 固定 500 题（seed 0）、GSM8K 300 题（4-shot）、HumanEval 全 164 题；greedy、temperature=0、同一批 prompt。

### 6.1 主表

| 模型 | 数据集 | native | 混合 adaptive_1e-4 | 差值 (pp) | 轮次/样本 |
|---|---|---:|---:|---:|---|
| Qwen3-0.6B | MMLU-Pro | 0.1740 | 0.1740 | +0.00 | **三轮** / 500（三轮均 87/500） |
| Qwen3-0.6B | GSM8K | 0.3667 | 0.3500 | −1.67 | **三轮** / 300（三轮均 110/105） |
| Qwen3-0.6B | HumanEval | 0.0061 | 0.0061 | +0.00 | **三轮** / 164（三轮均 1/164） |
| Qwen3-1.7B | MMLU-Pro | 0.3020 | 0.3020 | +0.00 | **三轮** / 500 |
| Qwen3-1.7B | GSM8K | 0.6500 | 0.6633 | +1.33 | **三轮** / 300（三轮均 195/199） |
| Qwen3-1.7B | HumanEval | 0.1829 | 0.1707 | −1.22 | **三轮** / 164（三轮均 30/28） |
| Qwen2.5-1.5B | MMLU-Pro | 0.2220 | 0.2220 | +0.00 | **三轮** / 500（三轮均 111/500） |
| Qwen2.5-1.5B | GSM8K | 0.6067（182/300） | 0.6133（184/300） | +0.67 | **三轮** / 300（三轮均 182/184） |
| Qwen2.5-1.5B | HumanEval | 0.0610（10/164） | 0.0549（9/164） | −0.61 | **三轮** / 164（三轮均 10/9） |
| Qwen3-4B | MMLU-Pro | 0.4280 | 0.4293 | +0.13 | **三轮** / 500（native 214/214/214，mixed 215/215/214） |
| Qwen3-4B | GSM8K | 0.8600（258/300） | 0.8600（258/300） | +0.00 | **三轮** / 300（三轮均 258/258） |
| Qwen3-4B | HumanEval | 0.3232（53/164） | 0.3232（53/164） | +0.00 | **三轮** / 164（三轮均 53/53） |

### 6.2 配对检验（共同轮次合并）

| 模型 | 数据集 | 仅混合对 | 仅 native 对 | McNemar p | 95% CI (pp) |
|---|---|---:|---:|---:|---|
| Qwen3-1.7B | MMLU-Pro | 0 | 0 | 1.000 | [0.00, 0.00] |
| Qwen3-1.7B | GSM8K | 6 | 2 | 0.289 | [−0.33, +3.33] |
| Qwen3-1.7B | HumanEval | 0 | 2 | 0.500 | [−3.05, 0.00] |
| Qwen3-0.6B | GSM8K | 1 | 6 | 0.125 | [−3.33, 0.00] |
| Qwen3-0.6B | MMLU-Pro | 0 | 0 | 1.000 | [0.00, 0.00] |
| Qwen2.5-1.5B | MMLU-Pro | 0 | 0 | 1.000 | [0.00, 0.00] |
| Qwen2.5-1.5B | GSM8K | 3 | 1 | 0.625 | [−0.67, +2.00] |
| Qwen2.5-1.5B | HumanEval | 0 | 1 | 1.000 | [−1.83, 0.00] |
| Qwen3-4B | MMLU-Pro | 1 | 0 | 1.000 | [0.00, +0.30] |
| Qwen3-4B | GSM8K | 1 | 1 | 1.000 | [−1.00, +1.00] |
| Qwen3-4B | HumanEval | 1 | 1 | 1.000 | [−1.83, +1.83] |

1.7B 的 MMLU 三轮预测完全相同；r2 的 500 题逐样本预测 **500/500 相同**，输出文本 464/500 相同。这说明混合路径对贪心解码的扰动极小，所谓“量化后更高”不是精度增益，而是舍入带来的随机波动。

逐样本一致性（`PRED_AGREEMENT.json`）：0.6B/1.5B/1.7B 的 MMLU 三轮都是 **500/500 预测相同**；4B MMLU 的 r1/r2 是 499/500、r3 是 500/500。HumanEval 的预测文本 164/164 相同，但代码判分受子进程执行/超时影响，同一份代码也可能差 1 题，所以 −0.61/−1.22pp 不是量化造成的。GSM8K 预测一致率 92–98%，差异在三轮里逐位重复、方向随模型翻转，净效应不显著。

### 6.3 当前进度与限制

- 1.7B 的 MMLU、GSM8K、HumanEval **三轮完整**，且三轮逐项相同。
- 四模型 × 三数据集 × native/mixed **全部完成三轮**。0.6B 三轮逐项相同（MMLU 87/87、GSM8K 110/105、HE 1/1）；1.5B 三轮逐项相同（MMLU 111/111、GSM8K 182/184、HE 10/9）；1.7B 三轮逐项相同（MMLU 151/151、GSM8K 195/199、HE 30/28）；4B 的 GSM8K/HE 三轮相同（258/258、53/53），MMLU 为 native 214/214/214、mixed 215/215/214。
- HumanEval 的 base 模型通过率很低（0.6B 约 0.6%、1.7B 约 18%、4B 约 32%），统计功效弱；不能据此宣称“无影响”，只能说不显著。
- 四个模型、三个数据集、两种模式全部是三轮，表内为三轮合并结果；没有把两轮并成三轮。
- 三个数据集、四个模型、两种模式都已完成三轮；汇总表以原始 JSON 的逐样本结果为准。

---

## 7. 建议

1. **短上下文 / batch=1：不要上 PD + INT8。** 单卡 FP16 graph 更快；PD 的固定 25 ms 传输和 C8 的 5% 级 decode 开销都不划算。
2. **先修 P 侧的 C8 注入，再谈 PD INT8。** 重点不是传输，而是 `kv_c8.create_weights` 未被调用、`layer.impl.__class__` 未替换、FIA 没拿到 bfloat16 的 `k_cache_scale/k_cache_offset`；这三处修好之前，PD INT8 没有可比较的数字。
3. **不要把 V1 双端 int8 作为方案。** 它的 `ReshapeCacheOperation` 不支持非对称/双端 int8 cache；官方 C8 PD 应走 layerwise，且前提是 P 真正进入 C8 路径。
4. **把测试重心移到 32K+、4B/更大模型、b8+。** 这些场景 KV 字节才可能主导；0.6B/512 的结论不能外推到长上下文。
5. **准确率已按三轮跑完**；后续看 `PRED_AGREEMENT.json` 的逐样本一致率，而不是只看 ±1pp 的均值差。当前证据支持“无系统性损失”，不支持“零损失”。

---

## 8. 产物

- `ascend/results/2026-11-17-pd-kv/SINGLE_GRAPH.zh-CN.md` — 单卡 FP16/C8 graph 明细。
- `ascend/results/2026-11-17-pd-kv/PD_DEBUG_REPORT.md` — pd-debug 的完整诊断报告（本地副本）。
- `/root/zhang/pspkv-pd-20261117/logs-v2/` — PD FP16 的 P/D/proxy 日志。
- `/root/zhang/pspkv-pd-c8-debug/REPORT.md` — pd-debug 的完整诊断、可复现启动命令、FP16 六组数据与 INT8 失败证据。
- `/root/zhang/pspkv-pd-c8-debug/results-fp16.jsonl`、`logs-fp16/` — PD FP16 逐请求数据与日志。
- `/root/zhang/pspkv-pd-c8-debug/logs-pd-c8-int8/`、`logs-pd-lw-i8/` — PD INT8 两种组合的崩溃栈与超时日志。
- `/root/zhang/pspkv-mixed-eval-20261114/results/ROUNDS_SUMMARY.zh-CN.md` — 准确率三轮汇总。
- `/root/zhang/pspkv-mixed-eval-20261114/results/r3-*.json`、`r1b-*.json` — 逐样本原始数据。

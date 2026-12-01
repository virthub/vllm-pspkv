# 在 8×910B3 集群上跑 Qwen 70B 级模型 + PSP-KV/CP 的可行性评估

- 日期：2026-11-10
- 环境：worker03，Kylin V10 aarch64，8×Ascend 910B3 64GB HCCS，CANN 9.0.0，驱动 25.3.rc1
- 目标：评估在该单机上跑 Qwen 最新 70B 级模型，并在其上叠加我们的推理架构（PSP-KV / CP），看是否有推理增益
- 关联：`ascend/results/2026-11-06-cp-comm/`（此前 0.6B/4B 的 CP、PSP-KV、器件级 profile 结果）

## 0. 结论（先看这里）

1. **“Qwen 最新 70B”这个型号不存在。** Qwen3.5 / Qwen3.6 系列没有 72B：HF-mirror 搜索 `Qwen3.5-72B` 返回空，ModelScope/HF resolve 均 404。Qwen3.5/3.6 已发布的是 4B、9B、27B、35B-A3B、397B-A17B 等。真正的 70B 级选择是：
   - **Qwen2.5-72B-Instruct**（dense，80 层，BF16≈145GB，需下载）；
   - 机器上现成的 **HaiRuo-72B-General**（Qwen2 架构，136GB，可直接当 72B 底座）；
   - 现成的 **DeepSeek-R1-Distill-Llama-70B**（Llama 架构，132GB，只能当 70B 级算力/显存验证，不是 Qwen）；
   - 最新 Qwen 大模型是 **Qwen3.6-35B-A3B**（35B total/3B active，hybrid MoE，67GB，8 卡可跑）和 **Qwen3.5-397B-A17B**（需 2 台 8 卡节点）。

2. **硬件上，72B BF16 在这台 8×64GB 机器上能跑，但余量很小。** TP=4 实测：每卡权重 33.88GiB、KV cache 19.34GiB（253,440 token，4K 上下文下最大并发 61.9），加载 153.8s；b1 端到端 6.69 tok/s，b8 聚合 25.4 tok/s（详见 §6.2）。32K/b8 需要约 20GiB/卡 KV，刚好卡在 19.34GiB 边上，要跑满需把 `gpu_memory_utilization` 提到 0.93–0.95；TP=8 才比较舒服。当前实际可用卡只有 3–4 张（0 号卡故障、1 号卡被其他租户短任务反复占用、2/3/5 长期占用），72B TP=4 需要抢 1 号卡窗口才能复现。

3. **软件上，“我们的 PSP-KV 直接套到 72B”当前不可行。** `vllm/v1/attention/backends/psp_kv_ascend.py:161-163` 显式要求 `tensor_parallel_size == 1`，否则抛 `NotImplementedError("PSP-KV Ascend reference backend supports TP=1 only")`。72B BF16 单卡绝对放不下（>64GB），所以必须先给 PSP-KV 增加 TP 支持，再谈 72B。

4. **CP 也不是“直接开”就行。** 我们现有的 CP 实现基于 HF Transformers，每卡复制完整权重、world=2、无 TP；72B 权重 136–145GB，每卡复制根本放不下。要在 72B 上用 CP，必须是 **TP×CP 混合并行**（权重按 TP 切、序列按 CP 切），这需要新的并行实现，不是改一个开关。

5. **收益预期：短上下文很小，长上下文才有戏。** 72B TP=4、b8：
   - 2K 上下文：KV 只占 decode 每卡流量的 **3.3%**，attention 只占 prefill 线性 FLOPs 的 **3.7%** → PSP-KV 精度压缩/CP 的理论上限只有几个百分点，不值得为此上 72B。
   - 32K 上下文：KV 占 decode 流量 **35.6%**，attention 占 prefill FLOPs **59.7%** → FP8-KV 可省约 17.8% decode 流量，CP 对 prefill 有意义，但要扣掉通信和 decode 变慢。
   - 128K、b1：KV 占 decode 流量 **68.8%**，是 PSP-KV/CP 最值得评估的场景；但 b8/128K 在 TP=4 下 KV 就要 80GB/卡，**放不下**，只能低 batch 或 TP=8。

6. **建议路线**：先协调 4 张空闲卡，用标准 vLLM（无 PSP-KV）跑通 Qwen2.5-72B / HaiRuo-72B TP=4 与 TP=8 基线；同时用现成的 Qwen2.5-14B 单卡验证 PSP-KV 在更大 dense 模型上的收益；然后再做 PSP-KV 的 TP 支持、迁 vLLM 0.22.1、最后做 TP×CP。详见 §9。

### 0.1 可行性评级

| 维度 | 结论 | 依据 |
|---|---|---|
| 硬件：72B BF16 单机 8×64GB | **可行但紧** | TP=4 实测跑通：权重 33.88GiB/卡 + KV 19.34GiB/卡，b8 聚合 25.4 tok/s；32K/b8 需约 20GiB KV，已到边界 |
| 硬件：72B 长上下文 b8 | **不可行** | 64K/b8 需 40GiB/卡 KV，128K/b8 需 80GiB/卡，TP=4 放不下；TP=8 才勉强 |
| 软件：最新 Qwen（3.5/3.6） | **可跑但慢** | 35B-A3B TP=2 实测 b1 2.62 tok/s、b8 11.5 tok/s，GDN linear-attention 在 Ascend 上不成熟 |
| 软件：我们的 PSP-KV 叠加 72B | **当前不可行** | 后端硬性 TP=1；72B 无法单卡；需先做 PSP-KV TP 化 |
| 软件：我们的 CP 叠加 72B | **当前不可行** | CP 每卡复制完整权重；72B 权重 136–145GB/卡，必须 TP×CP 混合 |
| 收益：短上下文（≤2K） | **低** | KV 占 decode 流量 3.3%，attention 占 prefill FLOPs 3.7% |
| 收益：长上下文（32K+） | **有潜力** | KV 占 35.6%（32K）/68.8%（128K），attention 占 59.7%（32K），但要扣通信/显存代价 |
| **总体** | **分阶段推进，不宜直接开跑** | 先 72B 标准基线 + 14B 单卡 PSP-KV 验证，再做 TP 化/版本迁移/TP×CP |

## 1. 模型选择：Qwen 最新系列里没有 70B

### 1.1 Qwen3.5 / Qwen3.6 家族

| 模型 | 参数 | 结构 | BF16 权重 | 8×64GB 单机 | 备注 |
|---|---|---|---|---|---|
| Qwen3.5-4B | 4B dense | 32 层，8 full + linear，16 q/4 kv，head_dim 256 | 8.8GB | ✅ | /data/model-pvc 已有 |
| Qwen3.5-9B | 9B dense | Qwen3.5 dense | ≈18GB | ✅ | HF 有 |
| Qwen3.5-27B / Qwen3.6-27B | 27B dense | Qwen3.5 dense | ≈54GB | ✅（TP1 勉强，TP2 稳） | vllm-ascend 有教程 |
| Qwen3.5-35B-A3B | 35B total/3B active | hybrid MoE，40 层（10 full+30 linear），256 experts/8 active | 67GB | ✅（TP2/TP4） | /data/model-pvc 已有 |
| Qwen3.6-35B-A3B | 35B total/3B active | 同上，2026-04 发布 | 67GB | ✅（TP2/TP4） | 最新可落地 Qwen |
| Qwen3.5-397B-A17B | 397B total/17B active | 大 MoE + 多模态 + MTP | ≈800GB | ❌ | 需 2 台 A3 或 4 台 A2 |
| **Qwen3.5-72B / Qwen3.6-72B** | — | — | — | — | **不存在**（HF API 搜索为空，ModelScope/HF 404） |

证据：`https://hf-mirror.com/api/models?search=Qwen3.5-72B` 返回 `[]`；`search=Qwen3.6` 只返回 `Qwen/Qwen3.6-35B-A3B` 等；ModelScope API 对 Qwen3.5-72B 返回 404。

### 1.2 真正的 70B 级候选

| 模型 | 架构 | 层/heads/kv/head_dim | 上下文 | 权重 | 位置 | 用途 |
|---|---|---|---|---|---|---|
| Qwen2.5-72B-Instruct | Qwen2ForCausalLM | 80/64/8/128 | 32K | BF16≈145GB | 需下载 | 最接近“Qwen 70B”的正统选择 |
| HaiRuo-72B-General-V1.0.0.0 | Qwen2ForCausalLM | 80/64/8/128 | 32K | float16 136GB | /data/models | 现成 72B 底座，架构同 Qwen2.5-72B |
| DeepSeek-R1-Distill-Llama-70B | LlamaForCausalLM | 80/64/8/128 | 128K | BF16 132GB | /data/models | 现成 70B 级，但非 Qwen |
| HaiRuo-72B-General-Int8 | Qwen2 | 80/64/8/128 | 32K | Int8 71GB | /data/models | 单卡仍放不下（71GB>64GB），TP2 可跑 |

**建议**：如果目标是“Qwen 70B”，下载 **Qwen2.5-72B-Instruct**（约 145GB，/data 还有 9.5T，网络可用 ModelScope，需先 `unset http_proxy/https_proxy`）；如果只是验证“70B 级 + 我们的架构”，用现成的 **HaiRuo-72B** 即可，省下载时间。

## 2. 资源现状（2026-11-10 14:00 前后）

| NPU | 状态 | 占用 |
|---|---|---|
| 0 | **故障** | 无进程，但 `rtGetDeviceCount` 报 `Resource_Busy(EL0005)`、`507899`，set_device 失败 |
| 1 | 他人临时占用 | python 进程，约 6–21GB，反复出现/退出 |
| 2 | 他人占用 | VLLMWorker_TP，30.5GB |
| 3 | 他人占用 | VLLMWorker_TP，30.5GB |
| 4 | 空闲 | 约 3.4GB 基础 HBM，无进程 |
| 5 | 他人占用 | VLLMEngineCor，58GB |
| 6 | 空闲 | 约 3.4GB 基础 HBM，无进程 |
| 7 | 空闲 | 约 3.4GB 基础 HBM，无进程 |

- 主机：RAM 1021GB（available 774GB），192 CPU；根分区 238GB 可用；/data 9.5TB 可用。
- 结论：**稳定可用的只有 4/6/7 三张卡**；0 号故障，1 号被其他租户短任务占用；2/3/5 长期占用。
- 72B BF16 TP=4 需要 4 张卡，当前只能等 1 号卡空出来；TP=8 需要 8 张，短期不可能。

### 2.1 容器内设备编号的重要发现

Ascend 容器只挂载选中的 `/dev/davinciN` 时，容器内的驱动会把它们重新枚举为逻辑 **0..N-1**，而不是保留物理编号。因此：

```bash
# 物理卡 1,4,6,7 四个 --device，容器内看到的是 0,1,2,3
docker run ... --device /dev/davinci1 --device /dev/davinci4 \
  --device /dev/davinci6 --device /dev/davinci7 ... \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 ...
```

如果写 `ASCEND_RT_VISIBLE_DEVICES=1,4,6,7`，torch_npu 的 `_device_count_ascend_hal()` 会因为可见列表超过容器内设备数而截断，`device_count()` 变成 1，vLLM 多 worker 调 `set_device(local_rank)` 时报 `EE1001 / 107001`。这是 72B 冒烟第一次失败的根因，已在 `run_smoke_72b.sh` 中修正。之前 CP 实验用的 `ASCEND_VISIBLE_DEVICES` 是自定义 launch 用的变量，不是 vLLM 的。

## 3. 显存与上下文：72B 到底能跑多长

### 3.1 权重与 KV 的基本账

- 72B dense BF16：权重约 136–145GB；TP=4 → 34–36.25GB/卡；TP=8 → 17–18GB/卡。
- KV/token（全模型，按 80 层、8 kv heads、head_dim 128、BF16）：**327,680 B = 320KiB/token**；TP=8 时每卡 40KiB/token，TP=4 时每卡 80KiB/token。
- 每卡 HBM 64GB；vLLM `gpu_memory_utilization=0.9` 时预算约 57.6GB，扣掉权重、激活/workspace 后剩给 KV 约 20GB（TP4）或 38GB（TP8）。

### 3.2 最大上下文（b8 与 b1）

| 场景 | KV 总量 | TP=4 每卡 KV+权重 | TP=8 每卡 KV+权重 | 结论 |
|---|---|---|---|---|
| 72B b8/2K | 5GiB | 1.25+36.25=37.5GB | 0.63+18=18.6GB | 都 ✅ |
| 72B b8/32K | 80GiB | 20+36.25=56.25GB | 10+18=28GB | TP4 勉强，TP8 舒服 |
| 72B b8/64K | 160GiB | 40+36.25=76GB ❌ | 20+18=38GB ✅ | 需 TP8 |
| 72B b8/128K | 320GiB | 80+36.25 ❌ | 40+18=58GB 紧 | 需 TP8，且余量很小 |
| 72B b1/128K | 10GiB/卡（40GiB 总量） | 10+36.25=46GB ✅ | 5+18=23GB ✅ | 单请求长上下文可行 |
| DeepSeek-70B b8/128K | 320GiB（同上） | 放不下 | 58GB 紧 | 同 72B |
| Qwen3.5-35B-A3B b8/32K | 8.75GiB（20KiB/token） | TP2 每卡 4.4+33.5=38GB ✅ | — | 35B hybrid 可行 |
| Qwen3.5-35B-A3B b8/256K | 70GiB | TP4 17.5+16.75=34GB ✅ | — | 256K 需 TP4 |

关键结论：

- **72B b8 的实际上限是 32K 左右（TP=4），64K 需要 TP=8，128K b8 在 8 卡上也只剩约 6GB 余量。**
- **72B 单请求 128K 可以（TP4 46GB/卡）**，这正好是 CP/PSP-KV 可能发挥价值的场景：长上下文、低 batch。
- 我们的 CP 每卡复制权重，所以 72B + CP 在单卡上根本装不下权重；必须 TP×CP 混合。

### 3.3 decode 每卡流量（决定 PSP-KV 精度收益上限）

TP=4，b8，per token per card：

| 上下文 | 权重读 | KV 读 | KV 占比 | FP8-KV 可省流量 |
|---|---|---|---|---|
| 2K | 36.25GB | 1.25GiB | 3.3% | 1.7% |
| 32K | 36.25GB | 20GiB | 35.6% | 17.8% |
| 128K | 36.25GB | 80GiB | 68.8% | 34.4% |

TP=8 时权重和 KV 都减半，占比不变。也就是说：**短上下文时，72B decode 主要是权重带宽；PSP-KV 的 KV 精度压缩几乎没用。** 只有到 32K 以上，KV 才成为 decode 的主要流量之一。

### 3.4 prefill attention 占比（决定 CP 收益上限）

72B dense，按线性 FLOPs 估算：

| 上下文 | attention 占 prefill FLOPs |
|---|---|
| 2K | 3.7% |
| 8K | 14.9% |
| 32K | 59.7% |
| 128K | 很高（O(ctx²) 主导） |

35B-A3B hybrid（10 层 full + 30 层 linear）：

| 上下文 | attention 占比 |
|---|---|
| 2K | 2.8% |
| 8K | 11.2% |
| 32K | 44.7% |
| 128K | 179%（线性层已不是主导） |

结论：**CP 对 72B 的价值集中在长上下文 prefill；短上下文 prefill 主要受 FFN/权重计算限制，CP 收益小。**

## 4. 计算与带宽粗算

- 910B3 单卡 BF16 约 280–313 TFLOPS（按官方峰值口径），HBM 约 1.6TB/s（nominal）。
- 72B decode 单流、TP=4：每 token 每卡要读约 36.25GB 权重 → 理论下限约 `36.25/1600 ≈ 22.7ms/token`，即约 **44 tok/s**（单流，忽略 KV/通信）。TP=8 权重减半 → 约 **88 tok/s**，但每层多一次 all-reduce，实际会打折。
- 72B prefill 2K：约 `2×72e9×2048 ≈ 295 TFLOP`；4 卡理论约 1.1–1.25 PFLOPS → 约 0.24–0.27s（理想，不含通信/访存）。32K 时 attention FLOPs 占 59.7%，总 FLOPs 约 4.7 PFLOP，理论 3.8–4.3s；CP 可把每卡序列切半，但通信量也随 batch×ctx 增长。
- TP=4 的 all-reduce 量：每层 hidden 8192×2B×b8 ≈ 128KiB/rank/层；80 层 × 2 次（attention/FFN 后）≈ 20MB/token-step；HCCS 18–20GB/s 量级，通信时间约 1ms 级/step，相比 22.7ms 权重读不算大，但会随 TP 增大而增加。

## 5. 软件栈：为什么“直接叠加”不行

### 5.1 PSP-KV 后端的硬约束

`vllm/v1/attention/backends/psp_kv_ascend.py`：

- `:102`：要求 `--kv-cache-dtype fp8`；
- `:107`：只支持 decoder attention；
- `:108-119`：不支持 sliding window / ALiBi / soft cap / sinks / cross-layer KV sharing；
- `:157-158`：要求 `--enforce-eager`（仅 comparison_graph 模式例外，且限定 full graph 环境 + BF16 + max_model_len≤256 + max_num_seqs==1 + head_size 128）；
- `:161-163`：

```python
if config.parallel_config.tensor_parallel_size != 1:
    raise NotImplementedError("PSP-KV Ascend reference backend supports TP=1 only")
```

- `ascend/README.md:808`：整模型图支持范围限制为 TP=1、单请求、BF16；`ascend/PUBLISH_STATUS.md:38`：variable-width 与 FP4 serving 要求单序列。

所以当前 PSP-KV 是 **单卡、decoder-only、TP=1、eager、FP8-KV** 的参考后端；72B 无法单卡放下，**必须先做 TP 支持**。

### 5.2 CP 的现状

- 我们的 CP 在 `ascend/context_parallel_overlap/` 与 `ascend/context_parallel_profile/`，基于 HF Transformers，每卡复制完整 FP32 权重，world=2，仅支持 Qwen3 dense，没有 TP。
- 72B FP32 权重约 290GB/卡，BF16 也要 136–145GB/卡，**单卡复制不可能**。
- vLLM 0.20.2 本身有 PCP/DCP 基础设施（`vllm/config/parallel.py:115/308/313/472`，`vllm/v1/worker/cp_utils.py:check_attention_cp_compatibility`），但本源码里没有 attention backend 设置 `supports_pcp=True`，我们的 CP 也没有接进 vLLM 的 PCP 路径。

### 5.3 版本代差

- 本地 fork：vLLM 0.20.2 + vllm-ascend 0.20.2rc1；官方镜像 v0.20.2rc1 内 vllm 0.20.2+empty / vllm_ascend 0.20.2rc1 / torch_npu 2.10.0。
- 最新 Qwen3.5/3.6 需要 vLLM 0.22.1 + vllm-ascend 0.22.1rc1（镜像已存在，registry 含 `Qwen3_5ForConditionalGeneration`、`Qwen3_5MoeForConditionalGeneration`、`Qwen3_5MTP`、`Qwen3_5MoeMTP`）。
- Qwen3.5/3.6 的 hybrid 模型有 30/40 层 linear attention（GDN），PSP-KV 只支持 decoder attention，**即使迁到 0.22.1，也要给 linear-attention 层接 vllm-ascend 的 GDN 实现**。
- 因此完整链路是：PSP-KV TP 化 → 迁 vLLM 0.22.1/vllm-ascend 0.22.1 → hybrid/GDN 支持 → 才谈 Qwen3.5/3.6。工作量不是“改几行”。

## 6. 实测结果（截至本报告）

### 6.1 Qwen3.5-35B-A3B TP=2（最新 Qwen，可落地）

- 镜像：`quay.io/ascend/vllm-ascend:v0.22.1rc1`
- 卡：4,6（容器内逻辑 0,1），TP=2，BF16，max_model_len=4096，max_num_seqs=8，enforce_eager=True
- 结果：

| 指标 | 数值 |
|---|---|
| 模型加载 | 145.4s（67GB，EXT4，14 shards） |
| warmup（8 token） | 62.1s（含首次编译/图捕获） |
| batch1（32 token） | 12.196s → 2.62 tok/s |
| batch8（8×32 token） | 22.238s → 11.51 tok/s（聚合） |

- 解读：v0.22.1 镜像能在本集群跑通最新 Qwen hybrid 模型，但 **性能很差**：batch1 只有 2.6 tok/s，batch8 聚合 11.5 tok/s。日志显示 `qwen_gdn_linear_attn.py:228` 使用 Triton/FLA GDN prefill kernel，linear-attention 在 Ascend 上还没有成熟的高性能实现；此外 TP=2、enforce_eager 也限制了性能。这个结果说明：**即使能跑，最新 Qwen 的 Ascend 基线本身还远没到可做“架构增益”对比的程度。**

### 6.2 72B TP=4 冒烟（HaiRuo-72B，Qwen2 架构）

- 模型：`/models/HaiRuo-72B-General-V1.0.0.0`（135.43GiB，Qwen2 架构）
- 配置：TP=4，卡 1,4,6,7，float16，max_model_len=4096，max_num_seqs=8，enforce_eager=True，gpu_memory_utilization=0.90
- 异步加载：135.43GiB，82 个 safetensors shards，约 154s；`init engine (profile, create kv cache, warmup model)` 30.1s
- 每卡内存账（vLLM 启动日志）：权重 **33.88GiB**、峰值激活 **1.21GiB**、非 torch **0.43GiB**、KV cache **19.34GiB**（253,440 token；4K 上下文下最大并发 61.88×）
- 结果：

| 指标 | batch1 | batch8 |
|---|---|---|
| 端到端 wall | 4.781s | 10.072s |
| 输出 token | 32 | 256 |
| tok/s | 6.693 | 25.416（聚合） |
| req/s | 0.209 | 0.794 |

- 解读：72B dense 在 TP=4 上“能跑”，但只是可用级别：b1 端到端 6.7 tok/s，b8 聚合 25.4 tok/s；prompt 约 600–900 token，wall 包含 prefill，不是纯 decode 吞吐。权重 33.88GiB + KV 19.34GiB 已经把 0.9 的显存预算吃满；32K/b8 需要约 20GiB KV，略高于当前 19.34GiB，要跑满需提高显存利用率或降低 batch。
- 对比同节点的 35B-A3B hybrid（TP=2）：b8 聚合 25.4 vs 11.5 tok/s，72B dense 用 2 倍卡数换来约 2.2 倍吞吐，per-card 效率接近；说明当前 hybrid 的 GDN kernel 效率明显偏低，不能把“35B 更小所以更快”当默认假设。
- 第一次失败：`ASCEND_RT_VISIBLE_DEVICES=1,4,6,7` 在容器内被截断为 1 个设备，worker `set_device(3)` 报 `EE1001 / 107001`；已修正为逻辑 `0,1,2,3`。第二次因 1 号卡被其他租户短任务占用，改用 `wait_then_smoke.sh` 等到 1,4,6,7 同时空闲后自动启动成功。
- 原始日志：`/root/zhang/70b-feasibility-20261110/pspkv-72b-smoke-1794292174.log`；35B 日志：`/root/zhang/70b-feasibility-20261110/35b-tp2.log`。

> 说明：本节结果只用于可行性判断，不是性能基准；`enforce_eager=True`、短输出、无 warmup 重复，数值偏保守。

## 7. 收益评估：PSP-KV 和 CP 分别能带来什么

### 7.1 PSP-KV（KV 精度/压缩）

- decode 每卡流量中 KV 占比（TP4）：2K 3.3%、32K 35.6%、128K 68.8%；FP8-KV 对应可省 1.7%/17.8%/34.4% 流量。
- 此前 0.6B 实测：FP16 vs FP32 KV 在 batch32/64 下 total 分别 −7.89%/−8.76%，batch1 反而 +2.36%，batch8 接近噪声。说明 **PSP-KV 的收益依赖 batch 和 KV 占比**。
- 对 72B：短上下文（2K）KV 占比太小，收益 <2%；32K 以上、batch≥16 时，FP8-KV 对 decode 可能有 5–15% 的潜力；128K 低 batch 时理论上限更高，但 128K b8 的显存不够。
- 注意：PSP-KV 当前还要求 `--kv-cache-dtype fp8`、TP=1，做 72B 前要先做 TP 化；精度上还要验证 72B 的 logits/长上下文退化。

### 7.2 CP（上下文并行）

- 此前 0.6B/4B 实测：CP=2 对 prefill 加速 2.02–2.16×，但 decode 慢 12.7–26.3%，total 只在输出超过临界长度（0.6B 76–109 token、4B 50–60 token）后才反超；ring 重叠可把 prefill 通信暴露从 51.9ms 降到 0.01ms，TTFT 再降 7.7%（0.6B）/2.6%（4B）。
- 对 72B：CP 的收益上限由 attention 占 prefill FLOPs 的比例决定（2K 3.7%、32K 59.7%）；但现有 CP 每卡复制权重，72B 不可行，必须 TP×CP。TP×CP 后每卡权重 = 145GB/(TP)，序列按 CP 切；例如 TP=4、CP=2（共 8 卡）：每卡权重 36GB，序列减半，32K 时每卡 KV 10GB，合计 46GB，勉强可行；但 decode 每层要跨 CP/TP 通信，延迟会叠加，需要重新做 overlap。
- 结论：**CP 在 72B 上不是“开箱即用”的优化，而是一个新的并行组合研究课题**；短上下文没必要，长上下文（32K+）才是目标。

### 7.3 综合判断

| 场景 | PSP-KV 潜力 | CP 潜力 | 建议 |
|---|---|---|---|
| 72B 2K，b8，在线短请求 | <2% | <2%（且 decode 变慢） | 不做，直接 TP 基线 |
| 72B 32K，b8 | 5–15%（FP8-KV） | prefill 可能 10–25%（需 TP×CP） | 先做 TP 基线，再评估 |
| 72B 128K，b1–b2 | 15–30%（KV 占比高） | prefill 收益大，但显存/通信复杂 | 研究目标，先解决 TP=8 + CP |
| 最新 Qwen3.6-35B-A3B | KV 占比很小（20KiB/token） | hybrid 层多，CP 复杂 | 先把 GDN 基线做快 |

## 8. 路线建议（按投入产出排序）

### 立即（0–3 天）

1. **补齐 72B 基线**（已部分完成）：用标准 vLLM 0.20.2 跑 HaiRuo-72B TP=4，已有加载/KV/吞吐数据；下一步补 TTFT 与 decode 分解（当前 wall 含 prefill），再试 TP=8（需 8 卡全空，短期难），并测 32K 上下文下的显存边界。
2. **PSP-KV 在更大 dense 模型上先验证**：`/data/model-pvc/Qwen2.5-14B`（14B，BF16≈28GB）单卡 TP=1，vLLM 0.20.2 + PSP-KV 可直接跑（无 TP 改造），对比 FP16/FP8-KV 的精度与吞吐。这是当前架构能立刻做大的最大模型，比 0.6B/4B 更有说服力。
3. 如果只是想看“最新 Qwen + 我们的架构”，由于 72B 不存在，退而求其次用 **Qwen3.5-27B dense**（约 54GB，单卡 TP=1 可放下，但需要 vLLM 0.22.1 + PSP-KV 迁移）——这仍需要版本迁移，不如 14B 快。

### 短期（2–4 周）

4. **PSP-KV TP 支持**：把 KV cache 按 TP rank 切分（每 rank 2 个 kv heads，TP=4/8），decode 的 all-gather 改为按 TP 组做；权重走 vLLM 原生 TP 切分；先在 Qwen2.5-14B/32B 上验证 TP=2/4，再上 72B TP=4。
5. 量化误差评估：72B 的 FP8-KV 对长上下文（32K）的精度影响；batch 1/8/32 的收益曲线。

### 中期（1–3 个月）

6. **迁移到 vLLM 0.22.1 + vllm-ascend 0.22.1rc1**：为了 Qwen3.5/3.6 hybrid；同时把 PSP-KV 的 Ascend 自定义 op 从 0.20.2 迁过去。风险：vllm-ascend 0.22.1 的接口变化、torch_npu/CANN 兼容性、GDN 支持。
7. **TP×CP 混合并行**：CP 只切序列、TP 切权重/KV；在 32K/128K 低 batch 场景评估；复用 vLLM PCP/DCP 钩子（`vllm/v1/worker/cp_utils.py`），给 attention backend 设置 `supports_pcp=True`，实现 LSE 返回与跨 rank merge。

### 不建议

- 不要指望“把现有 CP 直接套到 72B”：权重复制的显存账就不成立。
- 不要为了 72B 短上下文上 PSP-KV：KV 占比 3.3%，收益 <2%，工程成本远大于收益。
- 不要在 0 号故障卡上继续尝试：`Resource_Busy(EL0005)` / `507899` 是驱动/设备级问题，换容器、换镜像都无效。

## 9. 风险与开放问题

1. **资源竞争**：2/3/5 长期被他人占用，1 号卡被短任务反复占用，0 号故障；72B TP=4 的复现性受制于资源，不是代码问题。建议固定预约 4 卡窗口。
2. **模型下载**：Qwen2.5-72B 约 145GB，需先 `unset http_proxy/https_proxy`（宿主机默认代理是死的 127.0.0.1:7899），用 ModelScope 下载到 /data/models。
3. **驱动/镜像兼容**：v0.22.1rc1 在 host 驱动 25.3.rc1 上能跑（35B 已验证），但 72B + TP4 的 HCCL 初始化、长稳、OOM 边界仍需实测。
4. **基线性能**：最新 Qwen3.5/3.6 hybrid 在 Ascend 上目前只有 2.6 tok/s（b1）/11.5 tok/s（b8，TP2），GDN kernel 不成熟；在基线都不快的情况下，讨论“我们的架构相对增益”容易被噪声和实现细节淹没。
5. **PSP-KV 正确性**：TP 化后 KV 分片、all-gather、跨 rank merge 的数值一致性要重新验证；72B 的 logits/长上下文退化需要用参考实现对齐。
6. **CP 通信**：TP×CP 后每层通信次数和 payload 都增加；HCCS 带宽（实测 P2P 8–19GB/s）可能成为新瓶颈；需要重新做 ring/overlap 设计。

## 10. 一句话建议

**短期不要把“Qwen 70B + 我们的架构”当成一个可直接执行的实验**：Qwen 没有 72B 新模型，72B BF16 在这台机器上要 TP=4/8 且资源紧张，PSP-KV 还卡在 TP=1，CP 还卡在“每卡复制权重”。最有价值的下一步是：**用 4 张空闲卡跑通 72B 标准 vLLM 基线（TP=4），同时用 Qwen2.5-14B 单卡验证 PSP-KV 的实际收益**；等这两步有了数据，再决定是否投入 PSP-KV TP 化和 vLLM 0.22.1 迁移。

## 附：产物与复现

- 本目录：
  - `estimate.py`：显存/KV/流量/attention 占比估算（输入各模型 config，输出本报告 §3 的数字）。
  - `smoke_72b.py`、`run_smoke_72b.sh`、`wait_then_smoke.sh`：72B TP=4 冒烟与等待空闲卡的启动器。
  - `smoke_generic.py`、`run_35b_tp2.sh`：通用多卡冒烟，已用于 Qwen3.5-35B-A3B TP=2。
  - `check_hccl.py`、`diag_devices.sh`：HCCL/设备编号诊断。
- 远程：`/root/zhang/70b-feasibility-20261110/`（脚本、日志、结果）。
- 相关历史：`ascend/results/2026-11-06-cp-comm/REPORT.zh-CN.md`、`REPORT-CP-fp32-vs-fp16.zh-CN.md`、`hardware-profile/REPORT.zh-CN.md`、`quant-batch/REPORT.zh-CN.md`。
- 连接方式：`ssh -o BatchMode=yes -J Administrator@121.43.96.35:2222 -p 22022 root@100.127.0.22`。

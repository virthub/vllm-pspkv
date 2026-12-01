# 8×910B3（64GB）上 FP32 权重模型的选型备忘

日期：2026-11-10  
硬件：8 × Ascend 910B3，单卡 64GB HBM（实际可用约 60.96GiB），8 卡合计约 488GiB；`gpu_memory_utilization=0.95` 时预算约 463GiB。

> 先澄清：Qwen 官方开源 checkpoint 基本都是 BF16/FP16，没有“原生 FP32”的 72B 权重。下面按“权重以 FP32 存储和计算”来算。如果只是把 BF16 checkpoint 用 `--dtype float32` 加载，精度不会变好，只会显存 ×2、速度下降；除非你们的自研模型确实是 FP32 训练/保存的。
>
> **重要：Qwen2.5-72B 官方 `config.json` 的 `torch_dtype` 是 `bfloat16`，不是原生 FP32。** 70B 级主流开源模型（Qwen2.5-72B、Llama-3.1-70B、DeepSeek-R1-Distill-Llama-70B、OPT-66B）全部是 BF16/FP16 发布。若“原生 FP32”是硬性要求，公开的 70B 级模型里没有；只能使用你们自己 FP32 训练/保存的模型，或退到小模型（BERT/T5/GPT-2 等确实以 FP32 发布）做方法验证。下面的 Qwen2.5-72B 方案应标注为“FP32 upcast 基线”，不是原生 FP32。

## 1. 结论

**首选：Qwen2.5-72B-Instruct（或 base），FP32，TP=8，32K 上下文 × batch 8（FP32 KV）。** 如果 Ascend 后端允许 KV 以 FP16/FP8 存储，可扩展到 64K×b8 或 128K×b4（vLLM 默认 KV dtype 跟随模型 dtype，FP32 权重下默认是 FP32 KV，需先确认能否单独指定低精度 KV）。  
这是 Qwen 家族在 8×64GB 上“FP32 权重能跑满显存、又还能正常服务”的最大 dense 模型。

如果不想下载：用本机已有的 **HaiRuo-72B-General-V1.0.0.0**（Qwen2 架构，136GB FP16 checkpoint）以 FP32 加载，显存账几乎一样；或 **DeepSeek-R1-Distill-Llama-70B**（128K 上下文，适合长上下文实验）。

**不建议 Qwen1.5-110B**：FP32 权重约 410GiB，8 卡每卡只剩约 4GiB 给 KV/激活，只能跑 4K 上下文、batch 很小，属于“参数最大但不可用”。

## 2. 显存账（8 卡，TP=8，0.95 利用率）

每卡预算约 57.9GiB；扣掉激活 2GiB、非 torch 0.4GiB，约 55.5GiB 可用于权重 + KV。

| 模型 | FP32 权重 | 每卡权重 | 每卡剩余给 KV/激活 | 可支撑的 KV（FP32 KV） | 说明 |
|---|---:|---:|---:|---|---|
| Qwen2.5-72B | 288GB / 268GiB | 33.5GiB | ~22GiB | 32K × b8（160GiB） | 总量约 430GiB，利用率约 92%；若 KV 可低精度存储则 64K×b8 或 128K×b4 |
| HaiRuo-72B | 272GB / 253GiB | 31.7GiB | ~24GiB | 32K × b8 | 已有模型，Qwen2 架构代理 |
| DeepSeek-R1-Distill-Llama-70B | 264GB / 246GiB | 30.7GiB | ~25GiB | 32K×b8，或 128K×b2 | 128K 原生上下文，长上下文实验友好 |
| Qwen3-32B | 128GB / 119GiB | 14.9GiB | ~41GiB | 32K×b16 或 64K×b8 | 能用大 batch/长上下文把显存填满，但模型能力低一档 |
| Qwen3.5-35B-A3B | 140GB / 130GiB | 16.3GiB | ~39GiB | 256K×b16 左右 | 最新 hybrid，但 GDN 在 Ascend 上很慢，不推荐现在做 FP32 |
| Qwen1.5-110B | 440GB / 410GiB | 51.2GiB | ~4GiB | 4K×b8 左右 | 参数最大，KV 空间几乎为零，不推荐 |

> KV 估算按 Qwen2-72B 的 80 层 / 8 KV heads / head_dim 128：FP32 约 0.625MiB/token，FP16 约 0.3125MiB/token。其它模型按实际 config 略有差异。

## 3. 推荐配置

```bash
# 72B FP32，8 卡 TP
vllm serve /models/Qwen2.5-72B-Instruct \
  --tensor-parallel-size 8 \
  --dtype float32 \
  --max-model-len 32768 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.95
```

- 想要更长上下文：先确认 Ascend 后端是否支持低精度 KV（如 FP8），否则 FP32 权重下 KV 默认也是 FP32，32K×b8 就是上限；若支持低精度 KV，可到 64K×b8 或 128K×b4。
- 32K×b8 时显存约 92% 满；若 KV 能减半，64K×b8 也接近满。
- 72B FP32 需要全部 8 张卡，不能再留卡给其它服务；TP=4 放不下（每卡 72GB 权重 > 64GB）。

## 4. 三个现实限制

1. **FP32 在 910B3 上的算子支持要验证。** 910B 的 Cube 主要面向 FP16/BF16/INT8，vllm-ascend 的 paged attention / FIA 也主要验证 FP16/BF16。先用 0.6B/4B 单卡跑一遍 `--dtype float32`，确认能跑通再上 72B；否则可能直接报错或极慢。
2. **资源现状**：截至目前 8 张卡全部被占用或故障（1/4/6/7 被 VLLMWorker_TP 各 56.6GB，2/3 各 30.5GB，5 被 VLLMEngineCor 58GB；0 号卡故障）。72B FP32 TP=8 必须等整机 8 卡空闲，当前无法启动。
3. **和我们架构的关系**：当前 CP 实现（`ascend/context_parallel_overlap/`、`ascend/context_parallel_profile/`）是“每卡复制完整 FP32 权重”，72B 不可能；单卡 FP32 上限约 7B–8B（28–32GB），14B 已没有 KV 空间。要让 72B 叠加我们的架构，必须先做 PSP-KV/CP 的 TP 支持，再谈 TP×CP；8 卡只够 TP=8，做不了 TP×CP，除非加卡或用 FP16/BF16。

## 5. 建议的下一步

1. 先确认你们说的 FP32 是“权重和计算都必须 FP32”，还是“checkpoint 是 FP32、推理可转 BF16”。
2. 若是前者：等 8 卡空闲，按上面的 Qwen2.5-72B / HaiRuo-72B FP32 TP=8 配置跑基线，同时补 TTFT/decode 分解和 32K 边界。
3. 若是后者：直接用 BF16/FP16 更划算——72B BF16 只需 TP=4，剩余 4 卡可做 KV/副本或跑我们的 CP 实验。
4. 若目标是“让我们的推理架构在尽可能大的模型上产生增益”，先做 14B 单卡 TP=1 的 PSP-KV 对照，再考虑 72B TP 化；不要直接上 72B + CP。

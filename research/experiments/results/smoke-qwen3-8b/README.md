# 第一张表：Qwen3-8B 单卡 baseline vs PSP-KV（冒烟）

- 日期：2026-11-08（UTC）
- 节点：Tiger8（192.168.20.8），2×A100 80G 可用（物理 GPU2，`CUDA_VISIBLE_DEVICES=2`）
- 代码：vLLM-PSP-KV `develop` 提交 `f2d13a0`（本地 `/home/zmh/workspace/vllm-pspkv-develop-20261102`），
  为 A100 (sm80) 编译打了 [sm80-fp8-mma-guard.patch](../../patches/sm80-fp8-mma-guard.patch)（FP8 MMA 仅 sm89+ 编译）
- 模型：`Qwen/Qwen3-8B`（hf-mirror，bf16，15.26 GiB）
- 运行：`vllm serve ... --enforce-eager --max-model-len 4096 --gpu-memory-utilization 0.60`
  - base：`--attention-backend FLASH_ATTN`（默认），KV dtype auto（bf16）
  - PSP-KV：`--attention-backend PSP_KV --kv-cache-dtype fp8`，`PSPKV_CONFIG=conf/pspkv.toml`，`PSPKV_PRECISION=e4m3`，`PSPKV_AVG_BYTES=1.0`
- 原始日志：本目录 `smoke2-base/`、`smoke2-pspkv/`；结果来自 `~/pspkv-results/smoke2-*`（Tiger8）

## 结果

| 配置 | 后端 | KV 容器 | KV cache 容量（tokens） | 容量比 | 启动到健康（s） | 16 请求 × 64 tok 墙钟（s） | 贪心输出与 baseline 一致 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | FLASH_ATTN | bf16 (2 B/elem) | 229,856 | 1.00× | 61.6 | 18.54 | — |
| PSP-KV e4m3 | PSP_KV | fp8 (1 B/elem，变长字节 arena) | **461,168** | **2.007×** | 54.4 | 24.23* | **16/16 完全一致** |

\* 该耗时**不是性能结论**：测试期间同一节点其他用户的进程把多张 A100 打到 99–100% 利用率，两次运行不是交错/重复测量。
容量数字来自 `GPU KV cache size` 日志，是可复核的分配器口径。

## 日志证据

```
# base
Available KV cache memory: 31.57 GiB
GPU KV cache size: 229,856 tokens

# pspkv
Using AttentionBackendEnum.PSP_KV backend.
non-default args: {..., 'attention_backend': 'PSP_KV', 'kv_cache_dtype': 'fp8', ...}
Available KV cache memory: 31.67 GiB
GPU KV cache size: 461,168 tokens
```

## 解读与限制

1. **容量：PSP-KV e4m3 精确翻倍（2.007×）**，与 1 B/elem vs 2 B/elem 的预期一致；变长字节 arena 在真实 vLLM 分配器上生效。
2. **质量（弱证据）**：同一 prompt 下 16/16 贪心输出逐字符一致；这只说明短输出无感退化，不能替代 PPL/任务评测。
3. **性能未测**：共享 GPU 上 100% 占用，且未做交错重复，暂不能比较吞吐/延迟。
4. 本次为 `--enforce-eager`、4K 上下文、`gpu_memory_utilization=0.60`（避开他人占用），不代表生产配置。
5. PSP-KV 路径需要 **显式** `--attention-backend PSP_KV --kv-cache-dtype fp8`；仅设 `VLLM_ATTENTION_BACKEND` 环境变量在本版本无效。

## 复现命令

```bash
# 远端（Tiger8）
export HF_HOME=/tmp/hf VLLM_CACHE_ROOT=/tmp/vllm_cache TRITON_CACHE_DIR=/tmp/triton_cache
bash ~/smoke2.sh   # 见 /tmp/smoke2.sh 的同名副本；按 base -> pspkv 顺序起服务并跑 16 个请求
```

## 下一步

- [ ] 在空闲时段跑 `vllm bench serve`（随机 1024/128，并发 1/8/32，交错两轮）拿 TTFT/TPOT/吞吐
- [ ] WikiText PPL（base vs e4m3）与更长的输出一致性
- [ ] adaptive FP4（`PSPKV_ADAPTIVE_PRECISION=1`）的容量/质量
- [ ] 其余四个模型：Llama-3.1-8B（单卡）、Qwen3-32B / Qwen3.8-27B / Qwen3.6-35B-A3B（TP=2）

## 性能（`vllm bench serve`，两轮交错，共享 GPU）

条件：`--enforce-eager`、4K 上下文、`gpu_memory_utilization=0.30`（该卡其他用户占用较多，故压低）、
random 数据集（1024 输入 / 128 输出，64 prompts，并发 8，request-rate inf）。两轮顺序为 base→pspkv、pspkv→base，
下表为两轮平均；测试期间该节点多张 A100 被其他用户打到 99–100% 利用率，**绝对值不可作生产性能结论**，但两组同条件交错可比。

| 配置 | KV 容量 tokens | request 吞吐（req/s） | output 吞吐（tok/s） | mean TTFT（ms） | median TTFT（ms） | mean TPOT（ms） | median TPOT（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (bf16) | 56,736 | 2.121 | 271.55 | 671.6 | 416.5 | 24.66 | 22.49 |
| PSP-KV e4m3 | 113,440/113,472 | 1.565 | 200.36 | 917.9 | 662.7 | 33.01 | 32.64 |
| 变化 | **2.0×** | −26.2% | −26.2% | +36.7% | +59.1% | +33.8% | +45.1% |

**解读（重要）**：在 **A100（sm80，无原生 FP8 Tensor Core MMA）** 上，PSP-KV e4m3 用两倍 KV 容量换来了
**约 26% 的吞吐下降 / 30–45% 的延迟上升**——与"FP8 在 A100 上必须反量化到 FP16 才能进 MMA"的预期一致，
也与两个独立观测（冒烟 24.2s vs 18.5s；本轮 bench）方向一致。**不能在 A100 上声称 PSP-KV 加速**；
在支持 FP8 MMA 的 SM89/SM90 上需要重测才能判断是否有性能收益。

原始数据：`bench-qwen3-8b/{base,pspkv}-r{1,2}/{bench.json,backend.txt,server.log}`。

## 质量（Qwen3-8B，离线 PPL + 贪心输出）

文本：`benchmarks/sonnet.txt` 前 8 段 × 1024 tokens（共 5,563 个 teacher-forced token），`prompt_logprobs` 平均 NLL。
贪心：`eval_quality.py` 内置的 10 个 prompt，max_tokens=64，`temperature=0`。

| 配置 | PPL | 相对 baseline | 贪心输出逐字符一致 |
| --- | ---: | ---: | ---: |
| baseline (bf16 KV) | 3.565245 | — | — |
| PSP-KV e4m3 | 3.564230 | **−0.028%** | **5 / 10** |

解读：
- 语言建模损失在 e4m3 KV 下基本不变（差异远小于测量波动）；
- 但 10 条贪心输出中有 5 条在 64 token 内出现分叉（如 "capital of France" vs "capital of the city"），
  说明**输出级并非逐 token 一致**，需要任务级评测（GSM8K/MMLU/LongBench）才能下质量结论；
- 该 PPL 是小样本诊断，不是标准 WikiText PPL。

原始数据：`quality-qwen3-8b/{base,pspkv}/quality.json`。

## Adaptive FP4（`PSPKV_ADAPTIVE_PRECISION=1`, `PSPKV_ADAPTIVE_E=0.5`）

| 配置 | KV 预算 | KV 容量 tokens | bytes/elem（由容量反推） | 相对 bf16 容量 | 同 prompt 贪心输出 |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline | 31.57 GiB | 229,856 | 2.0 | 1.0× | 正常 |
| PSP-KV e4m3 | 31.67 GiB | 461,168 | 1.0 | 2.0× | 正常 |
| PSP-KV adaptive（FP4 预算） | 15.74 GiB | 458,416 | 0.5 | **4.0×/字节** | **退化**："The capital of France is" → "Paris. But wait wait wait…"（重复退化） |

注意：adaptive 的 458k 是"同样 1 字节预算下 4× 容量"（0.5 B/elem）；不能与上面 31.57 GiB 的绝对容量直接相加比较。

## ⚠️ 质量评测方法的已知问题（下一轮修复）

本节的 PPL 用 `prompt_logprobs` 计算，但 vLLM 对 **prefill 段**的 logits 来自当前 forward 的未压缩 K/V（单 chunk 时根本不读压缩 cache），
因此 e4m3 与 adaptive 得到**完全相同**的 PPL 3.564230——这个 PPL 对 KV 压缩**不敏感**，不能作为质量结论。
证据：adaptive 的 10 条贪心输出与 e4m3 全部不同且出现退化，而 PPL 一模一样。
修复方案：改用 **chunked prefill**（`max_num_batched_tokens` 小于 prompt 长度，使后续 token 读压缩 cache）或对 **decode 生成 token** 用 `logprobs` 计算 NLL。

原始数据：`adaptive-qwen3-8b/{quality-adaptive.json,server/}`。

# PSP-KV（vLLM-PSP-KV develop f2d13a0）评测最终报告

- 代码：`develop` `f2d13a0`（2026-10-31）；A100 需 [sm80-fp8-mma-guard.patch](../patches/sm80-fp8-mma-guard.patch)
- 仓库内结果：所有原始 `server.log / bench.json / capacity.txt / quality.json` 均在子目录
- 状态：五个模型全部尝试；其中 3 个模型完成 baseline vs PSP-KV 对比，2 个模型 PSP-KV 因真实 bug 无法启动（已定位）

## 1. 环境与可复现

| 项 | A100（Tiger8） | L40（Tiger12） | RTX 4090（Tiger11） |
| --- | --- | --- | --- |
| GPU / 架构 | A100 80G / SM80 | L40 46G / SM89 | 4090 24G / SM89 |
| 驱动 / CUDA | 575.57 / 12.9 | 580.178 / 12.8 | 560.x / 12.6 |
| torch | 2.11.0+cu129 | 2.11.0+cu128 | 2.11.0+cu126 |
| 构建 | `MAX_JOBS=48 NVCC_THREADS=1 TORCH_CUDA_ARCH_LIST=8.0` | 同，`8.9` | 同，`8.9` |
| 校验 | `VLLM_OK 0.20.2 / OPS_PSPKV True` | 同 | 同 |

服务统一：`vllm serve <model> --max-model-len 4096 --gpu-memory-utilization <按空闲显存> --dtype bfloat16 --trust-remote-code --enforce-eager`
- baseline：`--attention-backend FLASH_ATTN`
- PSP-KV：`--attention-backend PSP_KV --kv-cache-dtype fp8` + `PSPKV_CONFIG=conf/pspkv.toml PSPKV_FORMAT=1 PSPKV_PRECISION=e4m3|e5m2|fp4|lossless`（adaptive 另加 `PSPKV_ADAPTIVE_PRECISION=1 PSPKV_ADAPTIVE_E=0.5`）

bench：`vllm bench serve` random 1024 输入/128 输出、16 prompts、并发 4（大模型改为 512/128、8 prompts）。

## 2. 第一张表：Qwen3-8B / A100（受控同卡，util 0.35）

| 配置 | 布局 | 精度 | KV 容量 | 容量× | output tok/s | 比 baseline | TTFT | TPOT |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | — | bf16 (2 B) | 85,584 | 1.0× | **158.6** | — | 394.7 ms | **22.3 ms** |
| PSP-KV | Enhanced | lossless (2 B) | 85,584 | 1.0× | 59.1 | 慢 62.7% | 753.1 ms | 62.2 ms |
| **PSP-KV** | **Enhanced** | **e4m3 (1 B)** | **171,184** | **2.0×** | **130.0** | **慢 18.0%** | 788.5 ms | 24.7 ms |
| PSP-KV | Enhanced | e5m2 (1 B) | 171,184 | 2.0× | 116.2 | 慢 26.7% | 953.8 ms | 27.1 ms |
| PSP-KV | Enhanced | fp4 (0.5 B) | 342,368 | 4.0× | 63.7 | 慢 59.8% | 1002.0 ms | 55.3 ms |
| PSP-KV | Enhanced | adaptive E=0.5 | 342,368 | 4.0× | 57.0 | 慢 64.1% | 1913.6 ms | 54.9 ms |
| PSP-KV | **Basic** | e4m3 (1 B) | 171,184 | 2.0× | 9.9 | 慢 93.8% | 892.3 ms | 400.6 ms |

## 3. 硬件决定性能：A100 vs SM89（同代码、Qwen3-8B）

| 硬件 | 配置 | 容量× | 吞吐 vs base |
| --- | --- | ---: | ---: |
| A100 80G（SM80） | e4m3 | 2.0× | **−18.0%** |
| **L40（SM89）** | **e4m3** | **2.0×** | **+1.9%** |
| **4090（SM89）** | **e4m3** | **2.0×** | **+1.7%** |
| L40（SM89） | lossless | 1.0× | −17.7% |
| 4090（SM89） | lossless | 1.0× | −23.3% |

→ **PSP-KV e4m3 的性能收益依赖硬件 FP8 MMA**：SM89 上"容量 2×、速度不降"，A100 上只省显存不省时间。

## 4. 其他模型

| 模型 | 硬件/并行 | baseline 容量 | baseline tok/s | PSP-KV e4m3 容量 | e4m3 tok/s | e4m3 vs base |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.1-8B（A100） | A100 单卡 | 99,344 | 148.1 | 198,704（2.0×） | 112.4 | −24.1% |
| Llama-3.1-8B（L40） | L40 单卡 | 126,624 | 121.9 | 253,264（2.0×） | 120.7 | **−1.0%** |
| Qwen3-32B | L40 TP=2 | 35,008 | 67.7 | 70,032（2.0×） | 64.7 | −4.4% |
| Qwen3.8-27B | L40 TP=2 | 157,923 | 61.1 | — | — | **PSP-KV 初始化崩溃** |
| Qwen3.6-35B-A3B | L40 TP=2 | 66,121 | 59.2 | — | — | **PSP-KV 初始化崩溃** |

Qwen3-32B adaptive：容量 70,032（仅 2.0×）、53.5 tok/s（−21.0%）——TP=2 下 adaptive 未获得额外容量（待排查）。

## 5. 质量（WikiText-2 decode 指标，L40）

方法：16 段 × 512 token prompt，贪心生成 128 token，记录 chosen-token logprob；附 uniq-4gram 重复检测。

| 模型 | 配置 | decode PPL | 相对 base | uniq 4-gram | 判读 |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen3-8B | baseline | 1.5240 | — | 0.679 | 正常 |
| Qwen3-8B | lossless | 1.5560 | +2.1% | 0.687 | 正常 |
| Qwen3-8B | **e4m3** | 1.7287 | **+13.4%** | 0.760 | 文本破碎 |
| Qwen3-8B | **fp4** | 1.3615 | −10.7%（假象） | **0.359** | 严重重复退化 |
| Llama-3.1-8B | baseline | 1.7609 | — | 0.695 | 正常 |
| Llama-3.1-8B | **e4m3** | 2.0728 | **+17.7%** | 0.705 | 文本破碎 |

短输出贪心一致性：Qwen3-8B e4m3 与 base 5/10 逐字符一致（64 token 内）。

### WikiText-2 教师强制 PPL（L40，chunked prefill，16,368 token）

| 配置 | PPL | 相对 baseline | 有效性 |
| --- | ---: | ---: | --- |
| baseline | **8.9780** | — | ✅ |
| PSP-KV lossless | **8.9766** | −0.02% | ✅ |
| PSP-KV e4m3 | 313,344 | 无意义 | ❌ 被 B1 chunked-prefill bug 破坏（见 6.B1） |

→ lossless 与 baseline 一致；e4m3 的教师强制 PPL 在 B1 修复前无法测量，其质量用上面的 decode 指标代替。

## 6. 发现的两个真实 bug（都会阻塞生产）

### B1. e4m3 + chunked prefill 输出乱码
- 长 prompt（~900 token），`--max-num-batched-tokens 128`：PSP-KV e4m3 输出乱码；baseline 正常；
- PSP-KV **lossless** + chunked 正常；e4m3 **整段 prefill** 正常；关闭 prefix caching 无效；
- **A100 与 L40 均复现** → 软件 bug（与硬件无关），怀疑与 `c70aa7a`（chunked prefill / fp4 prefix dequant 改造）相关；
- 详见 [chunked-prefill-bug/README.md](chunked-prefill-bug/README.md)。

### B2. Qwen3.8-27B / Qwen3.6-35B-A3B 的 PSP-KV 初始化崩溃
- `vllm/v1/worker/utils.py:155` `assert cur_bytes % 4 == 0`（KV page 字节不对齐）；
- 两个模型均复现；Qwen3-32B 等标准 dense 模型正常；
- 详见各自 README（tiger12-l40/t12-qwen3.8-27b、t12-qwen3.6-35b-a3b）。

## 7. 其他已确认限制

- **Basic 布局不可用**（9.9 tok/s vs Enhanced 130）；**Enhanced 是唯一可用布局**；
- **BTKV 无法验证**：需要 SM90+ TMA，集群只有 SM80/SM89；
- **A100 上 TP≥2 NCCL 挂起**（节点恢复后复测仍失败），32B+ 只能在 L40 做 TP=2；
- adaptive 在 8B 单卡上 4× 容量、但 TP=2/32B 上只有 2.0×（待排查 page 预算计算）；
- 质量指标只有 decode 指标；任务级评测（GSM8K/MMLU/LongBench）尚未做；
- 所有性能数字来自共享节点（其他用户同时在跑），只适合同场景相对比较。

## 8. 结论（可写进论文/汇报）

1. **容量收益成立**：e4m3 精确 2×、fp4/adaptive 4×（固定显存预算下）。
2. **性能收益依赖 FP8 MMA**：A100 −18%，L40 +1.9%，4090 +1.7%；不能笼统称"PSP-KV 加速"。
3. **质量有真实代价**：e4m3 长文本生成退化 13–18%，fp4 重复崩溃；lossless 基本无损但无容量收益。
4. **两个 P0 级 bug（chunked prefill 乱码、KV page 对齐断言）** 使当前 commit 不能直接用于长 prompt/27B/35B 生产场景。
5. Basic 布局与 BTKV 在现有硬件/代码状态下不可用于 SERVE。

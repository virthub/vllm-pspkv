# 单卡 C8 INT8 KV + vLLM 原生 graph 对照（v0.22.1）

## 目的
验证“不跑自研 kernel、改用 vLLM-Ascend 已有 C8 attention + graph，我们只提供 KV INT8 量化/反量化”这条路在 910B3 上的单卡表现，作为 PD 实验的基线。

## 条件
- 镜像 quay.io/ascend/vllm-ascend:v0.22.1rc1（vLLM 0.22.1，vllm-ascend 0.22.1rc1），卡 4（910B3，无其他进程）。
- 模型 Qwen/Qwen3-0.6B，TP=1，max_model_len=8192，max_num_seqs=8，gpu_memory_utilization=0.6，prefix caching 关闭。
- C8：`VLLM_ASCEND_INT8_KV=1`，C8 KV cache 661,760 tokens（FP16 为 330,880，2×）。
- graph：默认 cudagraph_mode（FULL_DECODE_ONLY），`--enforce-eager` 未开；日志出现 `Replaying aclgraph`。
- 测量：`vllm bench serve --backend openai --dataset-name random --random-input-len 512 --random-output-len 64 --num-prompts 4 --max-concurrency 1 --ignore-eos --seed 0`；取 median（第一请求含 graph 捕获，排除在 median 外）。

## 结果
| 模式 | median TTFT | median TPOT | 估算 total（TTFT+63×TPOT） |
|---|---:|---:|---:|
| FP16 KV graph | 69.88 ms | 8.83 ms | 626.2 ms |
| C8 INT8 KV graph | 78.74 ms | 9.22 ms | 659.6 ms |

- C8 比 FP16：TTFT +12.7%，TPOT +4.4%，total +5.3%。
- 两者都正常出 token（C8 输出 “ Paris. The capital of France is Paris”），graph 路径可用；C8 没有因为 graph 获得超过 FP16 的收益。
- 之前 v0.20.2 eager 测得的 C8 慢 19–39% 主要来自 eager/调度；graph 把差距缩小到约 5%，但 C8 仍略慢。

## 含义
- 单卡 batch1/512 下，C8 + graph 仍不如原生 FP16 graph；“KV 量化本身”不产生净加速。
- graph 不是 C8 的翻盘点；PD 分离下 INT8 若能把跨卡 KV 传输字节减半，才可能有净收益。

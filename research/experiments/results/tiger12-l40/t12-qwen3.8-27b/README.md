# Qwen3.8-27B：L40 TP=2 结果（base 可用，PSP-KV 初始化失败）

- 节点 Tiger12，L40 46G ×2（GPU1+GPU2），TP=2，util 0.80，`max-model-len 4096`
- 模型：`Qwen/Qwen3.8-27B`（多模态，文本评测）

## baseline（bf16 / FlashAttention）

| 指标 | 值 |
| --- | ---: |
| KV 容量 | 157,923 tokens |
| output 吞吐 | 61.1 tok/s |
| mean TTFT | 1478.7 ms |
| mean TPOT | 54.2 ms |

bench：512 输入/128 输出，8 prompts，并发 4。

## PSP-KV e4m3 / adaptive：**初始化失败（崩溃）**

- e4m3 在 KV cache 分配后、worker 初始化阶段崩溃：
  ```
  File "/tmp/pspkv/src/vllm/v1/worker/gpu_model_runner.py", line 1226, in _init_kv_zero_meta
    self._kv_block_zeroer.init_meta(...)
  File "/tmp/pspkv/src/vllm/v1/worker/utils.py", line 155, in init_meta
    assert cur_bytes % 4 == 0
  AssertionError
  ```
- adaptive 同错。
- **根因**：该模型（多模态/混合注意力架构）的 KV page 字节数不是 4 的倍数，PSP-KV 的 KV-block zeroer
  直接断言 `cur_bytes % 4 == 0`，没有做 padding/对齐处理 → **PSP-KV 不支持该模型配置**。
- 这是除 chunked-prefill 乱码外的**第二个真实可复现 bug/限制**，且是 PSP-KV 的初始化硬约束；
  论文中不能声称 PSP-KV 对 Qwen3.8-27B 可用（至少该 commit）。

## 复现

```bash
vllm serve /tmp/models/Qwen3.8-27B --tensor-parallel-size 2 \
  --attention-backend PSP_KV --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.80 --max-model-len 4096 --enforce-eager
# PSPKV_CONFIG=conf/pspkv.toml PSPKV_FORMAT=1 PSPKV_PRECISION=e4m3
```
日志：`t12-qwen3.8-27b/pspkv_e4m3/server.log`。

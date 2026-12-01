# Qwen3.6-35B-A3B：L40 TP=2（base 可用，PSP-KV 初始化失败）

- 节点 Tiger12，L40 46G ×2（GPU1+GPU2），TP=2，util 0.80，`max-model-len 4096`
- 模型：`Qwen/Qwen3.6-35B-A3B`（MoE，多模态）

## baseline（bf16 / FlashAttention）

| 指标 | 值 |
| --- | ---: |
| KV 容量 | 66,121 tokens |
| output 吞吐 | 59.2 tok/s |
| mean TTFT | 1043 ms |
| mean TPOT | 59.7 ms |

## PSP-KV e4m3 / adaptive：**初始化失败**

与 Qwen3.8-27B 相同的错误：

```
File ".../gpu_model_runner.py", line 1226, in _init_kv_zero_meta
    self._kv_block_zeroer.init_meta(...)
File ".../vllm/v1/worker/utils.py", line 155, in init_meta
    assert cur_bytes % 4 == 0
AssertionError
```

- 在 KV cache 分配后、worker 初始化阶段崩溃（e4m3 日志中能看到 `GPU KV cache size: 93,388 tokens`，但随后 worker 退出）；
- adaptive 同错。
- 推测：Qwen3.8-27B / Qwen3.6-35B-A3B 的 KV page 字节布局（多模态/混合注意力/MoE 配置）不满足 PSP-KV zeroer 的 4 字节对齐假设；
  而 Qwen3-32B（标准 dense）可以工作。
- **结论**：当前 commit 的 PSP-KV 对这两个新模型**不可用**，属于引擎初始化硬约束，需要上游修复（padding/对齐处理）。

## 复现

```bash
vllm serve /tmp/models/Qwen3.6-35B-A3B --tensor-parallel-size 2 \
  --attention-backend PSP_KV --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.80 --max-model-len 4096 --enforce-eager
# PSPKV_CONFIG=conf/pspkv.toml PSPKV_FORMAT=1 PSPKV_PRECISION=e4m3
```

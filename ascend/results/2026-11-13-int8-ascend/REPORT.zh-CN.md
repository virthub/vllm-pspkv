# vLLM-Ascend INT8 KV 适配与实测（2026-11-13）

## 0. 结论（先看这里）

**在 910B3、vLLM-Ascend 0.20.2、batch=1、512 ctx 的条件下，复用 vendor C8 FIA antiquant 的 INT8 KV 比原生 FP16 慢 19–39%，没有达到“比原生快”的目标。** 这不是接线错误：INT8 路径已经端到端跑通、token 正常、KV 实际按 int8 存储；慢的原因是 C8 FIA 在 batch1 下多出的 antiquant/调度开销远大于 KV 带宽节省。

| 场景（Qwen3-0.6B，batch1） | FP16 原生 | INT8 KV | INT8/FP16 |
|---|---:|---:|---:|
| eager 512+64 total | 3073.9 ms | 3662.9 ms | 0.839×（慢 19.2%） |
| graph 512+64 total | 1053.9 ms | 1461.8 ms | 0.721×（慢 38.7%） |
| graph 4096+64 total | 1147.4 ms | 1505.1 ms | 0.762×（慢 31.2%） |

Qwen3-4B graph 512+64：FP16 1515.6 ms → INT8 1993.3 ms（0.760×，慢 31.5%）。prefill 几乎不变（+1.2~1.6 ms），decode 每步多约 7.4 ms。

## 1. 做了什么

1. 在 vllm-ascend 0.20.2rc 的 C8 路径上激活 INT8 KV：
   - `--kv-cache-dtype int8` 被 Pydantic `CacheConfig` Literal 拒绝 → 在 `EngineArgs.create_engine_config` 构造后 `object.__setattr__(cfg.cache_config, "cache_dtype", "int8")`；
   - `vllm.v1.attention.selector.get_args` 的 `Invalid kv_cache_dtype: int8` → patch 追加 int8；
   - C8 per-channel scale 形状错误（`shape '[1,8,1,128]' invalid for input of size 1`）→ 创建 `num_kv_heads*head_size` 的完整 fp16 scale/offset；
   - FIA `561002 illegal datatype of antiquant scale` → scale dtype 改为 float16；
   - 不提供 C8 checkpoint 的 scale/offset 时，用默认 scale=0.0625、offset=0 初始化，让原始 FP16 权重也能走 INT8 KV。
2. 插件化：
   - `vllm-ascend-pspkv/vllm_ascend/attention/attention_int8_kv.py`：`install()`（env `VLLM_ASCEND_INT8_KV=1`）切换 backend impl、注入 fake quant config、补默认 scale；
   - `vllm-ascend-pspkv/vllm_ascend/ops/int8_kv.py`：量化/反量化参考实现；
   - `vllm-ascend-pspkv/vllm_ascend/platform.py` 的 `pre_register_and_update()` 已挂 `install()`（默认 no-op）；
   - `vllm-ascend-pspkv/benchmarks/bench_worker.py`、`bench_int8_kv.py`：输出 model/phase/prefill/decode/total/speedup 表；
   - `vllm-ascend-pspkv/csrc/attention/int8_kv/`：融合 decode kernel 的设计与 scaffold（尚未编译）。
3. 实测：Qwen3-0.6B、Qwen3-4B，512+64；0.6B 4K+64；FP16/INT8 各自同 graph 设置（不搞“INT8 graph vs FP16 eager”的不公平对比）。

## 2. 为什么 batch1 不可能靠 C8 FIA 赢

- 0.6B 512 的 KV 读取量约 58 MB/步；按 1.6 TB/s 只有约 36 µs，而 C8 FIA 的 antiquant 路径每步多约 6.3 ms（28 层，约 0.33 ms/层）。省下的带宽不足以抵消固定开销。
- prefill 的 INT8 甚至略慢：量化写入本身要 Cast/ReduceMax/Sub/Abs/RealDiv/Clip/Transpose，0.6B 16K 时这部分约 +15 ms；prefill 不是 KV 带宽瓶颈。
- graph 对 FP16 和 INT8 都有大幅收益（eager→graph 约 2–3×），但两者都开 graph 后 INT8 仍慢；说明瓶颈在 C8 FIA 内部，而不是 host launch 单独能解决的。
- 因此“自定义 kernel 比原生快”的唯一现实路径，是写一个比 vendor FIA 更快的融合 decode kernel（int8 KV 读取 + antiquant + GQA + online softmax 一次完成，不把 FP16 KV 写回 GM），而不是继续调 C8 FIA 参数。

## 3. 交付物

- 插件代码：`vllm-ascend-pspkv/vllm_ascend/attention/attention_int8_kv.py`、`vllm_ascend/ops/int8_kv.py`、`platform.py` hook；
- 基准脚本：`vllm-ascend-pspkv/benchmarks/bench_worker.py`、`bench_int8_kv.py`；
- 原始测量：`ascend/int8_kv_ascend/`（`bench_vllm.py`、`pspkv_int8_patch.py`）与本文表格；
- kernel 设计：`vllm-ascend-pspkv/csrc/attention/int8_kv/README.md`、`int8_kv_decode_kernel.cpp`（scaffold，未编译）。

## 4. 建议的下一步

1. 若目标是“服务吞吐/容量”，INT8 KV 仍有价值：它把 KV 显存减半，可提高并发/上下文；不要用在 batch1 延迟敏感场景。
2. 若目标是“batch1 比原生快”，需要实现 `csrc/attention/int8_kv` 的融合 decode kernel，先做 0.6B/512 的单 kernel 性能上限评估（用 microbench 比较 FIA 的 0.49 ms/层），再决定是否投入。
3. 更现实的最短路径：用 **batch8/16 + 长上下文** 找 INT8 的净收益区间（KV 流量占比升高、FIA 开销被摊薄），再决定是否产品化。

# 高并发与长上下文适配改动

本轮建立在10月28日质量修复后的工作区上，没有覆盖之前的未提交修改。新路径通过显式 `PSPKV_ASCEND_BATCH=1` 启用；默认单请求路径保持原来行为。

| 文件 | 改动 |
| --- | --- |
| `vllm/v1/attention/backends/psp_kv_ascend_batch.py` | 新增FP8多请求路径；使用host query边界、设备slot/table/length；按请求首个物理页存取中心；仅更新本请求用到的页尺度；支持混合prefill/decode；复用元数据和有界工作区。 |
| `ascend/native/pspkv_batch.h` | SIMD单token/head writer，支持一次写入多条请求；由设备首个物理页索引选择中心，避免CPU维护请求顺序映射；负slot跳过。 |
| `ascend/native/pspkv_fp8.asc` | 注册并严格校验新writer的dtype、device、shape；原单请求算子接口保留。 |
| `psp_kv_ascend.py` | 显式batch模式下放开单请求限制与旧16K图验证上限；继续禁止prefix caching、KV transfer与TP>1。 |
| `psp_kv_ascend_strategy.py` | 在实验开关下分发新路径；其他情况继续原实现。 |
| `ascend/pipeline_runtime.py` | batch实验不启用原本仅支持单token的延迟RoPE适配器，采用插件原生RoPE；完整decode图与输入地址验证保留。 |
| `ascend/run_nvidia_strategies.sh` | 增加maxseq、maxmodel、memoryutil、capture shapes与并发客户端选项；挂载batch模块；BF16与候选均使用同一服务负载参数。 |
| `ascend/benchmark_kv_load_npu.py` | 单层batch×上下文扫描，记录全部split计时、输出误差、实际每层KV字节数；明确不标为整模型吞吐。 |
| `ascend/check_batch_writer_npu.py` | 逐字节检验E4/E5、batch1/3/8/32、页边界与图重放请求重排。 |
| `ascend/check_batch_attention_npu.py` | 整个batch适配器的独立CPU attention参考、旧codec字节参考、请求重排与跨页图重放、padding别名，以及混合prefill/decode时的页复用隔离检查。 |
| `ascend/benchmark_load_client.py` | 并发屏障、严格token计数、SSE逐chunk token IDs与时间、整波/尾段吞吐、排队/抢占指标、各请求独立code检查。 |
| `tests/v1/attention/test_psp_kv_ascend_batch.py` | 检查多decode不能误判prefill、混合query范围、拒绝chunked前缀与多query decode。 |

当前中心元数据按物理页总数预留，只有首个页用于请求中心寻址，其他行是稳定地址空间；不是KV副本，但存在额外内存开销。每个FP8 KV页的payload为128KiB、中心行2KiB，中心元数据约为payload的1.56%。另有尺度、格式和offset元数据。token容量报告只换算KV payload，不自动扣除这些状态。

padding另有一行哨兵元数据；它不占用KV页，也不会被正常block table引用。框架scatter只将无效请求写向该哨兵，避免覆盖活跃请求的scale。

没有实现FP4 batching、chunked prefill、多卡或低精度Cube矩阵乘。当前Cube输入仍为BF16，量化是存储格式。AOT3补测沿用原生RoPE，无需前轮用于单token延迟RoPE的注册callable overlay。

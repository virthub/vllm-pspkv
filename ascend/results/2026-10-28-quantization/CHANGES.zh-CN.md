# 本轮实际修改

本轮只改变量化引入的 reader、标定、编码、缓存元数据和 FP4 保留窗口；沿用上一轮的向量 softmax、Cube QK/PV、K 预取、V 双缓冲、split=4、跨层元数据复用和图执行。没有优化模型共有的权重搬运或 matmul，也没有增加新的主精度策略。

## 1. FP8 reader：直接 Gather BF16

文件：[pspkv_tiled.h](../../native/pspkv_tiled.h)，函数 `PspkvTileDecoder::LoadRounded`。

之前：缩放后的 256 项 LUT 舍入到 BF16，再转成 FP32 存表；byte 经 half、int32 和左移 2 位构造偏移；Gather FP32；最后 Cast 回 BF16。

现在：将已经舍入的 BF16 表直接复制到 UB 的 16-bit 视图，偏移左移 1 位，直接 Gather BF16。省掉两次浮点转换，索引链和既有同步保留。FP4 packed-pair 的 32-bit Gather 不变。

`pspkv_reader_probe.asc` 与 `check_fp8_reader_npu.py` 将这一步独立出来：穷举 E4M3/E5M2 的全部 256 个字节、5 个 scale 和 32/64 行。有限结果逐 bit 一致，NaN/Inf 另按数值语义检查。没有用质量变差换取读端提速。

## 2. 新页 scale、K/V 独立标定与合并写入

文件：[pspkv_quant_scales.h](../../native/pspkv_quant_scales.h)、[pspkv_fp8.asc](../../native/pspkv_fp8.asc)、[pspkv_vector_encode.h](../../native/pspkv_vector_encode.h)、[batch.py](../../../vllm/v1/attention/backends/psp_kv_ascend_batch.py)、[pspkv_cube.asc](../../native/pspkv_cube.asc)。

- 元数据从共享 `[page, head]` 扩展为 `[physical_page, head, K_or_V, group, 16]`。最后一维中实际 scale 为第 0 项；每条记录独占 64 bytes，避免不同核写同一 cache line。padding 是有成本的，不能只按一个 float 计算显存。
- prefill 在 UB 批量读原始投影 K/V，做中心化、向量 maxabs，直接写物理页元数据，省去逐层框架 scatter。允许共享、独立 K/V，以及每 128/64/32 token 分组。
- decode 在一个 kernel 内完成读当前投影、估计范围、必要时扩 scale、重编码当前 group 已写前缀、写新 token。一般情况复用已在 UB 中的投影行；不保留全量 BF16 shadow。
- 新 group 首次写入就计算 scale；后续仅当当前值超出旧 scale 可表示范围时增大 scale。只重编码当前 group，历史 group 的 scale 保持不变。
- scale 增长使用二的整数次幂比例，减少已有 FP8 正常数的再次舍入。subnormal 仍可能损失，不能称为全程无损。
- 两种初始标定：`PSPKV_FP8_SCALE_POWER2=1` 将初始 scale 向上取二次幂；`=0` 保留原 max/limit 标定。后者在共享、128-token 组下，prompt 的 scale 与编码字节通过旧 producer 的精确对照。

开关 `PSPKV_FP8_SCALE_MODE=legacy/shared/page/group64/group32`，默认仍为 `legacy`；`page` 表示独立 K/V、128-token group。新策略仅接入 centered、fixed E4M3/E5M2 的 batch 路径，必须同时构建新 Native 和 Cube 库。质量结果未证明所有标定策略普遍更优，因此保留可选开关，不自动推广。

## 3. FP4 的有界 BF16 窗口

文件：[pspkv_tail.h](../../native/pspkv_tail.h)、[pspkv_rope.h](../../native/pspkv_rope.h)、[strategy.py](../../../vllm/v1/attention/backends/psp_kv_ascend_strategy.py)、[pipeline_runtime.py](../../pipeline_runtime.py)、Cube consumer。

- `PSPKV_FP4_RESIDUAL_TOKENS` 允许 128/256/512，仍只支持 centered、finite E2M1、独立 K/V channel scale、单请求。
- 新 `quant_store_tail` 直接按带 stride 的 K/V 做 BF16 DataCopy，不经过 FP32、stack、量化/解码。这是逻辑位置的环形窗口，兼容非连续物理页。
- RoPE writer 和 Cube overlay 使用真实窗口大小，去掉固定 128 的 head stride 和取模。
- 对短 prompt，在 `W+1` 重放前，ring 仍保存完整原始前缀，此时可安全更新 center/channel scale，并重编码整个 W-token 前缀。页表映射覆盖整个前缀，不能假定所有 token 在一个连续物理页中。
- 这是一次性前缀重标定。原版 W=128 已有这一步，本轮扩展到 W=256/512；没有宣称实现历史数据已离开窗口之后的周期性全局重标定。

每请求、28 层的额外 BF16 K/V 窗口为 7/14/28 MiB。窗口越大，覆盖和读取成本也可能越高；它并不是免费的质量修复。

## 4. 质量采集和计时隔离

文件：[quality_runtime.py](../../quality_runtime.py)、[evaluate_cache_quality.py](../../evaluate_cache_quality.py)、[quantization_audit.py](../../quantization_audit.py)、[run_nvidia_strategies.sh](../../run_nvidia_strategies.sh)。

- 在强制目标 token **之前**记录原分布，跳过第 0 个 prefill 分数。
- 每步保留 top16；每 32 步及第 1 步采集全词表 KL，参考文件以 prompt/target digest 校验。KL 是抽样的全分布 KL，不是截断 top16 KL。
- 自由生成保存原始 token IDs，计算重复 4-gram；另保留固定检索检查。没有将这几个诊断窗口称为标准任务集成绩。
- audit 读取第 0/14/27 层实际缓存字节、scale 和当前投影，统计新页、溢出、重建误差以及 encoder 对照；只在显式诊断时同步。
- 修复本轮诊断造成的显存保留：混合 prefill/decode 的单行 view 会持有大投影父张量，因此 audit 不登记这种 view。计时前清空登记并关闭 audit；原版性能重新以 audit=0 的新进程采集。失败日志仍保留，未计入性能表。

## 5. 尚未加入的建议

没有直接周期性改变全历史共用的 K center 或 V center：那会改变旧缓存的含义，需要逐页参数、输出修正或完整历史重编码。没有把层 0 的自适应选择改为按层/head 混合精度，也没有实现 batch FP4 或原生 FP8/FP4 Cube matmul。本轮主速度实验固定 E4M3，这些自适应限制不参与该实验。

Basic、Enhanced、BTKV 在 Ascend 端仍共用规范化 consumer；整模型主实验运行 Enhanced，不能把同一结果重复写成三套独立 kernel 的测量。

# FP16 / INT8 混合精度迁移实测（2026-11-13）

## 结论和测试条件

910B3 真卡完成新协议、精度选择、混合页完整 attention 和 vLLM eager 接入。
这不是旧固定 0.0625 scale 的 C8 测试；采用动态 per-page/head/channel scale。
NPU4，Qwen3-1.7B，模型/query FP16，B=1，page=128，D=128，split=8。
主对照输入512、输出64，贪心、忽略EOS，每种策略预热后测2轮均值。
所有策略两轮生成 token 均与原生 FP16 一致；仅说明该固定样本一致，不能代替质量认证。

## 延迟与精度分布

/models/Qwen3-1.7B: input=512, output=64, batch=1

Mode | Prefill(s) | Decode(s) | Total(s) | vs native | vs mixed FP16 | Tokens equal
--- | ---: | ---: | ---: | ---: | ---: | ---
native_fp16 | 0.116506 | 3.220766 | 3.337272 | +0.00% | -30.26% | True
mixed_fp16 | 0.089811 | 2.472268 | 2.562079 | +23.23% | +0.00% | True
fullpage_int8 | 0.087508 | 2.485285 | 2.572793 | +22.91% | -0.42% | True
adaptive_1e-06 | 0.089568 | 2.677209 | 2.766776 | +17.09% | -7.99% | True
adaptive_1e-05 | 0.098096 | 2.676509 | 2.774605 | +16.86% | -8.30% | True
adaptive_0.0001 | 0.092462 | 2.586117 | 2.678578 | +19.74% | -4.55% | True

Positive percentages mean latency reduction. Native comparison also changes the attention implementation.

Mode | FP16 page-heads | INT8 page-heads | Valid KV bytes | Reserved arena bytes
--- | ---: | ---: | ---: | ---:
mixed_fp16 | 1120 | 0 | 65945600 | 528482304
fullpage_int8 | 224 | 896 | 36585472 | 528482304
adaptive_1e-06 | 1120 | 0 | 65945600 | 528482304
adaptive_1e-05 | 1120 | 0 | 65945600 | 528482304
adaptive_0.0001 | 249 | 871 | 37404672 | 528482304

Reserved arena remains FP16-sized; payload reduction is not a scheduler capacity increase.

自适应门限1e-4：896个完整 page-head 中871个选择INT8、25个回退FP16；
另有224个未写满的 tail page-head 保持FP16。有效KV payload从65,945,600B降到37,404,672B，减少43.28%。
门限1e-6和1e-5在该模型样本上全部保留FP16，不能把它们的结果称为INT8压缩收益。
固定INT8也只量化完整页，尾页仍是FP16。

与原生相比，自适应1e-4总耗时下降19.74%；但与同一自制attention的FP16对照相比慢4.55%。
固定完整页INT8比同实现FP16慢0.42%。因此当前证据支持混合精度功能迁移成功，
尚不支持“量化本身已带来额外速度收益”。原生对照还改变了attention实现，收益不能全部归于量化。

本轮prefill指标是CPU可见首token时间，等于脚本的TTFT，未细分首token内的kernel时间；
decode为后续63token，总时间为两者之和。模型加载和策略初始化不计入请求时间。
精度审计、状态读回和JSON输出在计时结束后执行。

Serving arena仍预留528,482,304B，所有混合策略相同；另有8,838,144B协议元数据。
这不是实际进程显存减半，也不是scheduler容量翻倍。离线只读compact snapshot另有算子验证。

## Decode 新页关闭补充测试

输入135、输出192，算术后缀 `17 + 25`，同模型同卡，每策略预热后测1轮。
生成期间跨过256 token页边界，覆盖decode新页从FP16关闭为INT8及后续新尾页。

/models/Qwen3-1.7B: input=135, output=192, batch=1

Mode | Prefill(s) | Decode(s) | Total(s) | vs native | vs mixed FP16 | Tokens equal
--- | ---: | ---: | ---: | ---: | ---: | ---
native_fp16 | 0.093089 | 8.810348 | 8.903436 | +0.00% | -8.46% | True
mixed_fp16 | 0.088125 | 8.120459 | 8.208584 | +7.80% | +0.00% | True
fullpage_int8 | 0.097229 | 8.174683 | 8.271912 | +7.09% | -0.77% | True
adaptive_1e-05 | 0.088155 | 9.050771 | 9.138926 | -2.64% | -11.33% | True
adaptive_0.0001 | 0.120626 | 8.767427 | 8.888054 | +0.17% | -8.28% | True

Positive percentages mean latency reduction. Native comparison also changes the attention implementation.

Mode | FP16 page-heads | INT8 page-heads | Valid KV bytes | Reserved arena bytes
--- | ---: | ---: | ---: | ---:
mixed_fp16 | 672 | 0 | 37388288 | 528482304
fullpage_int8 | 224 | 448 | 22708224 | 528482304
adaptive_1e-05 | 672 | 0 | 37388288 | 528482304
adaptive_0.0001 | 273 | 399 | 24313856 | 528482304

Reserved arena remains FP16-sized; payload reduction is not a scheduler capacity increase.

全部策略的192个输出token与native FP16逐token一致。
输出开头得到42；后续长生成在原生FP16中也出现重复句，不能把token一致等同于生成质量合格。
自适应1e-4在该样本选择399个INT8、273个FP16 page-head，
其中224个是尾页、49个完整页被误差门限拒绝。
这里量化相对同kernel FP16仍无额外延迟收益；单轮小差异不能作为稳定加速证据。

## 原生算子与CPU测试

- 6种策略：FP16、完整页INT8、adaptive门限0/1e-6/1e-5/1e-4。
- 每种策略split=1/4/8/32，对FP64参考；测试随机物理分页、GQA共享前缀。
- 已选择INT8的NMSE与实际重建误差一致；FP16回退逐bit保留原值；尾页保持FP16。
- 完整attention对实际缓存数据的FP64参考，最大输出绝对误差不超过3.052e-5。
  该误差是attention计算误差，不是相对未量化KV的模型质量误差。
- 离线compact后的真实byte offset仍可读；相同4个活跃页的完整页INT8+尾页FP16
  arena为327,680B，对应全FP16为524,288B，减少37.5%。
- 补充真卡测试通过int64 slot写入、GQA group=1/8、合法空序列和非法物理页保护。
- 页最后一个token取40时，新scale确认为40/127；关闭页拒绝追加；物理页回收重置。
- CPU协议8项测试通过，覆盖策略合法性、完成页索引、容量计算、快照只读和重复页拒绝。
- CANN编译成功；有52条host侧cce_global attribute ignored警告，保留原始build2.log。

原始数据在 [results/mixed-20261113](results/mixed-20261113)，
服务器在 `/root/zhang/pspkv-mixed-20261113`。
实现、限制和命令见 [MIXED_PRECISION.zh-CN.md](MIXED_PRECISION.zh-CN.md)。

## 尚未完成

在线变长分配器和scheduler容量接入、serving graph、prefix/chunked prefill/CP兼容、
更长上下文和多batch的量化净收益、正式NLL/PPL仍需完成；任务集精度评测见
[`ascend/results/2026-11-14-mixed-eval/REPORT.zh-CN.md`](../../../../ascend/results/2026-11-14-mixed-eval/REPORT.zh-CN.md)。
当前完整attention是Vector实现，不是INT8 Cube matmul；Q/P没有进一步量化。
这版不声称已迁移NVIDIA Basic/Enhanced/BTKV物理格式，也不支持FP8/FP4。

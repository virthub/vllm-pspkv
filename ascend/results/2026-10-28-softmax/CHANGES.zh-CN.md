# 本轮修改

本轮基于 10 月 28 日批量适配与质量修复后的代码，改动集中在 Cube attention 消费端。
此前的中心化、直接写入、融合 RoPE、跨层元数据复用、V 双缓冲、K 预取、FP4 有限编码和 BF16 尾窗口继续保留。

## 1. 向量 online softmax

文件：`ascend/native/pspkv_cube.asc`。

旧实现对每个 512-token tile、每个 Q head 分别执行 ReduceMax → GetValue → 标量最大值更新 → SetValue → Exp → GetValue → ReduceSum → GetValue。中间多次等待 Vector 与标量单元，并逐 head 转换概率、缩放累计输出。

新实现：

- `CubeRowReduce` 用 WholeReduce 得到每行 8 个部分结果，再用 BlockReduce 合并；最大值和分母均为 FP32。
- running max、alpha、denominator 放在既有 `rBuf` 中，每个 head 对应一个向量元素。
- Brcb 将每个 head 的值广播到 32-byte block，再用 repeat stride 同时更新多个 head。
- 对所有 head 的 score 统一执行缩放、Exp 和 BF16 Cast；只有最终向 split merge 输出 header 时才读取标量状态。
- 不完整 tile 仍保留长度掩码和明确的 Scalar/Vector 依赖；空 split 保持中性部分结果。

复用 `rBuf` 的 2048 bytes 和 PV 尚未使用的 `oBuf`。没有新增 UB buffer，没有把 online softmax 状态降为 BF16；P 矩阵继续按原路径转换为 BF16 后交给 Cube。浮点归约树可能导致末位差异，须通过数值与模型检查。

## 2. FP8 reader 的转换

文件：`ascend/native/pspkv_tiled.h`。

FP8 Gather 得到的 FP32 LUT 值已被舍入为 BF16。将上半字 GatherMask 改成 Vector Cast，对有限值是精确转换，省去 GatherMask 的标量计数结果。FP4 的 packed-pair Gather 保持原实现。

曾尝试用 V_MTE2 / MTE2_V 定向事件替换输入 DMA 后的 PIPE_ALL。同步与 Cast 合并版本在混合精度图重放中出现 NaN，未进入最终代码。两项分开时均通过该检查，但同步版本比仅改 softmax 更慢，因而保留原同步，仅采纳 Cast。失败证据及各版本冻结在 `raw` 与服务器实验目录；尚未确认合并版本异常的具体底层原因。

这里仍然先将 FP8 tile 转成 BF16，经过 GM bridge 交给 Cube。没有实现直接 FP8 Cube matmul，也没有消除 GM 中间 tile。

## 3. 三路消融

新增 `ascend/benchmark_cube_ablation_npu.py`，使用 Qwen2.5-7B 的 28 Q / 4 KV / 128 head dimension：

1. 原生 `_npu_paged_attention`，直接读取密集 BF16 cache。
2. 同一自定义 Cube kernel，读取 packed lossless BF16 cache。
3. 同一自定义 Cube kernel，读取中心化 E4M3 cache。

固定随机种子、长度、batch、split、graph 计时。BF16 路径与原生结果比较，FP8 路径包含量化误差；另采集带 instrumentation 的阶段计数，不混入正常计时。

同一 Torch namespace 的不同库必须在不同进程加载。三个版本分别冻结源文件、动态库 hash 和结果。第二与第三路之差包含不同存储分支、缓存和解码影响，不能简单相减当成纯解量化耗时。

## 适用范围

Basic / Enhanced / BTKV 在当前 Ascend 适配中共用这套规范化消费路径，这次不是三种独立硬件 kernel。四种原始精度由矩阵检查覆盖；高并发整模型实验仍使用已支持的固定中心化 FP8。没有新增 batch FP4、chunked prefill、原生 FP8/INT8 Cube、跨卡通信优化。

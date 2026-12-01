# NVIDIA develop 与 Ascend 并行方式逐项核查

核查日期 2026-11-05。重新执行 `git fetch origin develop` 和 `git ls-remote`，最新仍为 `f2d13a082f062db6785e4cfae23124948b0b1685`（2026-10-31），相比 11 月 2 日没有更新。本地完整源码位于 `/home/zmh/workspace/vllm-pspkv-develop-20261102`，服务器此前已导入相同提交到 `/root/zhang/vllm-pspkv-develop-20261102`。本次未合并到 Ascend 运行代码，没有 NVIDIA 现场性能测试。

2026-11-06 收尾时再次 fetch，最新提交仍相同。

## 必须区分的三种划分

1. 单卡内算子并行：将同一个 attention 分成 CUDA CTA/warp/thread 或 Ascend 核/tile 任务。split-K 在此处指拆分历史 KV 上下文，并不是把模型分给多张卡。
2. 模型张量并行 TP：跨卡切分投影/MLP 权重和 attention heads；每层需要规约投影结果。
3. 上下文并行 CP：跨卡切分上下文 token，各卡持有不同时间位置的 KV，借助 KV 交换或局部 softmax 统计量合并得到完整 attention。

NVIDIA PSP-KV 自定义 kernel 主要实现第 1 类，依托 vLLM 的模型实现接入第 2 类。当前 Ascend 独立 CP 脚本组合第 1 类和第 3 类，每卡复制权重；不能把两种多卡方案的收益直接对比。

## NVIDIA：实际入口决定运行哪个 kernel

后端文件 `vllm/v1/attention/backends/psp_kv_attn.py`，decode 分派从约第 420 行开始。

| 路径 | 实际数据流 | 并行粒度 |
| --- | --- | --- |
| Basic，format=0 | 先将压缩 KV 解到完整 staging，再运行 uniform consumer | 解量化与 attention 分开；当前 uniform kernel 的 grid=(num_tokens,Qheads,num_seqs)，block=1 thread，只有 token_idx==seq_idx 的任务有效 |
| Enhanced，format=1 | 直接给压缩 KV、offset、precision 和 scale；按 dtype/格式选 kernel | 标量 fallback 为 Q head×sequence×split-K×split-H；Tensor Core 路径为 KV head×sequence×split-K |
| BTKV，format=2 | 接口校验 TMA 描述符，再进入参考 paged kernel | 当前仍是 Q head×sequence×2 个 split-K×2 个 split-H，128 threads/CTA |

Basic 的 `uniform_attention_kernel.cu` 是透明消费的参考实现，不能仅因名称是 Basic 就认为它采用高效 Tensor Core。虽然仓库还存在 `paged_attention_basic.cu` 的 split-K/H 实现，当前 Python format=0 路由走 staging+uniform，并非该文件中的所有 kernel 都在正常路径执行。

BTKV 的 C++ wrapper 明确写道 reference kernel 不消费 TMA descriptors，只验证它们。因此此提交不能作为已经实现 Blackwell TMA 流水优化的证据。

## NVIDIA：Enhanced 的单卡划分

标量 fallback：

- CUDA grid=(Q heads, batch sequences, 2×2)，每 CTA 128 threads。
- split-K 把历史 cache pages 分为 2 份；CTA 内 threads 继续按不同 pages 分工。
- split-H 把输出 head_dim 分为两半，降低每线程 V 累加器压力；每半仍计算完整 QK score，因此会重复部分工作。
- 每个 split 保存 max、sum、未归一化输出；第二个 kernel 做数值稳定的 softmax 合并。

Tensor Core 路径：

- grid=(KV heads, sequences, split-K)，一个 CTA 服务同 KV head 的 GQA query-head 组，复用 K/V。
- 主要路径 `TC_THREADS=32`，即一个 warp；最终 merge 通常用 128 threads。历史页按 16 token 为块加载。
- 常规半精度路径使用 16×16×16 WMMA；FP32 累加。GQA 不足 16 时补零，不能按矩阵尺寸推断全部有效利用率。
- `cp.async` 每次搬 16 bytes，从 global 到 shared，K/V 双缓冲，预取下一页；shared-memory tile 可以直接供 WMMA/ldmatrix 使用，无需解量化后写整个历史到 global。
- 常规 split 数读取 `PSPKV_TC_NUM_SPLITS`，该提交 C++ 默认实际为 16（注释仍写 8）；部分 opt-in 路径固定使用自己的 split 数。
- Qwen3-4B 形状为 Qheads=32、KVheads=8、GQA=4；batch=8、split=16 时形成 8×8×16=1024 个 CTA 任务，但实际同时运行数量受资源限制，不等于 1024 个物理计算单元。

分派约束同样关键：lossless FP16/BF16、统一 FP8 和符合条件的混合 FP8 有 Tensor Core 路径；当前 mixed 分派显式排除 K 或 V 为 4-bit，因为新 INT4 需要分组 scale，可能回退标量路径。不能把文件里存在的 FP4 WMMA 函数解释为所有 FP4 请求都使用它。

Native FP8 MMA 为 opt-in，需要 `PSPKV_NATIVE_FP8_MMA`，并会额外量化 Q。代码 wrapper 注明该加载路径需要 sm_120a 构建；公共 helper 标注 SM89+ 不代表整个加载路径可以在任意 SM89 卡上直接运行。该模式的计算精度合同与本项目严格 FP32 CP 实验不同。

还有一点：CUDA 的 FP32 target + lossless 路径会分派到 TF32 Tensor Core kernel，不能直接当作禁用 HF32/TF32 的严格 FP32 参考。

## NVIDIA：量化与多 token 并行

- scale 估计：一条 CUDA thread 负责 (token,KV head,16-dim group)，先在这 16 维内求 max，再以 atomicMax 合并同物理 block 的各 token；后续 finalize kernel 写尺度。
- scale 表按 layer、K/V、物理 block、KV head、group 保存。
- 实际 FP4/INT4 保留分组 scale；FP8 finalize 会把同一 head 的最大值广播到各 group，让 Tensor Core 可以使用单一 block/head scale。表有 group 维不等于 FP8 实际每组独立。
- 自适应 precision code 仍按物理 KV block（K/V 分开编码），不能把它与每层/每 group 的 scale 粒度混淆。
- multi-token 路径让同序列多个 query token 共享一次 K/V 页读取和解码，面向 speculative verify/mini-prefill；不等于可以把自回归未来 token 同时算出来。
- chunked prefill 将多序列 prefix 解码合为批量 kernel，再调用 attention，减少逐序列 host 同步。批量 kernel 数减少不等于所有 staging 都消失。

## NVIDIA：多卡 TP

Qwen3 模型文件使用 `QKVParallelLinear` 和 `RowParallelLinear`：

- Q heads 按 TP 卡数划分；KV heads 足够时切分，不足时复制（例如 KVheads 小于 TP size）。
- MLP gate/up 使用列并行，down 使用行并行；attention 输出投影也是行并行。
- 每卡计算权重分片，行并行投影后通常 all-reduce 激活；整体通信由 vLLM TP 层管理。
- PSP-KV attention 后端读取 `num_kv_heads_per_partition`，kernel 处理当前 rank 的局部 heads。

本次核查的 PSP-KV Python 后端没有实现我们这套 zigzag ring CP / per-layer FP32 statistics HCCL 协议，不能从框架支持 CP 推断该自定义后端的 CP 已经验证。

## Ascend：当前独立 CP 的两层并行

跨卡：

- 全局输入 N、CP=P 时分成 2P 段，每卡持有一段前部和一段对称尾部（zigzag），总计约 N/P token；全局 RoPE 位置不变。
- Prefill 每层依次消费本地与环中其他卡 KV；交换的是整个本地层 KV 分片，P=2 时每卡每层一次 send/receive。
- 本地 attention 的 query tile 默认 256，KV tile 默认 4096；FP16 tile 用一次原生 Vector Cast 转成 FP32，然后跨多个 query tile 复用。
- Decode 每步的新增 KV 轮流归一个 rank 所有；各卡对本地 KV 算 max、sum、未归一化输出，每层 all-gather FP32 统计量并全局合并。权重、QKV/MLP 在两卡复制执行。
- Prefill KV ring 使用 FP16 时载荷减半；decode 的统计量依旧 FP32，不随 KV 存储格式减半。

卡内：

- Decode 原生任务为 batch×KVheads×splits，最多调度 20 个 Cube 组，mix(1,2) 表示每组一个 Cube 配两个 Vector 执行角色。
- 默认 splits=4；内部 KV tile=2048 token，head_dim=128，GQA 组共享一次 KV tile 解码，Cube M 方向按 16 行组织。
- 本轮 2K CP=2，每卡约 1K 上下文；4B/1K CP=2 每卡约 512。这些长度只占一个 2048 tile，split=4 中会出现空 split。空任务已快速处理，但不能认为四个 split 都有有效 attention 工作。
- FP16 输入由 Vector/UB 批量 Cast，经过有界 GM tile 桥接给 Cube；Cube QK/PV 与 Vector online softmax 协作。有界不等于零 GM 往返。
- CUDA CTA/warp 的对应物不是一个 AI Core；不能按线程数与核心数直接作利用率对比。

## 差别对性能的意义

| 项目 | NVIDIA Enhanced 优化路径 | Ascend 当前 CP 实验 |
| --- | --- | --- |
| 多卡主要划分 | 模型 TP，head/权重分片 | 上下文 token 分片，权重复制 |
| K/V 解码后的位置 | shared memory/寄存器，供 Tensor Core | UB 后仍有有界 GM bridge，再供 Cube |
| 读写重叠 | cp.async 双缓冲等路径 | 局部 kernel 有流水，跨卡 ring 尚未与 attention 重叠 |
| Decode 跨卡通信 | TP 的激活规约，取决于模型配置 | 每层 FP32 softmax 统计量 all-gather |
| FP16 KV 对通信的作用 | 不会自动缩小 TP 激活规约 | 缩小 prefill KV ring，不能缩小 decode 统计量 |
| 精度 | FP16/BF16/FP8/TF32 等按分派选择 | 模型与 QK/softmax/PV 严格 FP32，禁用 HF32 |

因此，不能仅用“CUDA 线程多、Ascend 核少”解释差距。更直接的差别是中间数据是否留在片上、任务粒度是否有足够有效工作、通信是否暴露在关键路径、以及比较时是否使用相同计算精度。

## 便于核对的源码入口

- [CUDA Python 分派及 Basic staging](/home/zmh/workspace/vllm-pspkv-develop-20261102/vllm/v1/attention/backends/psp_kv_attn.py:428)。
- [Enhanced wrapper 的实际分支和 split 参数](/home/zmh/workspace/vllm-pspkv-develop-20261102/csrc/attention/psp_kv_wrapper.cu:443)。
- [BTKV 描述符只校验、不消费的说明](/home/zmh/workspace/vllm-pspkv-develop-20261102/csrc/attention/psp_kv_wrapper.cu:694)。
- [Enhanced Tensor Core 任务和双缓冲](/home/zmh/workspace/vllm-pspkv-develop-20261102/csrc/attention/psp_kv/enhanced/paged_attention_enhanced.cu:231)。
- [Qwen3 的 TP head 与 QKV/输出投影](/home/zmh/workspace/vllm-pspkv-develop-20261102/vllm/model_executor/models/qwen3.py:78)。
- [Ascend CP ring 与统计量交换](/home/zmh/workspace/vllm-pspkv/ascend/context_parallel_opt/experiment.py:81)。
- [Ascend 卡内任务分配](/home/zmh/workspace/vllm-pspkv/ascend/context_parallel_opt/native/cp_fp32_cube.asc:220)。

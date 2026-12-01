# Ascend 910B INT8 KV 实现与完整模型现场测试

日期：2026-11-12。已实现两条独立 INT8 KV 路径、原生融合 writer，完成 NPU 正确性检查及三个 FP16 模型的完整请求对照。保留所有负收益和质量分叉。

## 结论

INT8 K/V 数据主体字节数是 FP16 的一半，另外有少量 center/scale 元数据。INT8 Cube 路径的 QK 和 PV 都真实调用 INT8 输入的原生矩阵乘，不在 Python 解码完整历史 KV 为浮点页。但此版本是未融合的算子编排，score、概率及部分结果仍经过 GM，不能宣称片上完成全部 attention。

512 输入、64 输出、batch=1 下，未融合 INT8 Cube 路径在三种模型上都慢于 FP16；官方融合 INT8 KV 在 0.6B、4B 上略慢。7B 主表三轮均值曾快 3.81%，但六轮交替复测变为慢 2.17%，仅 3/6 轮胜出，因此不能宣称稳定提速。8K 长输入补测同样未证明 INT8 已加速。

功能实验已经跑通；性能目标尚未达成。当前结果不能替换原 vLLM 服务后端的性能或部署质量结论。

## 与图片一致的请求形状对照

单位 ms。模型/compute dtype=float16；每请求输入 512 token、输出固定 64 token、batch=1；cache capacity=640，向 128 对齐。三轮循环轮换模式顺序，完整形状和输出长度各预热一次，正式结果取全部三轮均值。

本实验是同一 Transformers eager 框架、同一 FP16 权重、同一物理卡上的原生 FP16 FIA 与两条 INT8 路径对照；不是 NVIDIA 图片中的 vLLM/FA2 运行栈。绝对延迟不能跨框架/硬件比较。原生 FP16 基线也使用融合 copy，未人为降低其性能。

| 模型 | 阶段 | FP16 KV 基线 | INT8 KV 融合读取 | INT8 Cube QK/PV |
| --- | --- | ---: | ---: | ---: |
| Qwen3-0.6B | prefill | 51.180 | 65.596 | 66.418 |
| Qwen3-0.6B | TTFT | 51.421 | 65.801 | 66.623 |
| Qwen3-0.6B | decode（63 步） | 3029.664 | 3137.525 | 4113.460 |
| Qwen3-0.6B | total | 3081.085 | 3203.326 | 4180.083 |
| Qwen3-4B | prefill | 63.579 | 82.953 | 83.283 |
| Qwen3-4B | TTFT | 63.777 | 83.171 | 83.487 |
| Qwen3-4B | decode（63 步） | 3718.917 | 3743.218 | 5004.273 |
| Qwen3-4B | total | 3782.693 | 3826.389 | 5087.760 |
| Qwen2.5-7B（基础版） | prefill | 55.532 | 61.697 | 61.858 |
| Qwen2.5-7B（基础版） | TTFT | 55.739 | 61.942 | 62.072 |
| Qwen2.5-7B（基础版） | decode（63 步） | 2486.185 | 2383.214 | 3444.283 |
| Qwen2.5-7B（基础版） | total | 2541.924 | 2445.156 | 3506.355 |

TTFT 包含 prefill、首 token 选择及 CPU 返回；decode 为之后 63 步及最终输出返回。Total=TTFT+decode，不含加载模型、分词、预热或 HTTP。KV 校准、写入和转换成本包含在请求内，没有从候选计时中扣除。

| 模型 | 融合读取 Total 相对基线 | INT8 Cube Total 相对基线 |
| --- | ---: | ---: |
| Qwen3-0.6B | -3.97% | -35.67% |
| Qwen3-4B | -1.16% | -34.50% |
| Qwen2.5-7B（基础版） | +3.81% | -37.94% |

正值为延迟降低，负值为更慢。上表 7B 的正均值没有在独立重复中复现，见后文。

## KV 存储

| 模型 | FP16 KV MiB | INT8 KV MiB | 另计元数据 MiB |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B | 70.000 | 35.000 | 0.4375 |
| Qwen3-4B | 90.000 | 45.000 | 0.5625 |
| Qwen2.5-7B（基础版） | 35.000 | 17.500 | 0.2188 |

这是实际分配的静态 KV tensor 字节，不是 vLLM allocator 报告的最大 token 容量，也不是整个进程显存减半。权重、score/概率工作区和输入 mask 仍占内存；本实验没有测试容量翻倍后的在线吞吐。

## 实现内容

1. `runtime.py`：独立 INT8 CacheLayer；K 请求级中心化，K/V 独立通道 scale，prompt 校准后固定使用，INT8 饱和范围 [-127,127]。无全历史浮点 shadow；prefill 当前 attention 仍使用原始 FP16 K/V，缓存转换计入 prefill。
2. `int8_fused`：FP16 Q + INT8 KV 调用官方 `npu_fused_infer_attention_score`，提供 K/V antiquant scale。没有在 Python 展开完整浮点 KV；没有通过硬件 trace 断言官方内核内部零 GM 工作区，也没有将此路径称为全整数计算。
3. `int8_cube`：K 通道 scale 折进 Q；动态逐 query-head 量化 Q，INT8 QK 原生 quant_matmul；浮点 exp/分母；未归一化权重按 ×127 量化为 INT8；INT8 PV 原生 quant_matmul，再按 V scale/127 恢复并除以分母。两个 matmul 的输出尺度为 1/65536，避免裸整数点积转换到 FP16 时溢出。
4. `native/writer.asc`：将 FP16 新 K/V、中心化、通道缩放、最近偶数舍入、饱和、scatter 融合为一次 Vector kernel；FP16 基线使用同一扩展的 copy。只支持 head_dim=128、contiguous 输入，host 检查设备/shape/slot。
5. `benchmark.py`、`summarize.py`、`run.sh`：一键多模型、三模式、均值/标准差、TTFT/prefill/decode/Total、自由生成匹配率、独立 teacher-forced NLL、CSV/JSON 和终端表格。拒绝缺失轮次、不同请求形状、计时阶段不自洽或输出 token 不完整。

与 NVIDIA c2fb80a 的区别：NVIDIA 4-warp kernel 将 QK/softmax/PV 及分组缩放放进同一 CUDA kernel，并以 shared memory/寄存器保存 tile；本版借鉴整数 QK/PV 思路，采用逐通道尺度折进 Q，仍分多次调用 Cube 与 Vector 算子。因此不是 CUDA kernel 的逐指令移植，也不保证量化结果逐位等价。

## 安装版本的能力核实

当前 CANN 9.0.0 / torch-npu 2.10.0 在普通 decode（Q_S=1、无独立 QueryRope/KeyRope）拒绝 Q/K/V 全 INT8 的 FIA V3/V4 路径：错误为 `not support qkv datatype all int8`。FP16 Q + INT8 KV 路径可运行。没有把另一个硬件或场景支持表当成当前服务器已支持。

随后独立验证了 native `npu_quant_matmul` 的 INT8 QK/PV 形状，均通过 FP32 点积对照，之后才接入模型。官方资料：[INT8 quant matmul](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_quant_matmul.md)，[FIA 数据类型及量化约束](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/aolapi/context/ops-transformer/aclnnFusedInferAttentionScoreV4.md)。

## 正确性和质量

独立 attention 使用 CPU FP64 dense reference，验证不同 GQA（16Q/8KV、32Q/8KV、28Q/4KV）、135/512 有效 token、容量大于有效长度和尾部 mask。INT8 Cube 相对 RMSE 为 1.85%/2.36%/2.87%，融合 KV 为 0.87%/1.03%/1.09%；这是近似误差，没有把量化称为逐位无损。

Writer 检查覆盖 FP16/INT8、batch=2、slot=0/8，整张缓存与参考逐位一致，确认没有改写其他 slot。初次编译遇到 host `write` 函数同名冲突，重命名修复后编译及 NPU 检查通过，失败日志保留。

| 模型 | INT8 融合读取自由生成匹配率 | INT8 Cube 自由生成匹配率 | 基线 NLL | 融合读取 NLL | Cube NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 65.62% | 25.00% | 2.13208 | 2.14693 | 2.15859 |
| Qwen3-4B | 100.00% | 100.00% | 2.39250 | 2.39096 | 2.29414 |
| Qwen2.5-7B（基础版） | 100.00% | 100.00% | 1.61002 | 1.61025 | 1.60295 |

自由生成匹配率按所有轮次、对应位置 token 统计；分叉后会连带改变后续输出，不等于任务准确率。4B/7B 在本次 64-token 自由生成完全一致；0.6B 有明显分叉，不能宣布其质量与基线相同。NLL 是固定原文 prompt 后 63 个预测位置的 teacher forcing（含首个 prefill 预测），不计入性能。某一窗口 NLL 变低不代表模型能力提升；本轮没有完整语料或任务集评测。

## 独立重复和长上下文

为避免将 7B 主表中的波动当成稳定加速，额外在同卡对 FP16/融合 INT8 做六轮交替重复：

| 轮次 | FP16 Total ms | 融合 INT8 Total ms | 延迟降低 |
| --- | ---: | ---: | ---: |
| 1 | 2723.826 | 2557.483 | +6.11% |
| 2 | 2575.528 | 2587.131 | -0.45% |
| 3 | 2473.579 | 2995.335 | -21.09% |
| 4 | 2527.302 | 2509.989 | +0.69% |
| 5 | 2502.605 | 2474.031 | +1.14% |
| 6 | 2601.315 | 2614.219 | -0.50% |

六轮均值 FP16 2567.359 ms，融合 INT8 2623.031 ms，INT8 慢约 2.17%，仅 3/6 轮快；完整输出与基线一致。结论为没有证实稳定加速，保留主表与重复实验全部记录。

0.6B 增加到 8192 输入、64 输出，三轮结果：

| 阶段 | FP16 KV ms | INT8 融合读取 ms | INT8 Cube ms |
| --- | ---: | ---: | ---: |
| prefill | 138.562 | 161.113 | 161.111 |
| decode | 2987.441 | 3020.391 | 3969.843 |
| total | 3126.320 | 3181.961 | 4131.298 |

8K 完整请求融合 INT8 慢 1.78%，Cube 慢 32.15%。融合 INT8 三轮自由生成全相同；Cube 匹配率 12.5%，不能按该项宣布长文质量通过。8192 输入比512更长，但还不是128K/高并发容量受限场景。

## 性能含义与下一步

- 本轮没有证明 INT8 在所测请求下稳定快过 FP16。短上下文单请求本身不是最有利于 KV 带宽节省的场景。
- 原生整数矩阵乘已消除了由我们显式创建浮点 KV 临时页的需求，但当前 Q 缩放/量化、mask、exp/分母、P 量化、两次矩阵乘及恢复尺度仍由多个算子启动，并写读小型 GM 中间张量；功能成立不等于融合性能成立。
- 后续应将 Q 量化、两次整数 Matmul、online softmax/P 量化和 scale 恢复融合成 tile kernel，优先减少启动与 score/P 往返；继续检查小 GQA 的 padding 和核任务粒度。
- 质量方面应对 Q/P 使用更细粒度或 tile 内动态尺度，补长生成/多文本 NLL/检索评测。不能单靠短生成逐 token 一致宣称部署质量达标。
- 当前只接入独立 Transformers 实验，尚未注册成 vLLM 原生分页 INT8 后端；生产服务接入和连续批处理属于后续工作，旧入口继续可用。

## 复现与原始记录

服务器 ROOT=`/root/zhang/pspkv-int8-20261112`。完整脚本和参数见 [运行说明](../../int8_kv/README.zh-CN.md)。默认一条命令完成三模型并在终端输出表格。

- `raw/main-512-64-r3/benchmark.json`：27 次正式请求、9 个独立 NLL 记录，模型类型/层数/heads/prompt hash。
- `raw/main-512-64-r3/comparison.csv` 和 `summary.json`：三轮均值及标准差。
- `raw/repeat-7b-fused-r6/`：六轮独立重复；`raw/long-06b-8192-64-r3/`：长上下文补测。
- `raw/probe-v1/`：安装版本支持/拒绝路径；`raw/probe-matmul/`：INT8 Cube 点积对照。
- `raw/verify-final/`：FP64 attention 和 writer 边界检查；`raw/smoke-06b/`：早期 Torch writer 冒烟记录，输出8，不与主表输出64直接比较。
- 原始 stdout/JSON、每次源码哈希和二进制哈希均保留。模型缓存和旧环境只读挂载；未停止其他模型服务，测试卡4已释放，旧TTFT脚本SHA256检查通过。

本地报告有效性4项测试及适用 pre-commit 检查通过。最终接口/二进制检查和全部测试输出随报告保存。

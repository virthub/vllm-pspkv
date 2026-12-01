# 混合 INT8 推理的 prefill 直接写入

完整 fresh prompt 已提供每个完整页的原始 K/V。本实现直接从这些张量计算逐页逐通道 scale、量化误差和格式选择，写入最终缓存格式，减少中间 FP16 缓存的写入与读回。未满页保留 FP16，decode 继续使用已有 append 和封页路径。

`prefill_writer="legacy"` 保持原路径；`prefill_writer="direct"` 显式选择直接写入。性能结果与原始数据位于 [实验目录](results/prefill-opt-20261127)。

## 输入与页描述

[`fresh_page_ranges`](../../../vllm_ascend/ops/pspkv_mixed.py) 根据 CPU 上的序列长度和累计 query 长度生成 `(source_start, count)`。例如长度 `[135, 256]` 对应 `(0,128)、(128,7)、(135,128)、(263,128)`。它复用 fresh-prompt 校验，拒绝 cached prefix 和 continuing prefill。

同一个 forward context 中，每个 metadata 对象只创建一次设备页描述，复用该 metadata 的层共享描述；物理位置由 `slot_mapping` 决定。描述必须完整划分 fresh 输入，物理页互不重叠，每页内的 slot 连续且从页内 offset 0 开始。直接写入 API 不用于追加已有上下文。

## 设备实现

[`mixed_prefill_write.h`](mixed_prefill_write.h) 中的 `DirectPrefill` 以完整源页分配 Vector core。每页校验源范围、物理 slot、连续性，再逐 head 校验 byte offset 和目标跨度。错误写入独立的页诊断，不修改对应的缓存 payload。

原始 K/V 可使用对齐的 token/head stride。DMA 直接把同一 head 的多行数据加载到 UB，减少逐 token 的 Scalar 调度。完整页调用 [`EvaluateMixedPage`](mixed_prefill_quant.h)，该函数同时被旧 `SealPages` 使用；scale、舍入、饱和、SSE、energy 和 NMSE 的计算顺序保持一致。

- FP16 策略：直接复制原始值。
- INT8 或 adaptive 完整页：计算独立 K/V channel scale，编码并检查精度。
- adaptive 不通过：重新加载原始 FP16 后写入。量化计算会复用 UB 原始缓冲，回退不能复制其中的整数转换临时值。
- 尾页：保留 FP16，后续 decode 填满时由原封页路径重新计算 scale。

payload 和 scale 的写入完成后才发布页格式及元数据。fresh 页允许复用上一个请求留下的已封页物理块。

有效 payload、格式、scale 和误差统计与旧路径逐项比较。INT8 页未使用的 FP16 保留空间不属于有效 payload，仍占据原 arena；该实现没有扩大 scheduler 可用容量。

## Python 接入

[`PspkvMixedAttentionImpl`](../../../vllm_ascend/attention/pspkv_mixed.py) 在 fresh prefill 中选择直接 writer，在 decode 中继续调用原 writer。`configure_mixed_attention` 为直接路径预分配 `[ceil(max_tokens/128)+max_batch, kv_heads, 8]` 的 INT32 页诊断空间。

页诊断独立于 decode 的 token 诊断，完整请求结束后仍可检查。benchmark 的 `audit` 会拒绝任何非零诊断。量化门限和 decode 的计算策略保持原配置。

benchmark 增加 `--prefill-writer legacy|direct`，结果记录实际选择；默认仍为 `legacy`。原生 FP16 控制保持原 backend 和原 writer。

## 验证

[`verify_pspkv_prefill_write.py`](../../../benchmarks/verify_pspkv_prefill_write.py) 在真实 NPU 上比较原 writer 与直接 writer，覆盖：

- INT32/INT64 slot、不同 head 数、带 stride 的输入及非连续物理页。
- 长度 1、127、128、135、多请求和零长度请求，及物理页重用。
- FP16、INT8、adaptive 和严格零门限；有效缓存字节、格式、scale、误差统计。
- 非法 slot、页内不连续映射、非法源范围与非法目标 offset。
- 直接 prefill 后继续追加并封页，以及 NaN/Inf 的 FP16 无损回退。

`--edges-only` 可独立复测最后两类生命周期与非有限输入检查。旧 Vector reader 和 Cube/Graph 验证继续保留。

## 运行

使用已有 Ascend 镜像和 uv 虚拟环境，通过原启动器在空闲卡运行。库输出使用独立文件名，旧库保留。

```bash
bash benchmarks/run_pspkv_mixed_cube.sh \
  --card 2 --run-dir /root/zhang/pspkv-prefill-opt-20261127 model \
  --library /assets/libpspkv-mixed-prefill.so \
  --engine cube_int8_pair_pv --kv-policy adaptive --cube-optimization deep \
  --prefill-writer direct --graph --input 32768 --batch 1 \
  --output-tokens 32 --rounds 5 --splits 5 --kv-bytes 8589934592 \
  --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
  --output /results/repro-direct-prefill.json
```

输出路径必须尚不存在。正式性能使用无 profiler 的完整请求；分项诊断入口为 [`profile_pspkv_mixed_prefill.py`](../../../benchmarks/profile_pspkv_mixed_prefill.py)，支持独立 event 计时、kernel trace 和计时之外的真实层 Q/K/V 保存。

## 交接核对：已完成的实验与下一步

服务器的 matrix、audit、tune、pfa 和 final 控制器均已退出，退出码为0。
`final` 在 PFA 准入失败时主动跳过最终三路复验；退出码0不代表候选精度通过。
最终原始记录已同步到本地，完整结论见 [最新报告](MIXED_PREFILL_REPORT_20261127.zh-CN.md)。

直接 writer 的收益已验证。B1/32K的约6%组合收益包含deep与split调优；
同库、同deep/split下，writer本身使完整请求降低约1.08%（B1）和1.49%（B8）。
它保留为显式选项，默认仍为legacy。

中心化PFA的完整请求降低约3.4%–3.6%，固定提示的生成一致；但平均NLL差绝对值为
0.000219454，高于预设0.000100，逐token平均绝对差为0.009449124，高于预设0.001000。
原生prefill配合直接writer的NLL与原生完全一致，差异位于PFA/中心化分支。
当前`prefill_engine`默认仍为native，`prompt_bnsd`为显式实验候选。

下一轮建议按以下顺序进行，继续保留当前库及本轮数据：

1. **减少decode中V scale的中转。** 当前AIV1从scale张量读取，再写入GM relay，AIV0随后读回。
   可让AIV0直接读取原始V scale；在已验证的页控制中传递scale索引，并检查页重用、封页和Graph replay。
   涉及`mixed_cube_dual.h`、`mixed_cube_stream.h`及`mixed_cube.asc`，不改变精度预算。
   这减少逻辑GM操作，实际HBM流量和最终收益需要测量。
2. **做同条件FP16/INT8消融。** 下一轮基线使用本轮库
   `82abc3e10ee0d9a5bcf001dd3506c779255331a206b12fbd5ea0835da1075d66`，
   保持direct writer、native prefill、相同split、输入输出及量化门限；
   比较四类batch/上下文、原生FP16 Graph、同版自制FP16和INT8，并保留逆序复测与输出检查。
3. **再接入完整多页attention。** 上一轮两页QK/PV布局原型尚不含在线softmax、编码、页表及混合格式。
   完整融合必须保留逐页K/V scale、精度回退、因果mask和尾页处理；不能直接外推乘积原型的提速比例。
4. **PFA精度作为独立分支排查。** 对同一真实层Q/K/V做原始K/FP16中心化K与FIA/PFA的四路消融，
   对抽样query位置增加FP32/FP64参考，再做逐层输出误差和多文本NLL；不通过放宽已有门限宣布准入。

交接时NPU2仅保留该轮worker的110MB空闲保活进程，没有实验子进程；NPU3空闲。
本次核对没有启动新的NPU实验或终止进程。

# FP16/INT8 混合页与原生 INT8 Cube QK/PV

本实现把原有逐层、逐页、逐 KV head 的 FP16/INT8 选择接入 Cube 与 ACL Graph，
增加有独立误差门限的原生 INT8 QK 和可选 INT8 PV。
它是可选实验路径，默认仍为旧 mixed Vector eager，不修改原生 FP16 backend。
实测和未完成部分见 [本轮报告](MIXED_CUBE_REPORT.zh-CN.md)。

## 存储与计算精度分别决策

1. **存储决策**沿用 `MixedPolicy`。完整 128-token 页分别计算 K/V 的逐 channel
   scale 和重建 NMSE，二者都通过门限才存 INT8；否则保留原始 FP16。
   每层、每页、每 KV head 独立选择。未封闭尾页保持 FP16。
2. **计算决策**由 `MixedComputePolicy` 管理。只有已经选择 INT8 的页才尝试 INT8 QK。
   当前 query 的额外量化也必须通过独立 NMSE 门限；整个 GQA 组都通过后才使用
   INT8 Mmad。拒绝时仍读取原来选择的 INT8 KV，但使用 FP16 QK。
3. **可选 PV 决策**对 softmax 后的当前 P tile 再做独立 NMSE 检查。
   通过时计算 INT8 P8×V8、INT32 累积，在结果 tile 上恢复 `sP[row]*sV[channel]`；
   未通过则走 FP16 PV。这项功能需显式选择 `cube_int8_pv`，默认关闭。

不能把 KV 门限放宽来掩盖 Q 的量化误差，也不能把开启某个开关等同于实际产生 INT8 页。
测试结果同时记录页面格式计数、INT8 QK tile 计数和 Q guard 拒绝计数。

设某页的 `K ≈ K8 * sK[channel]`。逐 channel 的 scale 不能移到 QK 之后
简单乘一个常数，因此计算为：

```text
Qscaled[d] = Q[d] * sK[d]
sQ = max_d(abs(Qscaled[d])) / 127
Q8 = round(Qscaled / sQ)
scores = Mmad_INT8(Q8, K8^T) * sQ / sqrt(D)
online_softmax(scores)
```

`Q8` 的重建误差在设备上判断，不在每层调用 `.item()`。
scores 必须在 softmax 之前恢复 scale。

## 双分量 Q/P：保留 KV 格式与误差门限

真实模型中，存储 NMSE 合格不代表 `Q * sK` 也适合单分量 INT8。
实测单分量 Q 在 32K 输入时约 99.6% 的候选 tile 未通过计算门限。
因此增加 `int8_components=2`，仅将小型 Q/P 编码为两个 INT8 分量；
K/V 仍各存一份 INT8，不增加 KV 分量，也不放宽 KV/Q/P 门限。

```text
sHi = max(maxabs(x) / 127, 1e-30)
hi = round(x / sHi)
lo = round((x / sHi - hi) * 128)
x_hat = (hi + lo / 128) * sHi
```

Q 使用 `x=Q*sK`，P 使用当前 online-softmax tile。
把 GQA 的高位行与残差行放进同一次固定 M=16 的 `Mmad`：
`[hi rows; lo rows] × K8/V8`，结果按 `sHi`、`sHi/128` 合并。
GQA≤8 时两组行放得下，不额外发起第二次 QK 或 PV Mmad。
这会增加 Q/P 编码和结果恢复的 Vector 工作量，不能视为免费提高精度。

相比动态残差 scale 的初稿，固定 `sLo=sHi/128` 消除了第二次 max/reduce/div。
Q/P 仍逐 tile 计算实际重建 NMSE。对于双分量且 P 门限≥1e-5 的配置，
利用保守误差界预先确定 PV 路由，省去第二次控制消息读取和相应 cache invalidation；
保留原来的跨核握手阶段，不声称已消除所有同步。
若实际 P NMSE 意外超标，设备设置错误并返回零，同时写入不会被后续 replay 清掉的
sticky 标志，离线审计使测试失败。更严格的 P 门限仍执行动态选择与 FP16 回退。

`cube_int8_pair` 启用双分量 QK、FP16 PV；`cube_int8_pair_pv` 启用双分量 QK/PV。
`cube_int8`、`cube_int8_pv` 保留单分量行为，所有路径均为显式选择。

## 实际数据流

```text
完整 FP16 页：K/V 从 GM 直接搬入 L1 -> FP16 Mmad
完整 INT8 页且 Q guard 通过：K8 从 GM 直接搬入 L1
    Q -> Vector 缩放/量化 -> 小型 Q8 bridge -> L1
    INT8 × INT8 -> INT32 Mmad -> Vector scale/online softmax
可选 INT8 PV 且 P guard 通过：V8 从 GM 直接搬入 L1
    P -> Vector 量化 -> 小型 P8 bridge -> L1
    INT8 P8×V8 -> INT32 -> Vector 乘 sP[row]*sV[channel]
其他 INT8 页：Vector 转换 V -> 有界 FP16 tile bridge -> FP16 PV
FP32 online 累积 -> split partial -> merge -> FP16 output
```

`cube_int8` 只启用 INT8 QK，PV 为 FP16；`cube_int8_pv` 允许 QK/PV 分别使用 INT8。
这不是强制全部 INT8 attention。历史 K/V 分别在通过 Q/P guard 时不再展开 FP16 tile；
Q、P、scores 和结果 tile 仍有有界 GM 交换。
没有在 GM 中展开整份 FP16 历史 KV。

INT8 V 的 L1→L0B 使用 `LoadDataWithTranspose`，以 32×32 字节块完成布局变换，
无需先把 V8 转成 FP16。参考 [CANN LoadDataWithTranspose 文档](https://www.hiascend.com/doc_center/source/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0239.html)。
PV 计算为 `result[row,d] = Mmad(P8,V8)[row,d] * sP[row] * sV[d]`，
随后再参与 online softmax 的 FP32 累积与归一化。

tile=128，恰好一页，避免把不同 page/channel scale 混在同一个矩阵乘法里。
并行任务为 `(sequence, KV head, split)`；同一 GQA 组共享 K/V tile。
支持 D=128、GQA group 1–8、split 1–32。

每层 scratch 为 2 MiB，包含固定核间工作区及独立 sticky 错误区。使用直接 `Mmad`，普通 scratch 参数不使用高阶 Matmul
的 `__kfc_workspace__` 标记；本轮 CANN 编译器会给该标记的指针加入 16 MiB 系统偏移。
回归测试使用有哨兵的有限 view，检查 capture/replay 后没有越界写入。

在 A2 上，`int32 -> half Cast` 使用 DEQSCALE 寄存器，KV writer 和 Q 量化都显式
`SetDeqScale(half(1))`，保证结果不依赖此前执行的算子。
参考 [CANN Cast 文档](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0073.html)。

## Graph 的接入边界

在 capture 前分配 workspace、诊断区和 live-length 缓冲，KV、scale、format、offset
及 captured input 均保留强引用。同一个 bucket 的地址发生变化会报错。
只有 decode-only bucket 支持 capture；prefill 使用原生无缓存 attention，然后运行 mixed writer。

captured writer 使用固定长度 slot 候选，设备判断 slot 是否为页最后一个 token；
因此 replay 时从 126 改到 127、再进入新页，不需要重新捕获或 CPU 判断页关闭事件。
padding slot=-1 对应长度被置零。测试检查实际请求期间没有 eager host decode 回退。

本轮使用 pinned vLLM/Ascend 0.20.2 的进程内初始化适配：原生 KV bind 完成后、Graph capture
之前显式配置 mixed layer。没有修改容器安装的 runner 文件；不是已注册的通用生产 backend。
目前未支持 prefix cache、chunked prefill、CP/KV transfer、滑窗、ALiBi、sinks、BF16 query。

## 文件

| 文件 | 用途 |
| --- | --- |
| `mixed_cube.asc` | 同库注册旧 mixed writer/Vector reader 与新 Cube op，调度、softmax、诊断 |
| `mixed_cube_worker.h` | L1/L0 布局、INT8/FP16 QK/PV、Cube/Vector 握手 |
| `mixed_cube_vector.h` | 带 NMSE guard 的 Q/P 量化和 V tile 转换 |
| `mixed_kv.asc` | 原有精度选择；补显式 DEQSCALE 初始化 |
| `vllm_ascend/ops/pspkv_mixed.py` | 计算策略、预分配 workspace、设备算子接口 |
| `vllm_ascend/attention/pspkv_mixed.py` | 显式配置 Cube 和 mixed serving Graph、输入生命周期 |
| `benchmarks/verify_pspkv_mixed_cube.py` | 独立 CPU 量化参考、FP64 attention、可变 replay、边界哨兵 |
| `benchmarks/bench_pspkv_mixed_cube.py` | 同一新 Cube 的存储/计算消融和原生 FIA 对照 |
| `benchmarks/bench_pspkv_mixed_cube_vllm.py` | 实际模型、Graph、TTFT/prefill/decode/total、格式和 Q guard 审计 |
| `benchmarks/run_pspkv_mixed_cube.sh` | Docker 编译及复现入口 |
| `benchmarks/summarize_pspkv_mixed_cube.py` | 从原始 JSON 打印对照表，检查 prompt、Graph、池大小一致 |

## 复现

服务器隔离目录为 `/root/zhang/pspkv-mixed-int8-cube-20261123`；源码在其 `source/`。
下面命令应在该源码目录运行。先选择一张空闲卡；脚本不会自动结束任何任务。

```bash
cd /root/zhang/pspkv-mixed-int8-cube-20261123/source
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 build
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 verify
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 verify --int8-pair
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 verify-legacy

# 明确标记的合成混合页 fixture；计时不包含 writer 和参考数据展开。
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 kernel \
  --synthetic-mixture --kv-heads 8 --group 2 --kv-nmse 1e-5 --q-nmse 1e-4 \
  --shapes 1x512,1x32768,1x131072,1x262144,16x512,16x32768

# 同一套新库再对照 INT8 QK+PV；多记录 P guard 命中和拒绝计数。
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 kernel \
  --synthetic-mixture --kv-heads 8 --group 2 --kv-nmse 1e-5 --q-nmse 1e-4 \
  --int8-pv --p-nmse 1e-4 --shapes 1x512,1x32768,16x512,16x32768

# 非人工构造的 Gaussian K/V，同时比较单分量和双分量 Q/P。
bash benchmarks/run_pspkv_mixed_cube.sh --card 2 kernel \
  --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 \
  --int8-pv --int8-pair --p-nmse 1e-4 --shapes 1x512,1x32768,16x512,16x32768

# 同一模型、同一卡、同样的 Graph 和 FP16 计算；逐条顺序运行。
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 model \
  --engine native --graph --input 512 --batch 1 --rounds 3 \
  --output /results/my-native.json
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 model \
  --engine cube_fp16 --kv-policy fp16 --graph --input 512 --batch 1 --rounds 3 \
  --output /results/my-same-cube-fp16.json
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 model \
  --engine cube_fp16 --kv-policy adaptive --kv-nmse 5e-5 --graph \
  --input 512 --batch 1 --rounds 3 --output /results/my-selected-fp16-qk.json
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 model \
  --engine cube_int8 --kv-policy adaptive --kv-nmse 5e-5 --q-nmse 1e-4 --graph \
  --input 512 --batch 1 --rounds 3 --output /results/my-selected-int8-qk.json
bash benchmarks/run_pspkv_mixed_cube.sh --card 3 model \
  --engine cube_int8_pv --kv-policy adaptive --kv-nmse 5e-5 --q-nmse 1e-4 --p-nmse 1e-4 --graph \
  --input 512 --batch 1 --rounds 3 --output /results/my-selected-int8-qk-pv.json

# 一键运行四类模型场景、所有计算消融，并在终端打印表格。
# 新目录保存新结果；不要在已有测试目录上覆盖构建。
bash benchmarks/run_pspkv_mixed_cube_matrix.sh --card 2 \
  --run-dir /root/zhang/pspkv-my-mixed-cube-run \
  --shapes 1x512,1x32768,8x512,8x32768 --rounds 3 --int8-pv --int8-pair
```

运行器 `--run-dir` 可切换结果目录。默认模型 `/models/Qwen3-1.7B`。
大 batch/长输入须增大 `--kv-bytes`，所有对照使用同样的池大小、prompt token 和输出长度。
模型 runner 将 `max_num_batched_tokens` 设到至少 `input*batch`，所有请求一起 fresh prefill，
避免旧预算把大 batch 拆成尚未支持的 mixed prefill/decode。B=8、32K 的本轮池为 32 GiB。
TTFT 为 CPU 可见首 token；prefill 指所有请求得到首 token 的 barrier，包含少量早期 decode，
decode 是该 barrier 后的剩余阶段。加载模型和审计不计入请求耗时。
多请求 TTFT 字段取最先返回的请求；所有请求的 TTFT 另存于 JSON。
各阶段分别取中位数，不保证中位数之间相加等于总耗时中位数。

## 容量与质量解释

在线 arena 按 FP16 上限预留，INT8 只减少有效 payload/读取量，不自动增加 scheduler 容量。
离线压紧 snapshot 与在线分配器是不同功能。本轮未新增在线容量管理。
合成 fixture 的通过比例不代表模型分布；模型必须报告实际 INT8 页面和 Q guard 命中比例。
KV/Q NMSE 是局部误差约束，仍需独立自由生成、任务准确率及长上下文质量评估。
双分量测试中的局部 NMSE 与短任务 token 相等也不能替代完整模型质量评测。

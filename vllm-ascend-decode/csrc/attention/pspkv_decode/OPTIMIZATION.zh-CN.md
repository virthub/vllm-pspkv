# 1.7B decode 开销定位与融合写入优化（2026-11-13）

本轮保持 FP16 模型、INT8 KV 参数、attention 数学和 split=8 不变，
只优化 decode 调度，以及量化后写入 KV 的新增开销。
未修改原生 FP16 kernel、模型 matmul、权重或 prefill 算法。

优化版在本轮统一 eager 的 512 输入 / 64 输出 / B=1 条件下，
平均完整请求 **2.62809 s**，比同轮较快的原生 FP16 控制组
**3.09982 s** 降低 **15.22%**。相对同轮原版自制 kernel
**3.22312 s** 降低 **18.46%**。
这是速度结果，1.7B 的原有 INT8 质量问题仍未解决。

## 1. 定位：不能将整个差距归因于 attention 没写好

Qwen3-1.7B / 910B3 / eager，单个 prefill 与 prefill+8 decode 两条
NPU Level1 trace 相减，再除以 8。profiling 在卡 1 单独运行，
请求时延对照在卡 4 运行；以下设备时长不与正常请求 wall time 混加。

| 每个 decode step，28 层合计 | 原版自制路径 | 融合写入路径 |
| --- | ---: | ---: |
| attention producer 设备时间 | 0.48204 ms | 0.48226 ms |
| split merge 设备时间 | 0.13802 ms | 0.14392 ms |
| attention 合计 | 0.62007 ms | 0.62618 ms |
| KV 量化+scatter 调用次数 | 308 | 28 |
| 新 QuantScatter 设备时间 | — | 0.09823 ms |
| 全部设备 computing 时间 | 5.05923 ms | 4.63186 ms |

原生 FP16 的 FIA attention 设备时间约 **0.63272 ms/step**。
与原版自制 attention 的 **0.62007 ms/step** 接近，不能据此说
完整请求变慢就是自制 attention 本身慢了 10%。

原写入每层分别执行 K/V 的 Mul、Add、Round、Clip、Cast，再 scatter，
每层 11 个 kernel × 28 层 = 308 次；融合后每层 1 次，共 28 次。
63 个 decode step 因此减少 **17,640 次**量化写入相关 kernel launch。

旧 trace 中 `(full-prefill)/8` 的 Stage 为 60.425 ms，computing 为
5.059 ms，Free 为 55.366 ms。大量间隙使减少小算子调用成为合理优化方向。
Free 包含 host 供给、运行时、调度和 profiling 影响，不能全部归因于
某一 Python 函数，也不能把这些带 profiling 的 Stage 当作正常实测时延。
融合后的同口径 Stage 为 58.469 ms；常规请求收益以第 3 节为准。

原始 CSV 在 [profile](results/opt-20261113/profile) 中。
本轮仍未用 Cube 改写 QK/PV，也没有以整页 FP16 GM 展开换取速度。

## 2. 具体修改

### 完整量化+分页写入融合

新增 `csrc/attention/pspkv_decode/paged_quant_write.asc`：

```text
读取当前 FP16 K/V + per-channel inverse_scale/offset + device slot_mapping
  -> UB 内 FP16 Mul -> FP16 Add -> nearest-even Round -> Clip -> INT8 Cast
  -> 直接写目标物理 KV page
```

一个 Ascend C kernel 完成原先的十个量化算子和一次 scatter，
不生成中间 INT8 K/V tensor，也不将中间乘法、加法等结果写回 GM。
支持 int32/int64 slot、按 token/head 并行、非连续源 tensor 的行 stride。
非法 slot 在设备侧跳过写入并设置状态，防止越界。

保留原 Torch C8 运算中的两个 FP16 舍入边界：
先将乘法结果舍入到 FP16，再将加偏移结果舍入到 FP16，最后进行整数舍入。
没有悄悄改为 FP32 量化计算，也没有改变 scale、offset 或 INT8 饱和范围。

### 精简 attention 调度

新增 `vllm_ascend/attention/pspkv_decode_opt.py`：

- 不再逐层逐 token 构造 `DecodeWorkspace` dataclass。
- 避免重复 Python geometry 校验和不必要的 tensor slice view。
- native C++ shape/dtype/device 校验仍然保留。
- 使用原来的完整 paged decode / merge 算子，保持 split=8。
- 仅在 eager DecodeOnly 使用融合写入；prefill 和其他状态走父类原路径。
- scales/workspace 仍在配置时准备，跨层共享元数据的逻辑保持原样。
- 通过实例继承显式启用和恢复，默认 backend 与已安装插件没有被替换。

## 3. 消融实测

同一卡 4；所有模式为 FP16 计算、512 输入、64 输出、B=1、block=128，
TP=1、eager、KV pool=512 MiB、关闭 prefix cache/chunked prefill。
每个模式预热两次，四轮实测；四个 INT8 模式在同一模型实例内轮换测试顺序。
原生 FP16 在前后各独立测四轮，并选较快的后置控制组作比较基准。
下表单位 ms，均为正常请求 wall time，不使用 profiler 时延。

| 模式 | prefill/TTFT | decode，63 步 | 完整请求 | 相对较快 FP16 控制组 |
| --- | ---: | ---: | ---: | ---: |
| 原生 FP16，前置 | 106.90 | 3180.46 | 3287.36 | -6.05% |
| 原生 FP16，后置 | 99.83 | 2999.99 | 3099.82 | 基准 |
| 原 C8/FIA | 107.27 | 3164.16 | 3271.43 | -5.54% |
| 原版自制 kernel | 102.10 | 3121.02 | 3223.12 | -3.98% |
| 仅精简 dispatch | 109.89 | 3011.77 | 3121.66 | -0.70% |
| 精简 dispatch + 融合写入 | 100.08 | 2528.01 | 2628.09 | **+15.22%** |

相对原版自制：完整请求降低 18.46%，decode 降低约 19.00%。
在精简 dispatch 基础上，增加融合写入使完整请求再降低约 15.81%。
仅 dispatch 的平均收益较小且存在波动，主要收益来自融合量化写入。
prefill 没有改算法，相关小幅波动不计作优化效果。

四个 fused_write 完整请求样本为 2.5692、2.5334、2.4817、2.9281 s，
原版自制为 3.1468、3.4329、3.2683、3.0445 s；每轮 fused_write 都更快。
前后原生控制组也存在波动，因此不能将之前四模型测试的 3.06945 s
和本轮任意单个请求混合计算“新增优化幅度”。

正常请求原始数据与标准差：
[comparison.json](results/opt-20261113/benchmark/comparison.json)，
[消融每轮 JSON](results/opt-20261113/benchmark/ablation/optimization.json)，
[前置 FP16](results/opt-20261113/benchmark/fp16-before/models.json)，
[后置 FP16](results/opt-20261113/benchmark/fp16-after/models.json)。

## 4. 正确性与限制

- 12 组真卡 writer 测试逐字节匹配原 FP16 Torch 量化公式：
  T=1/2/8、Hkv=2/8、连续/非连续输入、int32/int64 slot、非零 scale/offset、
  half-way rounding 和饱和边界，负 slot/越界 slot 不写缓存。
- 算子图捕获后更新设备 slot 再 replay，缓存与参考结果逐字节一致。
- 消融实测每轮 28×63=1764 次完整 attention 调用；融合组也有 1764 次 writer 调用。
- 所有实测 INT8 模式的完整生成 token 一致，写入状态和 attention 状态均正常。
- 编译成功，有 20 条 `cce_global attribute ignored` host cast 告警，保留原始构建记录。

验证数据：[write-final.json](results/opt-20261113/profile-fused/write-final.json)。

**1.7B 当前静态 scale=0.0625 的量化质量仍不合格，仍会重复 `0.0...`。**
本次刻意保持量化参数不变，验证的是优化没有进一步改变 C8 输出，
不是证明量化对原模型无损。后续需要独立的 per-channel 校准和质量评估。

本轮仅在 1.7B 上完成优化版端到端消融。不能把旧四模型表里的其他行
自动替换为优化版结果。当前正式 backend 仍显式 opt-in，未完成 serving graph
接入；上述收益适用于共同 eager 条件，不代表超过原生最快 graph 部署。
收益主要来自减少量化写入和调度开销，本例没有证明 KV 带宽压缩是主导因素。

## 5. 复现

服务器上已编译好独立 writer `.so`，原 attention `.so` 保留原样。

```bash
RUN_DIR=/root/zhang/pspkv-decode-opt-$(date +%Y%m%d-%H%M%S)
nohup bash /root/zhang/vllm-ascend-pspkv-decode/benchmarks/run_pspkv_decode_opt.sh \
  4 "$RUN_DIR" > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
```

这会测前置 FP16、四模式消融、后置 FP16，最后输出对照表。
结果存放于 `fp16-before/models.json`、`ablation/optimization.json`、
`fp16-after/models.json` 和 `comparison.md/csv/json`。

仅重新输出已完成结果表格，不需要 NPU：

```bash
bash /root/zhang/vllm-ascend-pspkv-decode/benchmarks/run_pspkv_decode.sh \
  --results /root/zhang/pspkv-decode-opt-20261113/benchmark opt-summary
```

需要重新构建时，在原 pinned 容器中用 uv 环境执行：

```bash
/workspace/pspkv-native-build/.venv/bin/python \
  /plugin/csrc/attention/pspkv_decode/build.py \
  --source paged_quant_write.asc /assets/libpspkv-write.so
```

其中 `/assets` 应挂载 `/root/zhang/pspkv-decode-opt-20261113/assets`。
旧的首版矩阵测试、TTFT dual 和 CP 测试入口仍保留。

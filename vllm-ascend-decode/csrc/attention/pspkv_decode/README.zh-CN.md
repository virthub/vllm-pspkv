# Ascend PSP-KV 完整分页 decode attention（首版）

910B3 上最新的长输出 A/B 使用 `group4_p_direct_publish`，覆盖 B1/B8、
32K 输入和 32/128/512 输出。Q/score 双缓冲、P 直发、Cube 活跃率及整模型结果见
[12 月 28 日实验报告](../../../../research/experiments/ascend-cube-overlap-20261228/README.zh-CN.md)。

这是 Ascend C 完整 attention 算子，包含分页读取、INT8 解码、QK、
online softmax、PV 和 split 合并。decode 算子内部不调用 FIA，
不在 GM 中展开历史 FP16 KV，也不保存完整 attention score/probability。
本文描述首版 Vector 路径。新增可选 Cube Mmad 与 ACL Graph 接入见
[Cube 与 Graph 实现和测试](CUBE_GRAPH.zh-CN.md)，实测结论见
[Cube 与 Graph 测试报告](CUBE_GRAPH_REPORT.zh-CN.md)。
逐页 FP16/INT8 选择与原生 INT8 Cube QK 的后续实现见
[混合页 Cube 说明](MIXED_CUBE.zh-CN.md) 和 [独立实测](MIXED_CUBE_REPORT.zh-CN.md)。
11月26日的误差证书、按页控制与L1预取优化见
[实现与复现](MIXED_OPT_20261126.zh-CN.md)和[优化前后完整对照](MIXED_OPT_REPORT_20261126.zh-CN.md)。
后续有效行搬运、softmax统计复用及按需残差的消融见
[本轮实现与复现](MIXED_ROWS_20261126.zh-CN.md)和[完整模型与设备分析](MIXED_ROWS_REPORT_20261126.zh-CN.md)。
11月27日新增跨页Cube/Vector交错流水及FP16 Q的L1驻留，见
[实现和开关](MIXED_STREAM_20261127.zh-CN.md)与[实测对照及剩余差距](MIXED_STREAM_REPORT_20261127.zh-CN.md)。
后续让第二个Vector核承担Q准备，并补测均衡split，见
[双Vector实现与复现](MIXED_DUAL_20261127.zh-CN.md)和[完整模型、算子及设备对照](MIXED_DUAL_REPORT_20261127.zh-CN.md)。
随后加入的AIV1深流水、逐阶段计时与两页矩阵布局原型，见
[实现与复现](MIXED_DEEP_20261127.zh-CN.md)和[含逆序复测的完整报告](MIXED_DEEP_REPORT_20261127.zh-CN.md)。
该阶段32K完整模型decode相对上一版改善约4%–5%；长输入INT8仍慢于同版FP16与原生FIA，当时两页原型尚未接入完整attention。
后续直接prefill writer与中心化PFA实验，见
[实现、交接状态与下一步](MIXED_PREFILL_20261127.zh-CN.md)和[完整数据及PFA准入结论](MIXED_PREFILL_REPORT_20261127.zh-CN.md)。
直接writer已通过验证；PFA未通过本轮NLL门限，保持显式实验选项。
后续移除decode的V scale relay并对照保留预取，见
[传输路径、校验与复现](MIXED_VSCALE_20261127.zh-CN.md)和
[四类场景及预取消融报告](MIXED_VSCALE_REPORT_20261127.zh-CN.md)。
直读减少逻辑GM请求，但部分长输入回退；预取收益较小，均保留为显式选项。
后续两页矩阵布局已接入完整attention，见
[group2实现与复现](MIXED_GROUP_20261127.zh-CN.md)和
[完整模型及设备对照](MIXED_GROUP_REPORT_20261127.zh-CN.md)。
11月28日进一步复用query relay并批量执行Q/P编码，见
[实现及实验选项](MIXED_GROUP_PIPE_20261128.zh-CN.md)和
[主矩阵、逆序复测及原生对照](MIXED_GROUP_PIPE_REPORT_20261128.zh-CN.md)。
该轮算子有小幅改善，完整请求收益未稳定复现，建议维持原有group2配置。
随后合并两页QK/PV的Fixpipe调用，见
[合并写回实现](MIXED_GROUP_FIX_20261128.zh-CN.md)和
[完整模型、逆序及概率回归报告](MIXED_GROUP_FIX_REPORT_20261128.zh-CN.md)。
在已测32K配置中，decode改善约5%–8%，total改善约1%–2%，两种运行顺序均复现。
长输入仍慢于原生FP16；新preset可用于已测长输入，短输入保留group2，全局默认不变。

11月29日增加四页decode producer与双V预取，见
[实现、容量约束与复现](MIXED_QUAD_20261129.zh-CN.md)和
[完整模型、逆序与质量回归](MIXED_QUAD_REPORT_20261129.zh-CN.md)。
32K主矩阵的decode耗时下降约9.5%–15.4%，total下降约2.0%–2.5%，仍慢于原生FP16。
四页仅作为已测长输入的显式选项；短输入及全局默认沿用原配置。

同日继续批量执行四页 QK/PV 恢复和保留页顺序的 softmax，见
[实现、对照实验与复现](MIXED_PBRIDGE_20261129.zh-CN.md)和
[完整模型、逆序及数值回归报告](MIXED_PBRIDGE_REPORT_20261129.zh-CN.md)。
固定原 split 后，32K 主矩阵的 decode 相对 `group4_prefetch` 减少约 8.6%–12.5%，
total 减少约 1.4%–1.8%；选中 `group4_command`，仍未超过原生 FP16。
紧凑 P bridge 和向量 certificate 未测出稳定额外收益，保留实验记录。

随后对照 INT8 独立 Q/P 缓冲、三级预取、V 转置读取与 QK 批量写回，见
[实现、适用配置及复现](MIXED_RING_20261129.zh-CN.md)和
[整模型、重复审计及负结果](MIXED_RING_REPORT_20261129.zh-CN.md)。
固定 split 的重复算子审计只测出小幅收益；单独加深预取未胜出。
整请求没有测出稳定收益，本轮保留为显式实验开关。
新 QK 交换限定 GQA=2，GQA=1 保留原写回。精度预算及全局默认保持原配置。

11月30日继续对照解析证书、四页 chunk 归约、共享 Q 原型和 GQA=2 特化，见
[实现与复现](MIXED_CODEC_20261130.zh-CN.md)和
[整模型、质量与传输分析](MIXED_CODEC_REPORT_20261130.zh-CN.md)。
精度与运算顺序保持的组合在两种顺序下使 decode 耗时减少约 1.1%–3.0%，
total 减少约 0.08%–0.62%，仍未超过原生 FP16。
较快的 chunk 归约未通过预设的单 token NLL 门限，共享 Q reader 没有测出净收益。
报告区分了本地 HBM/L2 读取、片上计算与跨机器 KV 迁移；本轮没有测量 PD 传输收益。
新配置保持显式启用，全局默认未变。

## 与 NVIDIA 实现的关系

`vllm-pspkv/csrc/attention/psp_kv/basic/paged_attention_basic.cu`
以及 Enhanced/BTKV 的 paged attention 都包含完整 attention。
Basic 中的 `psp_packed_dequant` 在 QK/PV 循环内读取压缩 KV，
同时更新 softmax 的最大值、分母和输出累积量。

本实现保留这个计算边界，并按 Ascend Vector 指令重写。
当前支持 INT8 per-head/channel scale，尚未迁移 NVIDIA 的
Basic/Enhanced/BTKV 位布局和逐页 FP8/FP4 精度表。
不能把这三个 NVIDIA 格式都标记为完成。

此前 Ascend 工程里有过自定义 attention 实验，不能概括为“从来只有反量化”。
但近期 INT8 主评测使用的是 vendor FIA antiquant；部分 native dispatch
入口又包含多个量化/反量化/计算 kernel。新算子让 decode 的完整注意力
计算归我们自己的实现管理。

## 数据路径

```text
分页 INT8/FP16 K/V -> UB tile -> Vector QK -> online softmax -> Vector PV
                                  |                        |
                                  +---- GQA 组内复用 -------+
      -> 小型 FP32 split 统计量/输出累积量 -> merge -> FP16 输出
```

- page size 为 64 的倍数，tile 为 64 token，D=128。
- 并行任务是 `(sequence, KV head, split)`，支持 GQA group 1–8。
- 同一 GQA 组共享 K/V tile，减少重复的 GM 读取和解码。
- `K=(K8-Koffset)*Kscale`：把逐 channel 的 Kscale 预乘到 Q；
  Koffset 对同一 query 是常数 softmax 平移，仅为 LSE 恢复其偏移。
- `V=(V8-Voffset)*Vscale`：在 softmax/PV 归一化后应用 Vscale/Voffset。
  避免为每个历史 KV 元素重复乘 scale。
- Q/P 不额外量化；softmax 和累积使用 FP32，最终输出 FP16。
- 两个设备 kernel：attention 生产 split 结果，再 merge。
  split 结果仍通过 GM 交换，尚未消除这部分通信。
- UB 约 102 KiB/生产者 core；没有为每层分配整份历史 FP16 缓存。

## 文件与接口

| 文件 | 作用 |
| --- | --- |
| `paged_decode.asc` | 两个 Ascend C kernel、边界校验、Torch/Meta 注册 |
| `build.py` | 使用 uv `.venv/bin/python` 编译独立 `.so` |
| `vllm_ascend/ops/pspkv_decode.py` | 加载库、分配 workspace、调用完整算子 |
| `vllm_ascend/attention/pspkv_decode.py` | 逐层显式启用/恢复 C8 decode |
| `benchmarks/bench_pspkv_decode.py` | FP64 对照、边界、图重放、微基准 |
| `benchmarks/bench_pspkv_decode_vllm.py` | vLLM 请求、调用次数、token 对照 |
| `benchmarks/run_pspkv_decode.sh` | 独立 Docker 运行器 |

直接算子的 Q/output 为 FP16 `[B,Hq,128]`，KV 为 contiguous
`[P,S,Hkv,128]`。INT8 的四份元数据为 FP32 `[Hkv,128]`。
`sequence_lengths` / `block_tables` 是同一设备上的 int32 tensor。
FP16 缓存路径忽略量化元数据，作为同一 attention 实现的对照。

`cache_layout="nd"` 是正常物理布局；`"nz32"` 是
`[P,Hkv,4,S,32]` 的物理存储按逻辑四维 shape 查看。
两者都经过真卡验证，不能凭 tensor 的 stride 推断物理布局。
旧 pinned 0.20.2 C8 writer 使用 ND；新版本存在 NZ32 writer，必须显式匹配。

`status[...,0]` 的 bit 1 表示长度非法，bit 2 表示有效页指针非法；
异常序列返回零和 `LSE=-inf`，避免越界。空长度是合法输入。
状态读回只用于验证，不放到逐层热路径中。

## vLLM 接入范围

先显式加载 `.so`，再在 worker 中对已加载好量化参数的 C8 layer 调用：

```python
load_decode_extension(library)
configure_pspkv_decode(
    layer, max_batch=16, page_size=128, splits=8, cache_layout="nd"
)
# 恢复同一 layer：disable_pspkv_decode(layer)
```

只替换该 layer 的 eager `DecodeOnly` 方法，不修改共享 backend class、
默认 selector、model runner 或模型权重。实验 backend 不会自动启用。
scale 在配置时转换一次；workspace 在配置时分配。
旧 metadata 的长度在 CPU 时，每次 forward 只上传一次，各层共享；
不会跨 forward 复用过期长度，也没有逐层 device-to-CPU 同步。

目前 prefill、chunked prefill、父类 serving ACL graph 分支保留原实现。
算子自身的图重放已验证，这不等同于完整 serving graph 已接入。
不支持 sliding window、ALiBi、CP、speculative decode、FP8/FP4 cache、
BF16 query、D 非 128 或 GQA group 超过 8。

测试用可选 `--activation-fixture` 是之前已有的未校准 C8 原型，
它在独立测试进程中为普通 checkpoint 提供静态 scale=0.0625。
这不是新增 backend 的生产启用方式，也不能作为模型质量合格的证据。
正式接入应使用真实 C8 quantization configuration 和校准参数。

## 复现

在服务器执行。旧 `ttft-dual-*` 测试入口不受影响。

```bash
cd /root/zhang/vllm-ascend-pspkv-decode
bash benchmarks/run_pspkv_decode.sh --card 1 build
bash benchmarks/run_pspkv_decode.sh --card 1 kernel --rounds 6 --iterations 30

# 使用原有研究 fixture 的 C8/FIA 与新 decode 对照
bash benchmarks/run_pspkv_decode.sh --card 1 \
  --activation-fixture /root/zhang/pspkv-decode-20261113/assets/pspkv_int8_patch.py \
  vllm --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 512 --output-tokens 64 --batch 1 --rounds 2

# 原生 FP16 vLLM，不加载 INT8 fixture
bash benchmarks/run_pspkv_decode.sh --card 1 \
  --results /root/zhang/pspkv-decode-20261113/baseline-results \
  vllm --precision fp16 \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B
```

运行器占用卡时会退出，不杀其他任务；只挂载指定卡。
建议从 `tmux` 运行，或用 `nohup` 包装上述命令，防止 SSH 中断影响等待和日志。
JSON 保存至 `--results`，日志为该目录的 `kernel.log` 或 `vllm.log`。

验证环境：910B3、CANN 9.0.0、torch/torch_npu 2.10.0、
`quay.io/ascend/vllm-ascend:v0.20.2rc1`。
本地独立分支基于 vllm-ascend `e8ae04b5c`，服务器验证 worktree
基于匹配旧运行环境的 `367b8e6`，仅同步本次新增文件。

结果及限制见 [REPORT.zh-CN.md](REPORT.zh-CN.md)。

后续现场测试：

- [四模型优化版对照](MODEL_BENCHMARK.zh-CN.md)：FP16、INT8/FIA、精简调度＋融合写入。
- [四模型首版归档](MODEL_BENCHMARK.original.zh-CN.md)：保留优化前的原始测量。
- [1.7B 融合写入优化](OPTIMIZATION.zh-CN.md)：profiling、消融、正确性与复现。

## FP16 / INT8 自适应混合页新实现

2026-11-13新增独立混合页协议、动态逐页/逐head/逐channel scale、尾页FP16和误差回退。
完整实现及限制见 [混合精度说明](MIXED_PRECISION.zh-CN.md)，
真卡结果见 [混合精度报告](MIXED_REPORT.zh-CN.md)。
该路径直接接原生FP16模型，不依赖旧固定scale C8 fixture；上述旧路径仍保留。

2026-11-26混合Cube路径的误差检查、写入head边界与对照有效性修正，见
[MIXED_FIX_20261126.zh-CN.md](MIXED_FIX_20261126.zh-CN.md)。

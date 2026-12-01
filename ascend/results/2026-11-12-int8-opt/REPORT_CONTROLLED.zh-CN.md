# INT8 KV：控制变量后的算法对照

## 结论

此前 51%/82% 混入了单侧 graph、不同 attention 后端及 DynamicCache/静态缓存的差异，只能算系统对照，不能作为量化算法独立加速的证据。
本次固定这些变量后，batch=1 的两组工作负载均未显示稳定的 INT8 端到端加速。KV 数据 payload 减半成立。

## 实验设计

| 项目 | 两侧共同设置 |
| --- | --- |
| 模型 | 同一 checkpoint、同一进程加载一次，权重 FP16 |
| 请求 | batch=1，同一输入 token，同一输出长度，greedy，不按 EOS 提前结束 |
| 后端 | 同一个官方 `npu_fused_infer_attention_score` API |
| 缓存 | 同一 `Int8Layer` 类、BNSD 静态布局、容量向上对齐 128 |
| Decode 写入 | 同一原生模板，FP16 copy 与 INT8 编码分支 |
| 公共模型计算 | projection、RoPE、MLP、参数和线程配置保持一致 |
| 执行 | 主对照两边 eager；单独消融两边 graph |
| 统计 | 每侧完整预热一次，正式四轮交替顺序，所有轮次均值与标准差 |
| 计时 | 同一模型边界；加载、分词及共同的计时前输入/mask/辅助 metadata 准备不计入 |
| 量化成本 | prompt 校准、编码、cache 分配/写入、decode 反量化均计入模型时间 |
| Graph 成本 | 两侧每请求捕获与准备均计入 decode/total，不从均值扣除 |

只允许 KV 数据类型、K 中心化及 K/V scale、必要的量化写入和 FIA antiquant 发生差异。INT8 prefill 编码融合保留，它属于被测算法实现；FP16 不需执行编码。
FIA 内部会按输入 dtype 选择内核，这属于量化路径的影响；没有宣称两侧内部指令完全一致。

FP16 列是用于隔离算法变量的同 FIA/缓存参考，不混入先前原生 SDPA + DynamicCache 的另一种系统实现。

## 主对照：两侧都关闭 graph

单位：秒。最后一列是 INT8 总耗时相对 FP16 的增加，正数代表 INT8 更慢。

| 模型 / 输入→输出 | FP16 总时间（均值 ± 标准差） | INT8 总时间（均值 ± 标准差） | INT8 耗时增加 |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B / 512→64 | 2.382553 ± 0.054382 | 2.392052 ± 0.063259 | +0.40% |
| Qwen3-0.6B / 16384→512 | 26.287949 ± 0.408711 | 26.506201 ± 0.116774 | +0.83% |

Eager 差异与单次测量波动同量级，不据此宣称精确的减速幅度；结论是没有稳定的独立加速证据。

## 消融：两侧同时启用 graph

| 模型 / 输入→输出 | FP16 总时间（均值 ± 标准差） | INT8 总时间（均值 ± 标准差） | INT8 耗时增加 |
| --- | ---: | ---: | ---: |
| Qwen2.5-7B / 512→64 | 1.197376 ± 0.007119 | 1.224506 ± 0.001396 | +2.27% |
| Qwen3-0.6B / 16384→512 | 4.293460 ± 0.008753 | 4.353620 ± 0.009708 | +1.40% |

这说明 graph 对 FP16 同样有很大收益；不能把它对 INT8 的收益单独归为压缩算法收益。

## TTFT / Prefill / Decode 细分

| 模型 | 执行 | 指标 | FP16（秒） | INT8（秒） |
| --- | --- | --- | ---: | ---: |
| Qwen2.5-7B / 512→64 | eager | ttft | 0.055255 | 0.058482 |
| Qwen2.5-7B / 512→64 | eager | prefill | 0.055028 | 0.058269 |
| Qwen2.5-7B / 512→64 | eager | decode | 2.327298 | 2.333570 |
| Qwen2.5-7B / 512→64 | eager | total | 2.382553 | 2.392052 |
| Qwen3-0.6B / 16384→512 | eager | ttft | 0.401526 | 0.413922 |
| Qwen3-0.6B / 16384→512 | eager | prefill | 0.401026 | 0.413424 |
| Qwen3-0.6B / 16384→512 | eager | decode | 25.886422 | 26.092279 |
| Qwen3-0.6B / 16384→512 | eager | total | 26.287949 | 26.506201 |
| Qwen2.5-7B / 512→64 | graph | ttft | 0.055888 | 0.058953 |
| Qwen2.5-7B / 512→64 | graph | prefill | 0.055664 | 0.058729 |
| Qwen2.5-7B / 512→64 | graph | decode | 1.141487 | 1.165553 |
| Qwen2.5-7B / 512→64 | graph | total | 1.197376 | 1.224506 |
| Qwen3-0.6B / 16384→512 | graph | ttft | 0.400612 | 0.414596 |
| Qwen3-0.6B / 16384→512 | graph | prefill | 0.400133 | 0.414125 |
| Qwen3-0.6B / 16384→512 | graph | decode | 3.892847 | 3.939024 |
| Qwen3-0.6B / 16384→512 | graph | total | 4.293460 | 4.353620 |

TTFT 包含首 token 选择和 CPU 返回；decode 为其余 token，total = TTFT + decode。

## 容量、质量与轮次

- Qwen2.5-7B / eager：四轮全部 64 个输出 token 与 FP16 相同。
  KV 数据 36700160 → 18350080 bytes；INT8 metadata 额外 229376 bytes。
  固定文本 NLL 1.61001567 → 1.61024623。
  每轮总耗时降低（负值为变慢）：-0.796%, -2.001%, -1.512%, +2.672%。
- Qwen3-0.6B / eager：四轮全部 512 个输出 token 与 FP16 相同。
  KV 数据 1937768448 → 968884224 bytes；INT8 metadata 额外 458752 bytes。
  固定文本 NLL 2.12578151 → 2.13007117。
  每轮总耗时降低（负值为变慢）：+0.160%, -3.489%, -0.051%, -0.020%。
- Qwen2.5-7B / graph：四轮全部 64 个输出 token 与 FP16 相同。
  KV 数据 36700160 → 18350080 bytes；INT8 metadata 额外 229376 bytes。
  固定文本 NLL 1.61001567 → 1.61024623。
  每轮总耗时降低（负值为变慢）：-1.230%, -2.596%, -2.732%, -2.517%。
- Qwen3-0.6B / graph：四轮全部 512 个输出 token 与 FP16 相同。
  KV 数据 1937768448 → 968884224 bytes；INT8 metadata 额外 458752 bytes。
  固定文本 NLL 2.12578151 → 2.13007117。
  每轮总耗时降低（负值为变慢）：-1.356%, -0.952%, -1.710%, -1.589%。

NLL 为独立 eager teacher-forcing 文本窗口评估，graph 的自由生成另逐 token 比较。不是完整任务集质量认证。
KV payload 是缓存张量字节，不等于整个进程显存；本报告不把容量减半说成系统显存或端到端时间减半。

## 复跑

```bash
PSPKV_INT8_CARD=4 \
bash /root/zhang/pspkv-int8-opt-20261112/source/run_controlled.sh
```

默认 Qwen2.5-7B、512/64、batch=1、四轮、两侧 eager。
长上下文追加 `--models /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B --input 16384 --outputs 512`。
对称 graph 追加 `--execution graph`；不能单侧启用。脚本检查卡空闲，不自动停止其他任务。

代码：`controlled_benchmark.py`、`controlled_protocol.py`、`run_controlled.sh`。
每条记录保存共同配置签名；若出现单侧 graph、容量变化、线程变化、精度错标、隐藏 graph 准备时间等情况，则拒绝结果。六项回归检查通过。

## 原始证据

- `controlled-raw/controlled-7b-512-eager-v1/`：完整 JSON、逐轮记录、对照 CSV 和日志。
- `controlled-raw/controlled-b1-16k-eager-v1/`：完整 JSON、逐轮记录、对照 CSV 和日志。
- `controlled-raw/controlled-7b-512-graph-v1/`：完整 JSON、逐轮记录、对照 CSV 和日志。
- `controlled-raw/controlled-b1-16k-graph-v1/`：完整 JSON、逐轮记录、对照 CSV 和日志。

相同工作负载的 eager/graph 均在同一物理卡测试：7B 在 NPU4，16K 在 NPU1。
`controlled-validation/` 保存协议检查和静态检查结果。旧数据不删除，仅修订其归因。

当前下一步应聚焦量化专属的 scale/编码/反量化成本，公共执行设置继续固定；不能再靠单侧 graph 来宣称算法提速。

本轮临时停止的四卡服务已按保存的配置和文件系统快照恢复，健康检查返回 HTTP 200；未自动重跑中断的研究请求。

# Batch=1：未改原生基线与 INT8 优化方案

**归因修订：本报告同时改变了 graph、attention 后端和缓存分配方式。**
51%/82% 是系统实现之间的差值，不能作为量化算法独立加速的证据。
新的算法对照以 [REPORT_CONTROLLED.zh-CN.md](REPORT_CONTROLLED.zh-CN.md) 为准。

这是对上一份 batch=8/16 报告的补充与基线修订。上一轮 FP16 也用了 graph；本报告原生列不使用我们的 graph、writer 或 attention 实现。

## 比较口径

- 原生 FP16：同一模型/权重，Transformers 自带 SDPA + DynamicCache。保留框架本来已有的算子实现，不关闭它自带的优化。
- INT8 普通执行：逐通道 K/V scale、官方 INT8 KV 融合 FIA、自定义 INT8 writer，eager 运行。
- INT8 优化执行：同一 INT8 算法，再用 decode graph；每个请求的 graph 预热、捕获均计入 decode/total。
- 同一模型各列输入 token 完全相同，batch=1，固定输出长度，不因 EOS 提前结束。各模式预热一次，正式三轮轮换顺序取均值。
- 模型加载、分词和计时前的输入/辅助 mask/metadata 准备不计入；模型 prefill 中的 KV 校准、转换、写入计入。
- 三列均为 FP16 模型；INT8 改的是 KV 存储。DynamicCache 按有效长度分配，INT8 静态容量按 128 对齐，实际分配不能简单断言正好减半。

## 完整模型结果

单位：秒。正的百分比表示总耗时降低。

| 模型 | 输入 / 输出 | 原生 FP16 | INT8 eager | INT8 graph | 优化方案总耗时降低 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 512 / 64 | 2.552876 | 2.650681 | 1.239092 | +51.46% |
| Qwen3-0.6B | 16384 / 512 | 24.375718 | 25.572911 | 4.385852 | +82.01% |

**加速归因：这里证明的是 INT8 优化方案相对未改原生的系统加速，不能把 51%/82% 全归为 INT8 压缩本身。**
不使用 graph 时，两组 INT8 eager 仍分别比原生慢约 3.83% 和 4.91%。单独量化带来的独立速度收益尚未证明。

## Qwen2.5-7B：512 输入 / 64 输出

| 指标 | 原生 FP16 | INT8 eager | INT8 graph |
| --- | ---: | ---: | ---: |
| TTFT | 0.056260 | 0.059464 | 0.059130 |
| prefill | 0.055966 | 0.059213 | 0.058891 |
| decode（含 graph 准备） | 2.496616 | 2.591217 | 1.179962 |
| 总推理 | 2.552876 | 2.650681 | 1.239092 |

INT8 graph 每轮总耗时降低：51.05%、50.62%、52.67%。
graph 准备平均 0.179393 s，已经包含在 decode 内。
三轮所有 64 个生成 token 与原生完全一致。
固定文本 NLL：1.61044903 → 1.61024623。
这只是该输入窗口的验证，不代表完整任务集和全部输入的质量认证。

原始数据：`batch1-raw/native-b1-7b-512-v1/`。

## Qwen3-0.6B：16384 输入 / 512 输出

| 指标 | 原生 FP16 | INT8 eager | INT8 graph |
| --- | ---: | ---: | ---: |
| TTFT | 0.363162 | 0.415122 | 0.414434 |
| prefill | 0.362676 | 0.414705 | 0.413951 |
| decode（含 graph 准备） | 24.012556 | 25.157789 | 3.971418 |
| 总推理 | 24.375718 | 25.572911 | 4.385852 |

INT8 graph 每轮总耗时降低：81.90%、82.15%、81.97%。
graph 准备平均 0.212166 s，已经包含在 decode 内。
三轮所有 512 个生成 token 与原生完全一致。
固定文本 NLL：2.12603947 → 2.13007117。
这只是该输入窗口的验证，不代表完整任务集和全部输入的质量认证。

原始数据：`batch1-raw/native-b1-16k-v1/`。

## 保留的质量失败案例

Qwen3-0.6B、512 输入 / 64 输出：原生 2.959159 s，INT8 graph 0.623810 s。
但是自由生成匹配率只有 65.625%，有生成分叉；不将这一例判为质量通过。
不能为了列出更多加速案例隐去该结果。记录见 `batch1-raw/native-b1-smoke-v1/`。

## 代码和复跑

新增 `ascend/int8_kv_opt/native_b1_benchmark.py`：原生列单独使用 SDPA/DynamicCache，不进入 `runtime.attention`。
新增 `run_batch1.sh`：默认 batch=1、16K/512、三列对照和质量检查。
报告器同时记录有效 KV 字节及真实分配，处理原生动态 cache 与 INT8 静态容量的差异；相关 6 项回归测试通过。
旧 `run_fast.sh`、CP、历史 TTFT 脚本和旧结果保留。

```bash
ROOT=/root/zhang/pspkv-int8-opt-20261112
RUN_DIR="$ROOT/batch1-$(date +%Y%m%d-%H%M%S)"
PSPKV_INT8_CARD=4 PSPKV_INT8_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run_batch1.sh" \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

7B 对照在命令中追加 `--models /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-7B --input 512 --outputs 64`。
脚本输出 TTFT/prefill/decode/total 表格、完整 JSON、CSV。建议使用空闲卡。

资源记录：0 卡初始化探针未完成，已终止；未在 0 卡执行模型测试。正式长输入用 NPU1，7B 短输入用 NPU4。
暂时停止的四卡服务已保存容器配置、启动参数和文件系统快照，测试后按快照恢复，
`/health` 返回 HTTP 200。不重跑中断的研究请求。

# INT8 KV 优化：完整模型对照（2026-11-12）

当前 batch=1 算法主对照见 [REPORT_CONTROLLED.zh-CN.md](REPORT_CONTROLLED.zh-CN.md)：
统一 attention、缓存和 graph 状态，只保留量化相关差异。下文历史多 batch 结果保留。

**基线说明修订：本报告两列均启用了 decode graph，FP16 列不是未改动的原生执行。**
按用户要求补充的 batch=1 原生基线对照见 [REPORT_BATCH1.zh-CN.md](REPORT_BATCH1.zh-CN.md)。
历史结果保留，不能用它替代新的“原生保持不变”对照。

Qwen3-0.6B，FP16 模型，Ascend 910B3。16,384 输入、每条输出 512 token，固定静态 batch。
主结论：两组四轮配对测试，INT8 KV 的完整推理均更快；收益有明确的工作负载范围。

## 正式结果

单位：秒。每种模式完整预热一次，正式四轮交替顺序，取全部轮次均值。
FP16 和 INT8 均使用同样的 decode graph；graph 准备时间计入 decode/total。
加载模型、输入分词、输入与 dense causal mask 准备不计入；KV 校准、转换、写入计入。

| batch | 指标 | FP16 KV | INT8 KV | 耗时降低 |
| --- | --- | ---: | ---: | ---: |
| 8 | TTFT | 3.669438 | 3.881517 | -5.78% |
| 8 | prefill | 3.668880 | 3.880970 | -5.78% |
| 8 | decode（含 graph 准备） | 10.274014 | 9.550961 | +7.04% |
| 8 | 完整推理 | 13.943452 | 13.432478 | +3.66% |

batch=8：每轮总耗时降低分别为 3.660%、3.749%、3.531%、3.719%。
总时间标准差：FP16 0.005231 s，INT8 0.017346 s。
KV payload：14.43750 → 7.21875 GiB；INT8 元数据额外 458752 bytes。
固定续写文本 NLL：2.12586340 → 2.12721802；
四轮、每条 512 token 全部一致，输出重复 4-gram 比例均为 5.108%。

| batch | 指标 | FP16 KV | INT8 KV | 耗时降低 |
| --- | --- | ---: | ---: | ---: |
| 16 | TTFT | 7.497759 | 7.928877 | -5.75% |
| 16 | prefill | 7.497066 | 7.928223 | -5.75% |
| 16 | decode（含 graph 准备） | 15.808727 | 14.916545 | +5.64% |
| 16 | 完整推理 | 23.306486 | 22.845422 | +1.98% |

batch=16：每轮总耗时降低分别为 1.715%、2.123%、1.889%、2.185%。
总时间标准差：FP16 0.015276 s，INT8 0.036869 s。
KV payload：28.87500 → 14.43750 GiB；INT8 元数据额外 458752 bytes。
固定续写文本 NLL：2.12581556 → 2.12760290；
四轮、每条 512 token 全部一致，输出重复 4-gram 比例均为 5.108%。

## 为什么这次有净收益

1. Prefill：编码、饱和、舍入、cache 写入合并成原生 Vector kernel。64-token × 128-dim tile；连续划分各核任务，使同一 head 的 scale/center 在 UB 中跨 tile 复用。
   单层量化写入微基准从 25.364 → 4.703 ms，降低约 81.5%；逐字节一致，尾块和未写位置哨兵通过。此数字不含 scale 校准。
2. 主 decode 路径保留官方 INT8 KV antiquant FIA；实验代码不展开整段历史 KV 为 FP16 临时页。不能仅据接口就断言官方内核完全在片上或全 INT8 Cube。
3. FP16/INT8 均使用固定形状 decode graph，避免逐算子 CPU 提交掩盖读端差异。GPU position 控制 scatter、RoPE、mask 和输出；每步位置递增，屏蔽未写槽位。
   graph 捕获、三步准备、末尾 buffer 初始化均计入 decode/total；不是把准备时间删掉后计算收益。

实际收益来自 decode 节省大于 prefill 新增成本：batch=8 约省 0.723 s decode、增加 0.212 s TTFT，净省 0.511 s；
batch=16 约省 0.892 s decode、增加 0.431 s TTFT，净省 0.461 s。TTFT 尚未加速。

## 通过验证但未进入主路径的候选

- INT8 Cube 的 Q 准备、softmax/P 编码、输出恢复融合成三个 Vector kernel，再合成一个 C++ 调用入口；固定 2048 元素 UB tile，复用请求工作区。
  reader-only 微基准部分形状从约 0.85 降至 0.24 ms。但额外 Q/P INT8 量化导致长生成分叉，完整模型未获得可接受的净收益，因此未放入正式快路径。
- `int8_folded` 把 K channel scale 移到 Q、V scale 移到输出，Q/P 不做 INT8 量化。与官方 channel FIA 的随机张量相对 RMSE 约 0.00042，但新增两个小 kernel 后未优于已有 FIA。
- per-head/per-token 官方 scale mode 探针：16K/batch=16，channel 约 0.703 ms、per-head 0.704 ms、per-token/head 0.779 ms，未进入主路径。
- 异步 prefill 的 batch=16 测试曾 OOM；调整分配器后仍有明显波动，INT8 均值也慢于 FP16。最终主结果关闭该选项，使用普通分配器。

## 质量与证据范围

- batch=16 主测试，FP16 和 INT8 的每轮 512-token 输出还分别与其 eager 对照逐个一致；动态 writer 的图重放已验证 slot 1/32/127。
- batch=8 主测试，FP16/INT8 四轮所有 token 一致。固定文本 NLL 用独立 eager teacher forcing 计算；不是完整语料 PPL。
- INT8 scale 固定自 prompt；新增 token 超范围会饱和。未做漂移重标定；未完成多语料、不同任务和在线连续批处理质量认证。
- 所有 batch 请求复制同一输入。当前是 HF 静态批次，不是 vLLM 分页调度服务；未证明所有模型、所有短输入都提速。
- 原来的 32K/batch=8 eager 对照仍慢约 1.37%，且自由生成分叉；不能把本轮配置的结论外推过去。

## 运行与原始记录

入口：`ascend/int8_kv_opt/run_fast.sh`；说明：`ascend/int8_kv_opt/README.zh-CN.md`。
服务器：`/root/zhang/pspkv-int8-opt-20261112/source/run_fast.sh`，可追加 `--batch 16`。
每次新建结果目录，自动输出 prefill/TTFT/decode/total 表格、JSON、CSV；用 nohup 保持断线运行。

- `raw/graph-b8-16k-v1/`：NPU 1，四轮主对照、NLL、HTML 表格。
- `raw/graph-b16-16k-v1/`：NPU 4，四轮主对照、NLL、HTML 表格。
- `raw/source-graph-v1.tar.gz`：正式图实验源码快照。
- `raw/graph-v1-libraries.sha256`：正式图实验的 graph writer/prefill64 库哈希；其余源码/库哈希在各 run 的 `source.sha256`。
- `raw/verify-*`、`raw/micro-*`、`raw/profile-*`：数值、动态位置、写入、reader 微基准和诊断。
- `raw/model-*`、`raw/control-*`：包含负结果和 OOM 的消融对照。

镜像：`quay.io/ascend/vllm-ascend:v0.20.2rc1`；torch/torch_npu 2.10.0、CANN 9.0.0、Transformers 5.5.3。
原有 `ascend/int8_kv`、CP、历史 TTFT 入口不修改。本次结果不能直接与 NVIDIA FA2/vLLM 的绝对耗时比较。

验证：所有新增 Python/shell 的 pre-commit 检查通过；原报告校验测试 4 项通过；
新增报告的完整性、缺轮次、形状变更、阶段计时一致性检查通过。数值与 graph 验证见原始 JSON。

资源处理：按此前授权停止了一个四卡任务。其控制器随后清理了服务和客户端容器；
已按原模型/四卡配置恢复服务，`/health` 返回 HTTP 200。未自动重跑中断的研究请求。

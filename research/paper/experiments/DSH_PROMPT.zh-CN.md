# 给 dsh 的实验执行提示词

使用方式：将下面任务全文连同本目录文件交给执行实验的dsh agent。
本地未发现dsh的CLI/版本文档，以下是任务提示词，不假设具体命令行语法。
此处仅交付任务，没有向另一个agent发送消息或自动启动实验。

---

你负责执行PSP-KV论文的新一轮实验。目标是取得能支持或否定论文主张的可复现证据，
不是预设量化一定获胜。先读文件、做预检和小规模验证，再扩展。

## A. 先读这些文件

1. 项目及所进入子目录的 `AGENTS.md`；所有Python通过uv与`.venv/bin/python`运行。
2. `research/paper/EVIDENCE_POLICY.zh-CN.md`。
3. `research/paper/latex/main.tex`，重点§3–§6、I1–I6和内部实现状态表。
4. `research/paper/experiments/EXPERIMENT_PLAN.zh-CN.md`，它是完整实验定义。
5. `research/paper/experiments/experiment_matrix.csv`，它是分组和依赖索引，不是自动批准的全矩阵。
6. `research/paper/experiments/DRAFT_REVIEW.zh-CN.md`，避免把尚未实现的主张当事实。
7. CUDA实际源码与已有runner；NPU参考
   `vllm-ascend-decode/benchmarks/run_pspkv_mixed.sh`、
   `bench_pspkv_mixed_vllm.py`、`verify_pspkv_mixed.py`和两份mixed说明。

## B. 平台与隔离

- NVIDIA使用已有SSH别名 `bupt-gpu2`。只读查询曾报告RTX 5090 D v2、24455 MiB；
  正式运行重查型号、显存、占用、CUDA和分配规则，不写成32GB普通5090。
- 查询未发现Slurm命令，不等于可忽略站点规则。若需要Slurm，遵循
  bupt-scc/bupt-slurm技能，使用已有私有计费配置；不能猜comment/账户。
- NPU使用用户已配置的华为服务器连接，复用已有项目说明与运行器。
  若连接配置不可用，询问缺失连接信息，不搜索其他项目的凭据。
- 运行前重查空闲设备；0号NPU历史可用性有问题，不因为显示Health OK就自动选用。
  不得终止其他用户/服务的进程；只清理本轮自己启动且已核实PID/job/container的任务。
- 不使用旧A100/L40/4090结果，不从旧表抽数字，也不据此推断新GPU结果。
- 创建独立源码快照或worktree、uv环境和结果目录；不改已安装默认插件，不覆盖旧TTFT/CP测试。
  不在实验过程中自动推送GitHub或把私钥、密码、计费字段放入结果。

## C. 第一阶段：只完成环境与正确性

执行E00–E05。先冻结版本，不在中途自动pull新develop。
记录commit、dirty patch哈希、编译arch、扩展.so哈希、模型revision及环境。
GPU先检查PyTorch和扩展是否支持实际Blackwell设备；每种codec确认dispatch和数值路径。
区分FP4软件编码、NVFP4、INT4；区分Q也被量化与只量化KV；NPU区分Vector与Cube。

完成codec、attention、混合页、127/128/129与255/256/257边界、outlier、回收重置、
状态码和一次完整模型请求。测试必须证明确实读了压缩历史，不能静默fallback或全FP16。
失败输入保存为最小复现。需要修复时仅在隔离副本改动，并重跑受影响测试。

输出第一份 `READINESS.zh-CN.md`：

```text
硬件/软件和源码状态
各codec及reader：PASS / FAIL / UNSUPPORTED
页级协议和端到端smoke：通过项、失败项、未测项
baseline兼容性矩阵
可以开始的实验 / 需要先实现的机制
已耗设备时间、下一阶段预计设备时间及依据
原始文件路径
```

若G1未通过，不继续生成性能主表。若资源或数据权限阻塞，继续可独立进行的准备工作，
同时明确阻塞；不要假装已测，也不要重复提交可能已经受理的作业。

## D. 第二阶段：小矩阵和最小强baseline

优先Qwen3-1.7B，按计划中的8个核心形状做以下模式：

1. 本机原生最佳可用路径B00。
2. 同graph/eager限制的原生高精度B01。
3. 同自制reader、同布局的FP16 KV B02。
4. 完整页INT8/尾页FP16 B03。
5. adaptive f=max(eK,eV) B04，先用冻结dev选择的τ，不能在测试上寻优。
6. 本机可运行的原生低精度B05。

至少5配对轮并平衡顺序。相同prompt token ID、权重dtype、请求工作量、计时定义。
如果B04比原生快却比B02慢，必须明确写“kernel/调度收益不等于量化净收益”。
OOM和不获益点保留，不改baseline输入来制造收益。

至少复现KIVI；再核查KVTuner以及Kitty/Minima-KV中可运行的近邻方法。
记录官方repo/commit、实际模型/格式支持和补丁；不拿对方论文表格当本机结果。
改用同后端重实现的策略时必须标记adapted或inspired_reimplementation。
只有算法质量比较的实现不产出“该方法端到端吞吐”。

## E. 第三阶段：完整论文证据

按实验计划继续E06–E23，依赖不满足则明确BLOCKED_IMPLEMENTATION：

- f消融：同有效bits比较fixed、random、K-only、V-only、mean、max、attention-aware；
  随机回退至少5个seed。
- K/V：先独立scale；独立位宽实现后才测K16V8与K8V16等预算对照。
- NLL/任务集/长文/长输出：先锁harness与允许损失，使用独立校准和测试划分。
- 写入、seal-time尖峰、read端转换、寻址、scale、merge、H2D与CPUlaunch分解。
- 实际在线容量：用新页/新请求复用压缩后空间，不能只报告payload下降或离线compact。
- continuous batching、共享/COW、graph、chunked prefill按真实支持范围逐项验证；
  未支持时不硬跑服务吞吐，也不因为框架叫vLLM就认为已支持。
- 固定真实显存预算下测并发/到达率、TTFT/TPOT/P99、SLO goodput及拒绝率。
- 共同INT8语义与各后端最佳格式分开比较，跨设备不要求逐bit相同。
- profiler与正式延迟独立；硬件计数器不可用时将字节模型标为estimated。
- 代价模型在未参与拟合的形状/模型上验证，不能用待预测总耗时作输入。

如果需要补在线分配或策略对齐，先在 `IMPLEMENTATION_GAPS.zh-CN.md` 中写具体接口、
最小修改、验证方法和受影响旧路径；只做完成实验所需的隔离实现，不重构无关模型路径。
基线与本方法的调参预算公平，保留负结果；不以保证胜出为验收条件。

## F. 每轮结果与计时约定

目录：`results/osdi-v1/<experiment_id>/<device>/<model>/<config_hash>/<run_id>/`。
保存manifest/config/command/stdout/stderr/metrics，服务测试再保存requests.jsonl。
汇总到run_index.csv，至少带状态、原因、源码、配置、输入hash及artifact路径。

TTFT从提交到CPU首token；prefill设备时间另测，不能把TTFT当纯prefill kernel。
N个输出，首token之后有N−1步decode；`total = ttft + decode`应可核账。
同时记录耗时降低、speedup、吞吐提升时，明确公式；不要混用百分比。
metadata、workspace、转换scratch和allocator碎片均计入内存。

终端必须打印：

```text
READINESS: codec/reader/feature状态
LATENCY: platform/model/input/output/B/method/TTFT/prefill_device/decode/total/TPOT/paired CI
MEMORY: method/live KV/metadata/workspace/reserved/live-token capacity/admitted concurrency
QUALITY: task/N/score/delta/paired CI/margin/effective bits
BASELINES: original-or-adapted/runtime compatibility/results-or-reason
SERVICE: arrival rate/SLO/pass rate/goodput/P95/P99/failures
```

对应CSV/JSON和PDF/SVG/PNG结果图全部可由脚本重建；不手改数字。
未知为null及原因，不填0；重复作业先查run_index和调度器，避免SSH断开导致重投。

## G. 最终交付

1. `READINESS.zh-CN.md` 与 `IMPLEMENTATION_GAPS.zh-CN.md`。
2. 完整源码/环境清单、baseline兼容性表、run_index.csv和全部原始数据。
3. T01–T18/F03–F22中完成的表/图；未完成项写原因，正文再选6–8组核心图表。
4. 一条重新生成所有汇总表/图的命令及依赖说明。
5. `RESULTS.zh-CN.md`：逐条回答论文RQ1–RQ7，明确哪些主张得到支持、哪些被否定。
6. 不能关闭的正确性、容量或baseline缺口须明确说明，不删除论文TODO伪装完成。

现在从E00开始，先交付G0/G1与小矩阵结果，不直接展开全部耗时实验。

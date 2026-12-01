# CP=1 对照与 CP=2 复测（Ascend 910B3，2026-11-06）

本目录补齐 `ascend/results/2026-11-05-cp-profile/REPORT.zh-CN.md` 缺失的 CP=1 对照，并在同一天用同一套入口复测 CP=2，用于直接量化"CP 的净收益"与"通信代价"。四个 run 全部串行执行、全部成功，没有失败或重试。

一句话结论：**prefill 端 CP=2 相对 CP=1 实测加速 2.05–2.41×（FP32 KV 模式 2.05–2.15×），近似甚至优于"工作减半"的 2× 理想值；decode 端因线性层在各 rank 复制执行、每层还要做统计量 all-gather+merge，CP=2 每步反而慢 12.7%–26.3%。** 在本轮形状下（输出 32/16 token）prefill 收益远大于 decode 损失，整请求 CP=2 快 13.8%–25.3%；若输出更长，CP 会被 decode 开销吃光（临界点约 76/109 与 50/60 个输出 token，见 §3.5）。

计时口径：**所有 ttft/prefill/decode/total 都是请求时间，不含模型加载、HCCL 初始化和 warmup**（`rank-*.json` 的 `timing_scope` 明示；冷启动墙钟另列于 §6）。每轮取"该轮 total 最慢的 rank"，再对两轮取均值，与 `summarize.py` 的汇总规则一致，且本轮 8 个 run×mode 全部复算吻合（`metrics.json` 的 `summary_matches` 均为 true）。

---

## 1. 方法与运行环境

| 项目 | 内容 |
| --- | --- |
| 主机 | worker03，8× Ascend 910B3；驱动 `ascendhal_version=7.35.23`；卡 4↔7 HCCS 健康（`hccs health status: OK`，lane speed 224，error/retry=0） |
| 容器镜像 | `quay.io/ascend/vllm-ascend:v0.20.2rc1`（image id `sha256:27d11464…5b7733`） |
| 实验根目录 | `/root/zhang/pspkv-cp-profile-20261105`（只读使用，未改动；`source/*` 的 sha256 与本地 `ascend/context_parallel_profile/*` 逐一相同） |
| 模型缓存 | `/root/vllm-ascend-smoke-cache`（经 run.sh 默认挂载到容器 `/root/.cache`） |
| 模型 | 0.6B：`Qwen3-0___6B`；4B：`Qwen3-4B-Instruct-2507` |
| 物理卡 | 只使用空闲卡 4、7；CP=2 用 4,7，CP=1 用 4（`CP_SIZE` 由卡数自动=1） |
| 形状 | 0.6B：input 2048 / outputs 32 / batch 8 / rounds 2 / warmup-input 2048；4B：input 1024 / outputs 16 / batch 8 / rounds 2 / warmup-input 1024；flags `--fused-cast --fused-writer`；modes 默认 `fp32,fp16` |
| 精度 | 计算恒为严格 FP32、`allow_hf32=False`；两个 "KV 模式" 只改变 KV 的存储/ring 传输精度（FP32 KV vs FP16 KV），每轮反转精度顺序（round0: fp32→fp16，round1: fp16→fp32） |
| 测量脚本 | 远程 `source/run.sh`（只读，sha256 `b62bc692…4b4e0`，与本地一致）；未改源码；每个 run 全新 `PSPKV_CP_RESULTS` 目录 |

CP=1 对照的代码路径说明（重要）：world=1 时，prefill 的 KV ring 循环只走本卡一跳、不调用 `batch_isend_irecv`；decode 在 `experiment.py:240` 处 world==1 早退，不做统计量 all-gather 与全局 merge。因此 CP=1 是"同一份代码、无通信的完整请求"，而 CP=2 是"同代码、双卡上下文分片"，两者差异就是本实验要测的部署选项差异，而非不同 kernel 的对比。`rank-0.json` 可佐证：CP=1 四组 case 的 `kv_sent_bytes=0`、`kv_received_bytes=0`、`collective_tensor_bytes=0`。

---

## 2. 核心结果：四个 run 的延迟与 CP=2/CP=1 倍数

单位秒，两轮均值（每轮先取 total 最慢 rank）。`CP2/CP1` <1 表示 CP=2 更快。仅 FP32 KV 两栏的数值计算完全相同（无精度变化）；FP16 KV 两栏只改变 KV 存储/传输精度。

### 0.6B：input 2048 / outputs 32 / batch 8（31 个 decode step）

| 指标 | CP=1 FP32 KV | CP=2 FP32 KV | CP2/CP1 | Δ% | CP=1 FP16 KV | CP=2 FP16 KV | CP2/CP1 | Δ% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ttft_seconds | 1.092683 | 0.509733 | 0.4665 | -53.35% | 1.093460 | 0.454495 | 0.4156 | -58.44% |
| prefill_seconds | 1.092156 | 0.508164 | 0.4653 | -53.47% | 1.092852 | 0.453213 | 0.4147 | -58.53% |
| decode_seconds | 1.398846 | 1.638749 | 1.1715 | +17.15% | 1.436115 | 1.619132 | 1.1274 | +12.74% |
| total_seconds | 2.491528 | 2.148481 | 0.8623 | -13.77% | 2.529575 | 2.073627 | 0.8198 | -18.02% |
| **prefill 加速比** | — | — | **2.149×** | | — | — | **2.411×** | |

### 4B：input 1024 / outputs 16 / batch 8（15 个 decode step）

| 指标 | CP=1 FP32 KV | CP=2 FP32 KV | CP2/CP1 | Δ% | CP=1 FP16 KV | CP=2 FP16 KV | CP2/CP1 | Δ% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ttft_seconds | 1.508456 | 0.736595 | 0.4883 | -51.17% | 1.509023 | 0.700543 | 0.4642 | -53.58% |
| prefill_seconds | 1.507537 | 0.733664 | 0.4867 | -51.33% | 1.508485 | 0.698931 | 0.4633 | -53.67% |
| decode_seconds | 0.893666 | 1.128646 | 1.2629 | +26.29% | 0.879504 | 1.084433 | 1.2330 | +23.30% |
| total_seconds | 2.402122 | 1.865241 | 0.7765 | -22.35% | 2.388526 | 1.784976 | 0.7473 | -25.27% |
| **prefill 加速比** | — | — | **2.055×** | | — | — | **2.158×** | |

每轮/每 rank 的原始值（8 个 run×mode、2 轮 × 1–2 rank）全部保留在 `metrics.json` 的 `measured.*.per_rank_rounds`，本表是按其规则汇总；单轮原始值也可直接从各 run 的 `rank-*.json` → `cases[]` 读取（字段 `ttft_seconds` / `prefill_seconds` / `decode_seconds` / `total_seconds` / `round` / `rank`）。下表的"每轮最慢 rank"用于抽查汇总规则：

| run / mode | 每轮最慢 rank 的 prefill / decode / total (s) |
| --- | --- |
| 06b-cp1 fp32 | r0 rank0: 1.092079 / 1.332308 / 2.424887；r1 rank0: 1.092232 / 1.465384 / 2.558169 |
| 06b-cp1 fp16 | r0 rank0: 1.092916 / 1.410551 / 2.504158；r1 rank0: 1.092788 / 1.461679 / 2.554992 |
| 06b-cp2 fp32 | r0 rank1: 0.508061 / 1.685025 / 2.194774；r1 rank1: 0.508267 / 1.592472 / 2.102189 |
| 06b-cp2 fp16 | r0 rank0: 0.453384 / 1.616514 / 2.071168；r1 rank1: 0.453042 / 1.621750 / 2.076085 |
| 4b-cp1 fp32 | r0 rank0: 1.507602 / 0.907835 / 2.416023；r1 rank0: 1.507471 / 0.879497 / 2.388221 |
| 4b-cp1 fp16 | r0 rank0: 1.508468 / 0.856791 / 2.365787；r1 rank0: 1.508501 / 0.902217 / 2.411266 |
| 4b-cp2 fp32 | r0 rank1: 0.733778 / 1.219107 / 1.956875；r1 rank1: 0.733550 / 1.038185 / 1.773607 |
| 4b-cp2 fp16 | r0 rank0: 0.698883 / 1.092738 / 1.793172；r1 rank0: 0.698979 / 1.076127 / 1.776779 |

---

## 3. 派生量

### 3.1 Prefill 通信暴露 = T_cp2_prefill − T_cp1_prefill/2

假设：CP 下每个 rank 只处理一半 query，线性层每卡计算量随 query 数减半；attention 的 FLOPs 也按 query 分半（每个 rank 用自己的 1024/512 条 query 对完整上下文做 attention，KV 由 ring 补齐），因此"线性层减半"的同一理想化也覆盖 attention。该式衡量"相对线性减半理想值的净增时间"，包含 ring KV 传输、等待、以及所有其他偏离理想的因素。

| 模型 | KV 模式 | T_cp1_prefill (s) | T_cp1/2 (s) | T_cp2_prefill (s) | 暴露 ms | 占 CP=1 prefill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B | FP32 KV | 1.092156 | 0.546078 | 0.508164 | **-37.914** | -3.47% |
| 0.6B | FP16 KV | 1.092852 | 0.546426 | 0.453213 | **-93.213** | -8.53% |
| 4B | FP32 KV | 1.507537 | 0.753769 | 0.733664 | **-20.104** | -1.33% |
| 4B | FP16 KV | 1.508485 | 0.754243 | 0.698931 | **-55.311** | -3.67% |

四项暴露均为负，即 **CP=2 的 prefill 端到端时间低于"CP=1 线性减半 + 零通信"的理想值**。这不是说"通信为负"，而是说明该线性模型会高估 CP=1/2：CP=2 每 rank 的工作集（KV 与 score buffer 都减半）与单卡满载运行的效率不同，实测增益略超 2×（0.6B FP32 KV 2.149×、4B FP32 KV 2.055×）。

另一个独立交叉验证（**仅作载荷效应核对，不与上表混用**）：CP=2 下 FP32 KV 与 FP16 KV 的 prefill 差为 0.6B **54.951 ms**、4B **34.733 ms**；11-05 profile 中 KV ring 范围恰好是 FP32 104.108 ms / FP16 51.097 ms（差 53.011 ms）与 4B 67.302 / 33.814 ms（差 33.488 ms）。两处独立测量只差 1.9 ms 与 1.2 ms，说明 **ring 载荷成本是真实存在的（0.6B 约 53–55 ms、4B 约 33–35 ms 的 fp32 增量），但它被上述每卡效率变化抵消，不能直接用 profile 的 ring 范围（104/67 ms）加到墙钟上**。本轮没有做隔离实验，无法把"-38/−20 ms"进一步分解为"计算效率增益"与"通信隐藏"，因此这里只报告端到端事实。

### 3.2 Decode 相对变化（每步）——线性层是复制执行的

decode 阶段每个 rank 都对同一批 8 条请求执行全部线性层（QKV、O、MLP、norm、LM head 全部**复制**，计算量与单卡相同），只有 attention 的 KV 分片按 rank 切分（每 rank 2048/2=1024 或 1024/2=512 条 key），随后每层做 FP32 统计量 all-gather 与全局 merge。所以 CP=2 每步时间 = CP=1 每步 + 每层 (all-gather + merge + 等待) − 半量本地 attention 的节省。

| 模型 | KV 模式 | decode step 数 | CP=1 decode (s) | CP=2 decode (s) | CP=1/步 (ms) | CP=2/步 (ms) | 每步净增 (ms) | 净增% | 每层净增 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | FP32 KV | 31 | 1.398846 | 1.638749 | 45.124 | 52.863 | **+7.739** | +17.15% | 0.276（28 层） |
| 0.6B | FP16 KV | 31 | 1.436115 | 1.619132 | 46.326 | 52.230 | **+5.904** | +12.74% | 0.211（28 层） |
| 4B | FP32 KV | 15 | 0.893666 | 1.128646 | 59.578 | 75.243 | **+15.665** | +26.29% | 0.435（36 层） |
| 4B | FP16 KV | 15 | 0.879504 | 1.084433 | 58.634 | 72.296 | **+13.662** | +23.30% | 0.380（36 层） |

注意：上表"每层净增"是**净效应**（all-gather+merge+等待 − attention 减半节省），不是纯 HCCL 时间；本批 run 没有开 profiler，不能把 0.276/0.435 ms 全部记为通信。4B 的每步净增约为 0.6B 的 2 倍，与每层统计量载荷 4B 147,456 B / 0.6B 73,728 B 成比例（见 §3.3），方向一致。

### 3.3 通信载荷、KV 内存与次数

| run | KV 模式 | 每 rank 每次请求 ring 发送量 (B) | 每 rank decode 统计量 all-gather (B) | 每 rank 本地 KV (B) |
| --- | --- | ---: | ---: | ---: |
| 06b-cp1 | FP32 | 0 | 0 | 3,992,977,408 |
| 06b-cp1 | FP16 | 0 | 0 | 1,996,488,704 |
| 06b-cp2 | FP32 | 1,879,048,192 | 63,995,904 | 2,113,929,216 |
| 06b-cp2 | FP16 | 939,524,096 | 63,995,904 | 1,056,964,608 |
| 4b-cp1 | FP32 | 0 | 0 | 2,717,908,992 |
| 4b-cp1 | FP16 | 0 | 0 | 1,358,954,496 |
| 4b-cp2 | FP32 | 1,207,959,552 | 79,626,240 | 1,509,949,440 |
| 4b-cp2 | FP16 | 603,979,776 | 79,626,240 | 754,974,720 |

- 0.6B decode 统计量：28 层 × 31 步 = **868 次** × 73,728 B = 63,995,904 B，与实测字节数精确吻合；4B：36 层 × 15 步 = **540 次** × 147,456 B = 79,626,240 B，同样精确吻合。
- FP16 KV 使 prefill ring 载荷精确减半（1.879→0.940 GB；1.208→0.604 GB）；decode 统计量载荷由协议决定、**两种 KV 模式完全相同**（都是 FP32 统计量），这正是 11-05 REPORT 的结论。
- 每卡本地 KV 由 CP=1 降到 CP=2 的 **52.9%–55.6%**（每卡少约 44%–47%，不是精确 50%，因为容量按 `length/world + ceil(outputs/world)` 向上取整到 128 对齐，分片开销相对更大）。

### 3.4 生成 token 一致性

| 模型 | CP=1 vs CP=2（两步、两模式） | CP=2 rank0 vs rank1 | FP32 KV vs FP16 KV | rank-0 token_ids 摘要 |
| --- | --- | --- | --- | --- |
| 0.6B | 完全一致 | 完全一致 | 一致（`generated_tokens_equal_each_round=[true,true]`） | `db08918da028cbfb` |
| 4B | 完全一致 | 完全一致 | 一致（`generated_tokens_equal_each_round=[true,true]`） | `18bfdb1eda56654e` |

即 8 个 run×mode 组合、每个 8×32（0.6B）与 8×16（4B）greedy token 序列**逐 token 相同**，首个 token 也相同（0.6B 全为 279，4B 全为 27878）。token 摘要为对 `rank-0.json` → `cases[].token_ids` 整个链表取 sha256 前 16 位；完整 token 序列在 `rank-*.json` 中。CP 会改变归约顺序（在线 softmax 的分片合并），但本轮所有组合的 greedy token 仍逐 token 相同，说明该实现的一致性没有问题。

### 3.5 整请求净收益与输出长度临界点

由总时间差可算：CP=2 的 prefill 收益为 0.584/0.640/0.774/0.810 s，decode 损失为 0.240/0.183/0.235/0.205 s（顺序 0.6B-fp32、0.6B-fp16、4B-fp32、4B-fp16）。以每步 decode 净增换算，CP=2 总时间开始劣于 CP=1 的临界输出长度：

| 模型 | KV 模式 | prefill 收益 (ms) | decode 每步净增 (ms) | 临界 decode step | 临界 outputs |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.6B | FP32 | 584.0 | 7.739 | 75.5 | ≈76 |
| 0.6B | FP16 | 639.6 | 5.904 | 108.3 | ≈109 |
| 4B | FP32 | 773.9 | 15.665 | 49.4 | ≈50 |
| 4B | FP16 | 809.6 | 13.662 | 59.3 | ≈60 |

即**只有 prefill 主导（输出短）的请求 CP=2 才净赚**；输出越长越不利（本轮的 32/16 token 仍远在临界点以内）。这是用"总时间"复测才能得到、而组件占比无法直接给出的结论。

---

## 4. 与 2026-11-05 CP=2 的复现性对照（波动保留）

同日 CP=2 复测与 11-05 的 CP=2 control（`ascend/results/2026-11-05-cp-profile/REPORT.zh-CN.md` 正式延迟表）对比，变化 % = 今天 − 11-05：

| 模型/模式 | ttft | prefill | decode | total |
| --- | ---: | ---: | ---: | ---: |
| 0.6B FP32 KV | -0.27% | -0.27% | **-9.17%** | -7.20% |
| 0.6B FP16 KV | -0.35% | -0.27% | **-11.23%** | -9.05% |
| 4B FP32 KV | +0.17% | +0.05% | -0.85% | -0.45% |
| 4B FP16 KV | +0.02% | +0.03% | -1.43% | -0.87% |

结论：**prefill 与 ttft 复现极好**（0.6B 差 0.27%–0.35%，4B 差 ≤0.17%），4B 的 decode 也在 1.5% 内；只有 **0.6B 的 decode 今天明显更快（9.2%/11.2%）**，这一波动保留不替换历史值。本轮双轮数据表明 decode 本身波动就大（见下表），且与 CP 无关：

| 模型/模式 | CP=1 两轮 decode (s) | CP=2 两轮 decode (s) | 轮间极差 CP1 / CP2 | min(CP2)/max(CP1) |
| --- | --- | --- | --- | --- |
| 0.6B FP32 | 1.332308 / 1.465384 | 1.685025 / 1.592472 | 9.99% / 5.81% | 1.0867 |
| 0.6B FP16 | 1.410551 / 1.461679 | 1.616514 / 1.621750 | 3.62% / 0.32% | 1.1059 |
| 4B FP32 | 0.907835 / 0.879497 | 1.219107 / 1.038185 | 3.22% / **17.43%** | 1.1436 |
| 4B FP16 | 0.856791 / 0.902217 | 1.092738 / 1.076127 | 5.30% / 1.54% | 1.1928 |

- decode 是"每层大量小 collective + 1-token 计算"的形态，对宿主机上其他负载/调度抖动最敏感；本机为共享环境（同时有数十个 k8s/容器负载），本轮 run 期间只占卡 4/7，无法保证全机静默。0.6B 今天的 decode 偏低、4B CP=2 两轮 17.4% 的极差都属于这一量级的抖动。
- 即使做最保守配对（CP=2 取两轮中**最快**的一轮、CP=1 取**最慢**的一轮），CP=2 decode 仍然更慢（1.087/1.106/1.144/1.193 倍，全部 >1），**"CP=2 decode 更慢"的方向结论稳健**；但具体百分比（+12.7%…+26.3%）受抖动影响，建议按"约慢 12%–26%"使用。
- prefill 两轮极差全部 <0.1%，因此 prefill 的 2× 结论不受此抖动影响。

---

## 5. 本轮能说明与不能说明的

能说明：
1. **CP=2 的 prefill 净收益约为 2.05–2.41×**（FP32 KV 2.05–2.15×；0.6B FP16 2.41× 还叠加了 ring 载荷减半的收益），且按 §3.1 的加性模型算出的"通信暴露"为负，说明不能把 11-05 profile 里的 ring 范围（0.6B 104 ms / 4B 67 ms）当作可叠加到端到端的通信成本。
2. **decode 端 CP 有真实代价**：复制执行的线性层不因加卡而变快，每层新增统计量 all-gather+merge，使每步慢 12.7%–26.3%（净效应，含半量 attention 的节省）；该方向在 4 个模式组合、两轮数据的最保守配对下仍成立。
3. ring 载荷减半的墙钟效应可独立复现：CP=2 下 FP32→FP16 的 prefill 差（54.95 / 34.73 ms）与 11-05 profile 的 ring 范围差（53.01 / 33.49 ms）一致。
4. 生成 token 在 CP=1/CP=2、rank0/rank1、FP32/FP16 KV 之间逐 token 完全一致。

不能说明：
1. 负的 prefill 暴露**不能**解释成"ring 免费/负成本"；它只说明线性减半模型高估了 CP=1/2。具体是"每卡工作集减半带来的缓存/带宽/功耗效率变化"还是其他原因，本轮没有隔离实验。
2. 本轮**未开 profiler**，不能把 §3.2 的"每层净增"分摊到 all-gather、merge、host launch、依赖等待各占多少；profile 组件的比例/范围不能与本批墙钟数字混用。
3. 每配置仅 2 轮、CP=2 两个 rank，统计力有限；CP=1 只用卡 4，卡 4 与卡 7 的个体差异未消除（HCCS 健康且历史数据用同一对卡）。
4. 结论限于本形状（0.6B 2k/32、4B 1k/16，batch 8）与当前实现（未做 ring/计算重叠、decode 统计量仍 FP32）。

---

## 6. 复现命令、远程时间戳与卡状态

### 6.1 命令（在远程 root shell；四个 run 串行，每次都先确认卡空闲）

```bash
ROOT=/root/zhang/pspkv-cp-profile-20261105
PARENT=/root/zhang/pspkv-cp-comm-20261106/results
mkdir -p "$PARENT"
# 每个 run 前：npu-smi info -t proc-mem -i <card> -c 0 必须返回 "No process in device."

# run1 0.6B CP=1（卡 4）
PSPKV_CP_CARDS=4 PSPKV_CP_RESULTS=$PARENT/06b-b8-2k-32-cp1 nohup bash $ROOT/source/run.sh \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 2048 --outputs 32 --batch 8 --rounds 2 --warmup-input 2048 \
  --fused-cast --fused-writer > $PARENT/06b-b8-2k-32-cp1.launch.log 2>&1 < /dev/null &

# run2 0.6B CP=2（卡 4,7）
PSPKV_CP_CARDS=4,7 PSPKV_CP_RESULTS=$PARENT/06b-b8-2k-32-cp2 nohup bash $ROOT/source/run.sh \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 2048 --outputs 32 --batch 8 --rounds 2 --warmup-input 2048 \
  --fused-cast --fused-writer > $PARENT/06b-b8-2k-32-cp2.launch.log 2>&1 < /dev/null &

# run3 4B CP=1（卡 4）
PSPKV_CP_CARDS=4 PSPKV_CP_RESULTS=$PARENT/4b-b8-1k-16-cp1 nohup bash $ROOT/source/run.sh \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507 \
  --input 1024 --outputs 16 --batch 8 --rounds 2 --warmup-input 1024 \
  --fused-cast --fused-writer > $PARENT/4b-b8-1k-16-cp1.launch.log 2>&1 < /dev/null &

# run4 4B CP=2（卡 4,7）
PSPKV_CP_CARDS=4,7 PSPKV_CP_RESULTS=$PARENT/4b-b8-1k-16-cp2 nohup bash $ROOT/source/run.sh \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507 \
  --input 1024 --outputs 16 --batch 8 --rounds 2 --warmup-input 1024 \
  --fused-cast --fused-writer > $PARENT/4b-b8-1k-16-cp2.launch.log 2>&1 < /dev/null &
```

### 6.2 远程时间戳与冷启动墙钟（时间为 +08:00；UTC 同时记录于 launch.json）

| run | 卡 | 启动 | launch.log 完成 | 冷启动墙钟* | summary 完整 |
| --- | --- | --- | --- | ---: | --- |
| 06b-b8-2k-32-cp1 | 4 | 2026-11-06 11:07:11 | 11:07:45 | 33.885 s | 是 |
| 06b-b8-2k-32-cp2 | 4,7 | 2026-11-06 11:07:59 | 11:08:36 | 36.688 s | 是 |
| 4b-b8-1k-16-cp1 | 4 | 2026-11-06 11:08:43 | 11:09:19 | 36.268 s | 是 |
| 4b-b8-1k-16-cp2 | 4,7 | 2026-11-06 11:09:36 | 11:10:16 | 39.767 s | 是 |

\*冷启动墙钟 = 从 run.sh 启动到 summary 写完，**含** Python import、HCCL 初始化、模型加载、warmup；与 §2 的请求延迟无关，仅用于说明四个 run 的完整生命周期。`summary.json` 的 `startup_cumulative_seconds` 给出各阶段（model_loaded − hccl_ready：0.6B 约 1.9–2.1 s，4B 约 4.0–5.6 s）。

### 6.3 卡状态（每次 launch 前与全部结束后）

- run1 前：卡 4 `No process in device.`
- run2 前：卡 4、7 均 `No process in device.`
- run3 前：卡 4 `No process in device.`
- run4 前：卡 4、7 均 `No process in device.`
- 全部结束（11:10:30）：卡 4、7 均 `No process in device.`；无残留 pspkv 容器。

每个 run 的启动/结束检查原始输出见各 run 目录的 `evidence-host-launch.txt`、`evidence-host-poll.txt`；汇总见 `evidence-remote-final.txt`。

### 6.4 产物、校验与本地位置

| 内容 | 路径 |
| --- | --- |
| 本地四个 run 结果（含 rank-*.json/summary.json/comparison.csv/terminal.log/launch.log/worker-console.log） | `ascend/results/2026-11-06-cp-comm/control/<run-name>/` |
| 机器可读的测值与全部派生量 | `ascend/results/2026-11-06-cp-comm/control/metrics.json` |
| 汇总脚本（可重跑复算本报告所有表） | `ascend/results/2026-11-06-cp-comm/control/analyze_runs.py` |
| 远程结果目录（只读留档） | `/root/zhang/pspkv-cp-comm-20261106/results/<run-name>/` |

校验：
- 4 个结果目录 + 4 个 launch.log 共 **34 个文件**从远程下载后逐一比对远端 sha256，**34/34 一致**，无 0 字节文件。
- 四个 run 的 `source-assets.sha256` 内容哈希相同（`9cb90fdd…`），且远程 `source/run.sh`、`experiment.py`、`launch.py`、`summarize.py`、`attention_math.py`、`component_profile.py`、`analyze.py` 的 sha256 与本地 `ascend/context_parallel_profile/` 逐一相同（`run.sh=b62bc692…4b4e0`、`experiment.py=8d6c1259…` 等）。
- 未修改 `/root/zhang/pspkv-cp-profile-20261105` 下任何文件；未触碰卡 0/1/2/3/5 与任何其他容器/进程（另一并行实验使用卡 0/1，与本任务卡不重叠）；远程写入仅限新建的 `/root/zhang/pspkv-cp-comm-20261106/results/`。
- 所有 run 正常退出（`summary.json` `complete=true`），无 `failure.json`，未做任何重试。

---

## 7. 结论（给优化与 A/B 实验的输入）

1. **CP 的净收益在 prefill**：CP=2 相对 CP=1 的 prefill 加速 0.6B 2.149×（FP32 KV）/2.411×（FP16 KV），4B 2.055×/2.158×；ttft 同步下降。按"线性减半"公式算出的通信暴露为 −38/−93/−20/−55 ms（均为负，即优于理想值），故 11-05 profile 的 ring 范围不可当加性墙钟成本使用（但 fp32→fp16 的 prefill 差 54.95/34.73 ms 与该 ring 范围差 53.01/33.49 ms 吻合，ring 载荷成本本身真实存在）。
2. **CP 的代价在 decode**：线性层复制执行 + 每层统计量 all-gather/merge，使 CP=2 每步慢 0.6B +5.9…+7.7 ms（+12.7%…+17.2%）、4B +13.7…+15.7 ms（+23.3%…+26.3%）；净增与每层统计量载荷（0.6B 73,728 B、4B 147,456 B）成比例。要提升 decode 的 CP 收益，应优先压缩/重叠这些小 collective（HCCL 纯通信微基准可给出固定开销上限；ring 重叠与统计量 FP16 传输的 A/B 原型应重点看 decode 段）。
3. **整请求**：本轮形状下 CP=2 快 13.8%–25.3%；按实测每步代价，输出超过约 76/109（0.6B）或 50/60（4B）token 时 CP=2 总时间将反超 CP=1，长输出/解码密集场景应谨慎（或走"prefill CP + decode 单卡"路线）。
4. 数值上 CP 与 KV 精度无关的 token 完全一致（8 组组合逐 token 相同），CP=1 对照可直接作为后续 A/B（重叠、载荷压缩）的基线；建议后续 A/B 沿用本批形状并保留单轮/双轮原始值以识别 decode 抖动。

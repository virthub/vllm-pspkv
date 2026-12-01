# Ascend CP 通信瓶颈的代码级优化方案清单

日期：2026-11-06。范围：只读代码与已有测量，不新增 NPU 运行。所有"预期收益"均标注推导口径（实测 / 公式上界 / 需实测）；未验证的量一律写成区间或公式，不当作结论。
配套材料：

- 现状组件测量：[`../2026-11-05-cp-profile/REPORT.zh-CN.md`](../2026-11-05-cp-profile/REPORT.zh-CN.md)（下称 11-05 REPORT）
- CP=1 对照与 CP=2 复测（本轮新数据，decode 通信代价的墙钟口径）：[`control/RESULTS.zh-CN.md`](control/RESULTS.zh-CN.md)（下称 control 报告）
- 并行方式对照：[`../2026-11-05-cp-profile/PARALLELISM.zh-CN.md`](../2026-11-05-cp-profile/PARALLELISM.zh-CN.md)
- 原型 A/B 实测（ring 重叠、统计量 FP16、decode 分析）：[`overlap/REPORT.zh-CN.md`](overlap/REPORT.zh-CN.md)（下称 overlap 报告）
- 当前实验代码：[`../../context_parallel_profile/experiment.py`](../../context_parallel_profile/experiment.py)、原生扩展 [`native/cp_fp32_cube.asc`](../../context_parallel_profile/native/cp_fp32_cube.asc)

---

## 0. 速览：按收益/成本/风险排序

| 编号 | 方案 | 预期收益上限（本形状实测口径） | 成本 | 主要风险 | 优先级 |
| --- | --- | --- | --- | --- | --- |
| P0-1 | **decode 全量 KV 复制**：把 prefill ring 已经收到的对端分片留下来，decode 不再每层 all-gather | 0.6B：decode −11.3%（保守 −9.6%）；4B：decode −18.9%（保守 −16.2%），即消除 CP=2 原本比 CP=1 慢的 12.7%/23.3%。折合整请求 −8.8% / −11.5% | 中（~2–4 人日） | 每卡 KV 内存翻倍；上下文 >2048 token 时 attention 页数增加 | P0 |
| P0-2 | **prefill ring 重叠**：hop 计算前提交 isend/irecv、计算后只等残余（原型开关 `--ring-overlap`，无需显式 comm_stream） | **已实测**：0.6B TTFT −34.9/−34.7 ms（−7.68%/−7.62%，有/无 profiler 两个 run pair 一致）；4B −18.2 ms（−2.61%）。ring 暴露 51.87 ms→**0.01 ms** | 极小（原型已完成；合入正式路径 ~0.5 人日） | 已通过 token/logits 一致性；长上下文暴露占比需复测 | P0 |
| P0-3 | **运行时/HCCL 低风险 A/B**：`HCCL_OP_EXPANSION_MODE=AIV`、`CPU_AFFINITY_CONF=1`、`TASK_QUEUE_ENABLE=2`；顺带 `--reuse-buffers` 与 `splits=min(splits,pages)` | 未定（0–数 %）；`splits` 与缓冲复用约 0.3–0.7% | 极小（0 代码 / 数行） | 需复核 token 一致；图执行/确定性设置不能默认开 | P0 |
| P1-1 | **ACL graph 捕获 decode step** | 上限：host 侧每次 all-gather 0.18 ms × 36/step ≈ 9% 的 decode step（4B）；其余小算子启动同受益 | 中（~3–5 人日） | HCCL 捕获、流预算、KV writer 语义 | P1 |
| P1-2 | **prefill 参数扫参**（query_tile / kv_tile / splits）与空 split 优化 | prefill attention 222/149 ms 的 5–15% ⇒ 整请求 0.5–1.6% | 小 | 几乎无；需扫参 | P1 |
| P1-3 | **prefill CP + decode 单卡（PD 分离）** | 单请求 decode 同 P0-1；真正收益在多请求吞吐（本实验 batch 为同 prompt 复制，无法量化） | 大（~2–4 周） | 调度器改造、KV 换卡 82–114 ms、内存 | P1 |
| P2-1 | FP8/FP4 存储副本（PSP-KV 压缩） | 只降内存：4B B1/128K 18 → 9 GiB；使全量复制在 32K/128K 可用 | 大 | 精度、原生 kernel 需新解码路径 | P2 |
| P2-2 | native fused prefill（替代 Torch tiled BMM） | prefill attention 若减半：整请求 −5.4%（0.6B）/ −4.2%（4B） | 很大（~1 月） | 4B 的 MLP 已占 46.7%，收益被摊薄 | P2 |
| P2-3 | micro-batch / head 组切分流水 | 理论上限 0.21–0.30 ms/层（decode 9–15%），但**固定成本翻倍后预期 ≈0 或负** | 中 | 依赖 P1-1 先落地 | P2 |
| ✗ | **统计量 FP16/BF16 压缩（decode 载荷减半）** | 收益上限 ≤0.08–0.12% 整请求；**实测为负**：decode 1646.9→1884.8 ms（+14.4%），logits 误差 0.009143→0.010909 | 小 | 每层多 2 个 Cast kernel（反推约 0.14 ms/次）；max/denominator 溢出与 6% 级权重误差 | **实测已否决** |

一句话：**decode 的问题不是"字节多"，而是"每层一次跨卡同步 + 每次 0.18 ms 级 host 启动 + 两侧到达差"；prefill 的问题是"ring 是纯带宽成本、当前代码 100% 暴露"。因此解法的方向是"减少/消除 decode 的每层同步"和"把 ring 藏到计算下面"，而不是压缩字节。ring 重叠已在原型实测有效（TTFT −7.68%/−2.61%）；统计量 FP16 已在原型实测为负（decode +14.4%）。**

---

## 1. 约束：先把通信成本拆成四种"钱"

### 1.1 已测事实（不改代码即可复核）

| 成本项 | 0.6B（28 层，31 decode step） | 4B（36 层，15 decode step） | 口径 |
| --- | --- | --- | --- |
| decode 统计量载荷/次 | B8×H16×144×4 = 73,728 B | B8×H32×144×4 = 147,456 B | `REPORT.zh-CN.md:82`，与 `collective_tensor_bytes` 精确吻合 |
| 理论上限 wire/次（按实测 18.48 GB/s） | 4.0 µs | 8.0 µs | 见 §1.2 |
| all-gather 每次 Event 范围（两 rank 锁步时） | 26–49 µs | 44–82 µs | `raw/*/rank-*.json` 中同一 run 较小一侧 |
| all-gather 每次 Event 范围（等待一侧） | 0.95–1.08 ms | 0.59–0.89 ms | 同一 run 较大一侧；两侧合计 ≈0.9–1.1 ms |
| all-gather host 侧耗时/次 | 0.173–0.194 ms | 0.175–0.190 ms | `profile_host_range_ms` ÷ `profile_counts`，两 rank 一致 |
| **decode 每层净增（墙钟）** | **0.211 ms**（FP16 KV） | **0.380 ms**（FP16 KV） | control 报告 §3.2，CP=1↔CP=2 实测 |
| prefill ring/层（FP16） | 1.825 ms | 0.939 ms | `REPORT.zh-CN.md:32,34` ÷ 层数；与 32 MiB/16 MiB ÷ 18.48 GB/s 吻合 |
| prefill ring/请求（FP16） | 51.1 ms（prefill 的 11.3%） | 33.8 ms（4.8%） | 同上 |
| ring host 侧耗时/次 | 0.24–0.27 ms | 0.25–0.39 ms | `profile_host_range_ms` |
| prefill attention/层 | 7.93 ms | 4.15 ms | 11-05 REPORT §各组件 ÷ 层数 |

补充：ring 重叠原型已实测从 TTFT 里消掉 34.7–34.9 ms（0.6B，ring 暴露的约 67–70%）与 18.2 ms（4B，54%）（overlap 报告 §2–§3）。

### 1.2 公式（后续所有收益估算共用）

1. **线速时间** `T_wire = bytes / BW`。ring 实测有效带宽：512 MiB FP32 交换 29.054 ms、256 MiB FP16 14.830 ms（[`../2026-11-01-context-parallel/REPORT.zh-CN.md:71-81`](../2026-11-01-context-parallel/REPORT.zh-CN.md)）⇒ `BW ≈ 18.48 GB/s/方向`。用 CP 模型自身的 ring 复核：0.6B 每层每 rank 32 MiB ⇒ 1.816 ms（实测 1.825）；4B 16 MiB ⇒ 0.908 ms（实测 0.939），误差 <4%。
2. **每层净增** `= T_allgather + T_merge + T_wait − (半量 attention 节省)`。只有 CP=1↔CP=2 的墙钟差能给出这个净值（control 报告 §3.2 已给）。
3. **到达差放大**：两 rank 每层做同一份工作，但 host 侧（Python 派发、HCCL 启动、绑核/NUMA）不严格对称；先到的一侧在 collective 上等待。实测每次等待 0.59–1.08 ms，是 wire 的 70–270 倍。它按"每层一次"累积，所以是**固定成本 × 同步次数**的量级，不是字节量级。
4. **端到端可省上限** `= 通信在关键路径上的时间`。decode 用 CP=1 对照给出（control 报告）；prefill 用 ring Event 范围的**一部分**：原型实测可消掉 0.6B 34.7–36.7 ms（51.87 ms 范围的 67–71%）、4B 18.2 ms（33.8 ms 的 54%），因为 Event 范围还含 host enqueue 间隙与两 rank 到达差，并非全部在关键路径上（overlap 报告 §3）。

> 口径警告（来自 control 报告 §3.1/§5）：CP=2 的 prefill 比"CP=1 线性减半"还快（0.6B −93 ms、4B −55 ms），所以 **ring 范围不能加进"CP 相对 CP=1 的通信暴露"**。当前代码（`experiment.py:192-209`）在整层计算后提交并立即 `wait()`，ring 完全暴露；原型把提交移到 hop 计算之前、等待放到计算之后，主 stream 只在残余处等待，实测 TTFT 与 ring 范围同时下降（§5）。

### 1.3 三条结论

- **decode**：载荷小、次数多、每次都有 ~0.18 ms host 启动 + 44–82 µs 设备固定开销 + 可到 1 ms 的到达差。压缩载荷（§3）没有意义；减少"每层一次同步"（§2、§6）或减少"启动次数"（§8 图执行）才有意义。
- **prefill**：ring 是纯带宽成本（17–18 GB/s 量级，载荷减半→时间减半已在 11-05 实测 1.96×），当前代码 100% 暴露；"先提交、计算后等残余"已在原型实测把 Event 暴露从 51.87 ms 压到 0.01 ms、TTFT −7.6%（0.6B），减少字节（§6.3/§9.2）是其次。
- **结构性**：prefill 的 2.05–2.41× 收益是 CP 的全部价值；decode 的 −12.7%~−26.3% 是纯代价。任何"让 decode 不再依赖跨卡同步"的方案都直接把这部分代价归零（§6.1）。

---

## 2. 方案 W1：decode 每层 all-gather 的固定开销

### 2.1 现状证据

- 每层每步现场分配两块缓冲：`statistics = torch.empty((*query.shape[:-1], 144))`（`experiment.py:223`）、`gathered = torch.empty((world, *statistics.shape))`（`experiment.py:242`）；4B 时分别 147 KB / 295 KB，每 step 36 层 ⇒ 72 次分配/step。
- 集合通信为同步语义提交：`dist.all_gather_into_tensor(gathered.flatten(0,1), statistics)`（`experiment.py:243-247`），随后立即 `torch.ops.psp_kv_cp_fp32_cube.merge(gathered, out)`（`experiment.py:248-249`）。两 rank 每层一次。
- 实测：host 侧 0.18 ms/次（两 rank 一致），锁步时设备侧 26–82 µs/次，等待一侧 0.6–1.1 ms/次。统计量布局由原生 kernel 固定：`[B,H,144]`，前 16 float 为 `max, denominator, padding`，后 128 为未归一化输出（`native/cp_fp32_cube.asc:390-398`）；merge 时对 `splits` 份 partial 做数值稳定合并（`asc:439-510`）。
- **为什么不能跨层合并**：依赖链是严格的
  `attention_local(L) → statistics(L) → all_gather(L) → merge(L) → o_proj(L) → MLP(L) → … → attention_local(L+1) → statistics(L+1)`。
  `statistics(L+1)` 在 `merge(L)` 完成前根本不存在，因此不存在"把第 L、L+1 层合并成一次 collective"的合法构造。能合并的只有**互相独立的批次/head 组**，而那会成倍增加调用次数（见 §4）。
- **host enqueue 间隙**：每次 0.18 ms 是 Python 派发 + HCCL 启动的纯 host 时间；4B 每步 36×0.18 = 6.5 ms，占 4B decode step（72.3 ms）的 9.0%，0.6B 为 28×0.18 = 5.0 ms / 52.2 ms = 9.7%。这部分在单流下与设备执行**部分重叠**，但小算子 decode 是 host 饥饿型（一 token 的矩阵太小，NPU 很快算完），所以它经常就是限速项。

### 2.2 改法

1. **缓冲复用**（零风险）：在 `Runtime.__init__` 里按 `(shape, dtype)` 缓存 `statistics` 与 `gathered`，热路径只取引用。这本身收益在噪声级，但它是 §8 图捕获的前置条件（捕获区内不能有 `torch.empty`）。
2. **`splits` 自适应 + merge 减负**：`merge` 的成本 ∝ `splits`（`asc:439-510` 对每层每 head 读 `splits×144` 个 float 并做 `splits` 次 exp/mul/add），见 §7.1。
3. **P=2 时用 2 个 P2P 交换替代 all_gather**（低成本 A/B）：语义等价（各自 send 自己的 chunk、recv 对端的 chunk 写进 `gathered[peer]`），可绕开 allgather 的通用实现开销；HCCL 内部是否已经这样实现需实测，预期收益 ≤ 固定开销的一部分。
4. **减少启动次数只能靠图执行**：见 §8.3。`async_op=True` 本身不会带来收益——decode 里 merge 紧接 gather，没有可填充的独立计算（§4）；而 prefill 的 ring 之所以能重叠，是因为它后面的 attention 计算不依赖收到的数据（§5）。
5. **按 head 组拆分流水**：可以拆（同层不同 head 的统计量互相独立），但每层集合通信次数 ×2、启动成本 ×2（每次 0.18 + 0.04–0.08 ms），而可隐藏量只有 `min(gather, 另半 head 的计算) ≈ 0.30 ms/层`。**预期净收益 ≈0 或为负**，只在图执行把单次启动降到 ~10 µs 后才值得试（P2，与 §4 同结论）。

### 2.3 收益上限

- 缓冲复用 + merge 减负：≤ 0.3–0.7% 整请求（见 §7.1），量级小但零风险。
- 启动/间隙：上限为 host 时间的 9%（4B）/ 9.7%（0.6B）decode 步，只有在**图执行**下才能拿到（§8.2）；单独改 async/缓冲区拿不到。

### 2.4 风险与验证

- 风险：复用缓冲后若 shape 变化（不同 batch/长度）必须按 key 区分；与图捕获混用时缓冲地址在捕获后不能变。
- 验证：单变量 A/B——同一形状、两轮反转顺序；比较 `decode_seconds`、`profile_host_range_ms/decode_fp32_stats_allgather`、`profile_counts`；同时保留 token 一致性检查（`experiment.py:608-614` 的 `--reference`）。

**优先级：P0（缓冲复用 + splits）/ P1（图执行）。**

---

## 3. 方案 W2：载荷压缩（统计量 FP16/BF16）——结论：不做

### 3.1 现状证据

- 载荷：`[B,H,144]` FP32，0.6B 73,728 B、4B 147,456 B（§1.1）。FP32 由原生 kernel 的接口约定（`asc:529-550` 校验 `statistics` 必须为 FP32 `[B,H,144]`，`asc:397-398` 直接 DMA 写 16+128 个 float）。
- 已有现成原型：远程 `/root/zhang/pspkv-cp-comm-20261106/overlap-source/experiment.py` 的 `--stats-fp16` 把整个 `statistics` 先 `.to(float16)`、gather 后再 `.to(float32)` 送 merge。该实现把 `max` 和 `denominator` **一起**降到 FP16。
- **该原型已被实测**（overlap 报告 §4）：decode 1646.9 → 1884.8 ms（**+14.4%**），token 仍与单卡参考一致，但 `last_logits_max_abs_diff` 从 0.009143 增到 0.010909。

### 3.2 量化：收益上限 ≈ 0.1%

- wire 减半的节省 = 2.0 µs（0.6B）/ 4.0 µs（4B）每次。整个请求：0.6B 868×2.0 µs = **1.7 ms**，占 2073.6 ms 的 **0.08%**；4B 540×4.0 µs = **2.2 ms**，占 1785.0 ms 的 **0.12%**。
- 代价实测：每层多 2 个 Cast kernel（28 层 × 31 步 = 868 次 ⇒ 多 1736 个 kernel），decode 慢 **+14.4%**（+237.9 ms / 31 步 = +7.7 ms/step）。反推单次小 Cast 的实际发射成本约 0.14 ms（7.7 ms ÷ 56 次/step），远高于本报告初稿按 10–30 µs 估算的 0.6–1.7 ms/step——**Python 层压缩是确定的负收益**。
- 若继续这条路线，必须让原生 Cube/Vector kernel 直接产出/消费 FP16（或 BF16）统计量、merge 直接在 FP16 上读并在 FP32 累加，不能在 Python 层加 Cast；其收益上限仍受 wire 只有 2–4 µs/次约束，需先用 HCCL 微基准确认载荷减半的真实节省（overlap 报告 §4 的三条建议）。

### 3.3 精度风险（即使不计成本也不建议）

- `max` 用 FP16：softmax 的 max 是 logit 峰值，Qwen3 长度 2K 时可到 ±100 量级；FP16 在 `[64,128)` 的间距是 0.0625，四舍五入 0.06 会让 merge 权重 `exp(max_local − max_global)` 偏移最多 `e^0.0625 − 1 ≈ 6.4%`，直接系统性偏置该 rank 的贡献。
- `denominator` 用 FP16：`Σ exp(score−max)` 上界是本地 KV 长度。本地长度 ≤ 65,504 才不溢出 FP16；128K 上下文 CP=2 本地 64K 已接近上限，P>2 或更长上下文直接 inf。
- 未归一化 128 维输出 `acc` 用 FP16：元素上界 ≈ `denominator × max|v|`，`|v|` 为 O(1–10)，因此本地长度上万即可能溢出；不溢出时相对误差也已到 ~5e-4，而它每层每步都注入。
- 实测方向一致：Python 层 FP16 传输在 token 不变的前提下 logits 误差已增加约 1.8e-3（0.009143→0.010909），而这只是"整块统计量一次舍入"；一旦考虑 `max` 舍入的系统性权重偏差与长上下文 `denominator/acc` 溢出，风险明显更大。
- 若一定要压缩，正确切法是"`max`/`denominator` 保持 FP32、只把 128 维 `acc` 用 FP16"（每 head 264 B，降 46%），但 wire 只省 2–4 µs/次，仍然不值。

### 3.4 验证方法（若仍要试，只作诊断）

用 `--reference`（`experiment.py:584-588`，单卡 FP32 参考；输出 `token_ids` 对比与 `last_logits_max_abs_diff_vs_single_fp32`，`experiment.py:608-614`）与既有精度基线对齐：11-01 报告里 FP16 KV 的 logits 最大误差约 5.9e-3、FP32 约 3.6e-5（[`../2026-11-01-context-parallel/REPORT.zh-CN.md:59`](../2026-11-01-context-parallel/REPORT.zh-CN.md)）。要求：token 逐 token 一致且 logits 误差不劣于该基线；再加长文 NLL/QA 与 >256 token 的生成。短输出（本实验 32/16 token）不足以暴露累积漂移。

**优先级：✗ 不做。** 如果后续引入图执行、把 cast 的 host 成本消掉，可以重新评估"只压 128 维"的版本，但收益上限仍是 0.1% 量级。

---

## 4. 方案 W3：微批流水（batch / head 切分重叠）

### 4.1 现状与上限

- 依赖链见 §2.1：每层的 gather 必须在 merge 前完成，merge 的输出喂 o_proj，因此单请求内没有"把 gather 藏进本层计算"的窗口。
- 唯一合法的重叠是**同层的独立工作**：其它 micro-batch 的 attention，或其它 head 组的 attention。设每层本地 attention 计算 `C`（4B 实测 `decode_fused_cast_cube` ≈0.60 ms/层，0.6B ≈0.59 ms/层，profile 口径）、每层通信暴露 `G`（Event 0.39–0.55 ms，墙钟净值 0.21–0.38 ms）：
  - 切成 2 份后，单份计算 `C/2 ≈ 0.30 ms`，理想重叠收益 `min(G, C/2) ≈ 0.21–0.30 ms/层`；
  - 理论上限：4B `0.30×36 = 10.8 ms/step`（decode step 的 15%），0.6B `0.30×28 = 8.4 ms/step`（16%）。
- 但成本立刻吃掉它：每层 collective 数 ×2、attention 与 merge 启动 ×2，按每次 0.18+0.04–0.08 ms 的固定成本，**每层多 0.2 ms 以上**；又因为 batch=8 已经很小，再切 4+4 会把 QKV/MLP 的矩阵 M 从 8 降到 4，dense 部分（decode step 的 ~2/3）效率更差。
- 按 head 组切分不动 dense 部分，但同样把每层集合通信和 kernel 启动翻倍，结论相同。

### 4.2 结论与替代

- **在本实现（单流、eager、每次 0.18 ms 启动）下，micro-batch/head 切分的预期净收益 ≈0 或负**，不建议现在做。它是"图执行（§8.2）把启动成本降到 ~10 µs"之后的二阶优化，P2。
- 真正划算的"流水"是**跨请求**：不同请求之间没有逐层依赖，把 decode 分配给不同卡（§6.2 PD/DP）比在单请求内切 micro-batch 收益大一个量级。
- 风险：2 条 stream 与 HCCL 的依赖、token 一致性与确定性、显存峰值；验证：先做单层原型，比较 `decode_seconds` 与 `profile_host_range_ms`，并确认 collective 次数与 kernel 数（`profile_counts`）。

**优先级：P2（依赖 §8.2 先落地）。**

---

## 5. 方案 W4：prefill ring 与计算重叠

### 5.1 现状证据

- `ring_prefill` 的 hop 循环（`experiment.py:141-209`）：先算完本 hop 全部 KV tile × query tile 的 attention（`154-191`），再在**末尾**提交 `batch_isend_irecv`（`195-204`）并立即 `request.wait()`（`205-206`），然后 `current = receive`（`209`）才能进入下一 hop。⇒ 当前仓库版本里整个 ring 交换都暴露在关键路径上。
- **原型已实测推翻"同 stream 改序无效"的直觉**：把 `batch_isend_irecv` 移到 hop 计算之前、把 `wait()` 放到计算之后（只等残余），ring 的 Event 暴露从 **51.87 ms → 0.01 ms**（0.6B，28 层 × 全量计时），TTFT 在两个独立 run pair 中分别下降 34.9 ms（−7.68%，无 profiler）与 34.7 ms（−7.62%，communication profile），4B 下降 18.2 ms（−2.61%）；token 与单卡 FP32 参考逐 token 相同、`last_logits_max_abs_diff` 与对照完全相同（`overlap/REPORT.zh-CN.md` §2–§3）。
- ring 缓冲已有双缓冲：`ring_buffers = [empty_like(current) for _ in range(min(2, world-1))]`（`125-129`）；P=2 时 1 块即可（只有 1 次交换），P>2 时 2 块够用。
- 实测 ring 是纯带宽时间且两 rank 对称（0.6B 51.2 vs 50.6 ms，4B 35.4 vs 32.6 ms，见 `raw/*/rank-*.json` 的 `profile_ms`），不是到达差；`T_wire` 复算误差 <4%（§1.2）。
- 每层可用的隐藏窗口：hop 0 的 attention 计算（0.6B `≈3.97 ms`，4B `≈2.08 ms`，= prefill attention/层 ÷ 2）远大于 ring（1.825/0.939 ms）。若把 wait 下沉到下一层，窗口还可扩到整层（0.6B ≈16.2 ms，4B ≈19.4 ms）。

### 5.2 改法（最小改动，原型已验证）

1. **把提交提前到 hop 计算之前**：`pending = dist.batch_isend_irecv([isend current, irecv receive])` 放在 KV tile / attention 循环之前；本 hop 计算结束后只 `wait()` 残余，再 `current = receive`。缓冲、环向、zigzag 分区、因果 mask、online softmax 全部不变，改动只有提交/等待的位置（原型 diff 约 15 行）。
2. **机制（与 11-05 的直觉不同，已由实测确认）**：torch_npu 的 HCCL P2P 实际在独立的 HCCL stream 上执行，`batch_isend_irecv` 提交后立即返回；主 stream 只有在显式 `request.wait()` 处才建立依赖。因此"先提交、再算本 hop、最后等残余"就是真重叠，**不需要显式建 `comm_stream` + Event 状态机**。这也解释了此前 decode Event 范围里"单侧 0.6–1.1 ms 的等待却不进入总时间"的现象。
3. 发送缓冲生命周期：`current` 在本 hop 计算期间只被 isend 读取、不能被改写；P=2 只有 1 跳、无覆盖问题；P>2 需要 2 块 send 缓冲（当前 `ring_buffers` 已按 `min(2, world-1)` 预分配）。
4. 纯调度变化：实测 token 与单卡 FP32 参考逐 token 相同、`last_logits_max_abs_diff` 与对照完全相同（0.009143352508544922），因此合入时只需回归 token/logits，不需要重新论证数值路径。
5. chunk 化（可选，P2）：把整分片拆 2–4 块逐块流水；P=2 下整块已能隐藏（暴露 0.01 ms），chunk 只对 P>2 或更小 hop 计算量有意义。
6. 进阶（P2）：把 wait 下沉到下一个 layer 的开头（中间隔 o_proj/MLP）；当前已把暴露压到 0.01 ms，收益空间很小，仅在 FP32 KV 或更长上下文下再评估。

### 5.3 收益：上限 + 实测量级

- 上限 = `min(T_ring, T_hop_compute)`：本批两模型都能完整隐藏（1.825<3.97，0.939<2.08），即 Event 口径上限
  - 0.6B：TTFT −51.1 ms（prefill −11.3%，整请求 −2.5%）
  - 4B：TTFT −33.8 ms（prefill −4.8%，整请求 −1.9%）
- **实测**（overlap 报告 §2，FP16 KV、完整形状 warmup、两轮均值、每轮最慢 rank）：
  - 0.6B：TTFT 454.8 → 419.9 ms（**−34.9 ms，−7.68%**）；同配置 communication profile 下 455.5 → 420.8 ms（**−34.7 ms，−7.62%**）；prefill −36.2 ms（−7.98%）——两个独立 run pair 一致。
  - 4B：TTFT 700.3 → 682.1 ms（**−18.2 ms，−2.61%**），total 1774.9 → 1742.0 ms（−32.9 ms，−1.85%）。
  - 即实际回收了 ring Event 范围的 **约 67–70%（0.6B）/ 54%（4B）**，折合整请求约 **−1.6% / −1.9%**（0.6B 只计 TTFT 变化以避免 decode 抖动）。
- 剩余未回收部分来自 Event 范围里的 host enqueue 间隙与两 rank 到达差，它们本来就不完全在关键路径上；不要把"ring 范围"整体当作可省时间。若同时做 §9.2 的 FP8 ring transport，两者不叠加（重叠已把暴露压到近 0）。

### 5.4 风险与验证

- 风险：低。只调整提交/等待位置，缓冲/环向/mask 不变；P>2 的发送缓冲生命周期需注意；与图执行/确定性设置的组合需重测。
- 验证（本次已按此通过，后续改动沿用）：① 同一次运行同时记录 `kv_ring_communication` 与 `ttft_seconds`，两者应同时下降；② 生成 token 与单卡 FP32 参考逐 token 相同且 `last_logits_max_abs_diff` 不变；③ 有/无 profiler 两个 run pair 复现，排除"仅在 profiler 下变快"；④ 长上下文（8192 及更长）复测暴露占比与收益趋势。

**优先级：P0（原型已验证，直接合入正式路径）。**

---

## 6. 方案 W5：结构性方案

### 6.1 W5a（首选）decode 全量 KV 复制：把 ring 已经搬过的字节留下来

**现状证据**

- prefill 的 ring 每层发送的是**本地整块 KV 分片**：`current = layer.kv[:, :, :, :layer.used].contiguous()`（`experiment.py:123-124`），`P2POp(dist.isend, current, next_rank)`（`195-204`）；对端用 `irecv` 收到 `receive`，当作 hop 1 的 KV 用完后丢弃（`209`，函数返回后即释放）。
- 也就是说，**每张卡本来就已经收到过全量 KV 的另一半**——11-05 REPORT 的 decode 通信结论（`:80-86`）成立的前提是"统计量小、KV 不交换"，但 prefill ring 已经把 KV 交换过了。
- decode 现在的额外成本：每层 `all_gather` + `merge`（`experiment.py:243-249`）；实测墙钟净增 0.211/0.380 ms/层（§1.1）。

**改法（最小改动版）**

1. `CPLayer` 额外分配一份**全长度 KV**（capacity = `length + outputs` 向上取整，布局按全局位置）。
2. `ring_prefill` 拿到 `receive` 后，把它（zigzag 下每个 rank 最多 2 段，`attention_math.py:10-20`）按全局位置写进全量 KV；本地 `current` 同样写进去。拷贝总量 = 一次请求的全量 KV（4B 1.51 GB、0.6B 2.11 GB），按 500–1000 GB/s 的片内拷贝估算 2–4 ms/请求。
3. decode 走 `world == 1` 的早退路径（`experiment.py:240-241`）：`self.lengths` 填全局长度，本地 attention 读全量 KV，**不做 all_gather、不做 merge**。token broadcast（`396-397`）可保留作安全网。
4. 分阶段释放 prefill 的本地分片缓存可把显存峰值压到 ~1.5× 全量 KV；不做也放得下（见内存公式）。

**收益（用 CP=1 对照直接给出上限，无需新测量）**

- 复制后的 decode 计算量 = CP=1 的 decode（同一份全量 KV、同一个 native kernel），因此
  - 0.6B：decode 1619.1 → 1436.1 ms，**−183.0 ms（−11.3%，最保守配对 −9.6%）**；整请求 2073.6 → 1890.6（**−8.8%**）
  - 4B：decode 1084.4 → 879.5 ms，**−204.9 ms（−18.9%，最保守配对 −16.2%）**；整请求 1785.0 → 1580.1（**−11.5%**）
  - 注：这里用的是 control 报告 §2/§3.4 的均值配对；§4 的"CP=2 取最快轮、CP=1 取最慢轮"最保守配对下两个模型仍分别可省 154.8/173.9 ms，方向稳健。
- **零新增通信**：ring 已经搬过这些字节。如果实现上不复用 ring 而是事后单独 gather，成本也只有全量 KV 传输 0.6B 114 ms / 4B 82 ms（按 18.48 GB/s），仍小于可省量。
- 与 §5 的 ring 重叠不冲突：重叠省的是 prefill 的暴露，这里省的是 decode 的同步；两者叠加后，相对 CP=1 的整请求收益约 1.38×（0.6B）/1.54×（4B）（按上界相加估算：0.6B 2529.6/1839.5，4B 2388.5/1546.3）。

**精度**

- 零新增误差：decode 从"统计量跨卡合并"变成"每卡完整 attention"，与 CP=1 的数值路径一致。control 报告 §3.4 已证明 CP=1/CP=2/FP32/FP16 KV 的 token 序列逐 token 相同（digest `db08918d…` / `18bfdb1e…`），因此复制版应等于同一 digest；仍需用 `--reference` 复核。

**内存与适用上下文**

- 每卡全量 KV：`M = B × L × layers × 2 × kv_heads × head_dim × bytes`。Qwen3-0.6B/4B 均为 `kv_heads=8, head_dim=128` ⇒ FP16 每 token 112 KiB（0.6B，28 层）/ 144 KiB（4B，36 层）：

| 配置 | 全量 KV FP16 | FP8（1 B/值，配 group scale） |
| --- | ---: | ---: |
| 0.6B B8 L2048 | 1.75 GiB | 0.88 GiB |
| 4B B8 L1024 | 1.13 GiB | 0.56 GiB |
| 4B B8 L8192 | 9.0 GiB | 4.5 GiB |
| 4B B8 L32768 | 36.0 GiB | 18.0 GiB |
| 4B B1 L131072 | 18.0 GiB | 9.0 GiB |

  实测本地 KV 之和（CP=2，容量对齐后）：0.6B 1.97 GiB、4B 1.41 GiB，与上表差一个容量取整系数，量级吻合。约束：全量 KV + 权重（本实验权重 FP32，4B ≈15 GiB）+ workspace ≤ 64 GB HBM ⇒ 4B B8 可到 32K（FP16 勉强、FP8 宽松）；128K 只能 B1；B8+128K 在 FP16 下 144 GiB，任何方案都放不下。
- 计算代价：每卡 attention 页数从 `ceil(L/2/2048)` 变为 `ceil(L/2048)`（`cp_fp32_cube.asc:225`，tile=2048）。本批形状（每卡 512–1040 token）两者都是 1 页（0.6B 的 CP=1 因 2048+step 跨到 2 页，已包含在 CP=1 实测里），所以上面的收益估计已含该差异；**上下文 >4096 token 必须补 L 扫描**（8K/32K）重测，因为全量复制的 attention 工作会随 L 增长，而 decode 通信成本与 L 无关。
- 实现复杂度：中。可选更优实现是"分配全量 KV + 用全局位置布局 + 分 2 段直接收发"（见附录 A.3），可同时消掉 `kv_pack`（0.6B 0.63 ms/层、4B 0.43 ms/层，11-05 REPORT 组件表）与全部拷贝。

**验证**

`--reference` token 一致 + logits diff；CP=1/CP=2 token digest 对齐（control 报告 §3.4）；`local_kv_bytes` 与内存公式核对；8K/32K 的 CP=1/CP=2 各一轮（这一对同时给出"复制后 decode 是否仍划算"的答案）。

**优先级：P0（本轮最优先）。**

### 6.2 W5b：prefill CP + decode 单卡 / PD 分离

- 现状：同一请求全程 CP，decode 每步要 28/36 次跨卡同步（§2.1）。
- 改法：prefill 继续用 CP=2（实测 2.05–2.41× 收益），decode 只在 1 张卡跑；另一张卡去 prefill 下一个请求（服务级 PD 分离）。
- 收益：单请求 decode 同 W5a（−183/−205 ms）；真正的价值在吞吐——decode 卡上可以堆多请求、prefill 卡不被 decode 阻塞。本实验的 batch=8 是同一 prompt 复制、且只有单请求，**无法量化吞吐收益**，需要多请求负载另测。
- 代价/风险：KV 要在 prefill 卡与 decode 卡之间搬一次（82–114 ms）；decode 卡需要全量 KV（上表公式）；调度器改造（P/D 池、路由）；P/D 负载不均。
- 与 W5a 的关系：W5a 是"同请求两卡都做全量 decode"（不改变系统结构，只改通信协议，风险最低）；W5b 是"每卡只负责自己那部分请求的 decode"（吞吐更优，但要改服务架构）。**先做 W5a，再演进到 W5b。**
- 验证：多请求并发下的吞吐（tokens/s）、TTFT 分位、decode 卡利用率。
- **优先级：P1（1 周–1 月）。**

### 6.3 W5c：与 PSP-KV 压缩 KV 结合（FP8/FP4 存储副本）

- 现状：CP 路径只支持 FP16/FP32 KV；原生 decode kernel 只接受 FP16/FP32（`asc:529-550`）。仓库已有 PSP-KV 的 FP8/FP4 压缩 KV 与格式分派（PARALLELISM:45-57；`ascend/results/2026-10-28-quantization/` 等）。
- 改法：W5a 的**对端副本**用 FP8（或 FP4 + group scale）存储，attention 前解码；本地分片保持 FP16（或也压缩）。
- 收益：内存减半（4B B1/128K 18→9 GiB；B8/32K 36→18 GiB），把 W5a 的适用范围推到 32K/128K；读 KV 的字节也减半，decode attention 可能略快。延迟上本身不解决同步问题。
- 风险：精度（只有远端分片被量化，位置间精度不一致）；需要新的解码路径（native kernel 增加 FP8 类型分支，参考 `F32TileReader` 的 `std::is_same_v<T,float>` 分支，`asc:84-96`）；与 PSP-KV 的 block/scale 布局、CP 的 zigzag 位置布局需要对齐。
- 验证：`--reference` logits diff 与 token 一致，与"FP16 KV + 统计量交换"基线（11-01 报告 logits 5.9e-3）比较；长文 QA/NLL。
- **优先级：P2（1 月）。**

### 6.4 W5d：head 并行 / TP 式 decode（对比后不推荐）

- 设想：把 Q heads（或 KV head 组）分给两卡，各卡算自己的 head、但需要全量 KV（存储同 W5a）。
- 为什么收益不大：`o_proj` 是跨 head 求和，head 并行后每层必须做一次激活 all_reduce（`B×hidden×4B`：0.6B 32 KB、4B 82 KB），量级与当前统计量 gather（74/147 KB）同阶，而且**仍是每层一次**；如果同时把 o_proj/MLP 切成 TP，还要再加 1–2 次激活 all_reduce（PARALLELISM:62-69 描述的 vLLM TP 形态）。
- 结论：在本模型形状（GQA=4、hidden 1024/2560、batch 8 的 1-token decode）下，TP 式 decode 的通信量不比当前 CP 小，而且要改权重切分。**不作为 CP 的替代方案**；唯一有意义的组合是"多请求 × 按卡 DP"（等价 W5b）。
- **优先级：P2 / 不推荐。**

---

## 7. 方案 W6：卡内（tile / split / Cast 桥接 / native prefill）

### 7.1 splits 与短分片空 split

- 现状：默认 `--splits 4`（`experiment.py:470`）；原生 kernel 用 `pages = ceil(length/2048)`（`asc:225`）、按 `begin = pages*split/splits, end = pages*(split+1)/splits` 切历史（`asc:226`）。本批 decode 的本地长度 512–1040 ⇒ `pages=1` ⇒ split 0/1/2 全部落在空分片快路径（`asc:243-256`：写中性 partial，一次 strided DMA），只有 split 3 干活。
- 改法：`splits = min(args.splits, max(1, pages))`；decode 长度变化后每步重算（全量复制方案下 2048 会跨到 2 页）。
- 收益：`merge` 的读写与逐 split 循环 ∝ `splits`（`asc:439-510`）；实测 merge 0.017–0.020 ms/层（profile 估计值，采样波动大），`splits=1` 约省 0.01–0.015 ms/层 ⇒ 0.6B 0.3–0.5 ms/step（≥0.5% decode）、4B 4–8 ms/请求（0.3–0.4% 整请求）；另去掉 3/4 的空 job（256→64 个 job）与 4× 的 partials 工作区（`B×H×splits×144×4`：4B 0.59 MB→0.15 MB）。
- 风险：低；当 `pages` 变大时不能把 splits 压到 1，否则失去 split-K 并行。
- 验证：`decode_seconds` + `decode_native_global_softmax_merge` 的 `profile_ms/profile_counts`；token 一致性。
- **优先级：P0（一行改动）。**

### 7.2 query_tile / kv_tile（prefill）

- 现状：`--query-tile 256`、`--kv-tile 4096`（`experiment.py:468-469`）。本地分片 512–1024 token 时 `kv_tile=4096` 远超实际长度：cast 缓冲按最大 count 分配（`experiment.py:159-163`，`2×B×kv_heads×count×dim` FP32，0.6B count=1024 时 67 MB），tile 循环退化为 1 次大 BMM；每 hop 4 个 query tile、每 tile 2 次 BMM（score 与 PV），2 hop 共 16 次 BMM/层（0.6B 本地 1024；4B 本地 512 ⇒ 8 次/层）。
- 改法（纯参数，无代码风险）：`kv_tile` 降到 512–1024（降低 scratch、提高 L2/UB 复用、避免一次性 67 MB 中转）；`query_tile` 提到 512（减少 online-softmax 更新次数与 BMM 调用数）。需要网格扫参。
- 收益：prefill attention 实测 222.1 ms（0.6B，占 prefill 48.6%）/149.5 ms（4B，21.3%）；5–15% 的改善 ⇒ 11–33 ms / 7–22 ms，即整请求 0.5–1.6%。需实测。
- 风险：几乎无（内存峰值可能上升，需看 HBM）；验证：`prefill_seconds` + `prefill_fp32_attention` + `prefill_tile_cast` 的 profile。
- **优先级：P1。**

### 7.3 FP16 Cast 的 GM bridge

- 现状：非融合路径对每个 KV tile 做 `.float()`（`experiment.py:167-177`）；融合路径用一个 Vector kernel 把 K/V 一次转成 FP32 写入**有界 GM tile**，再给 Cube 读（`experiment.py:157-166`，`native/cp_cast.asc`）。每 token 每 head 维的流量：FP16 路径 = 2 B 源读 + 4 B GM 写 + 4 B Cube 读 = 10 B vs FP32 直读 4 B。
- 实测：`prefill_tile_cast` 仅 2.1–3.5 ms/请求（0.3–0.8%），decode 的 cast 已融进 `decode_fused_cast_cube` 且 FP16/FP32 两种 KV 耗时几乎相同（324 vs 333 ms，11-05 REPORT 组件表）⇒ **GM bridge 不是当前瓶颈**，真正成本在 Torch FP32 BMM 本身。
- 结论：不单独优化 bridge；若要动，方向是 native fused prefill（§7.4）。
- **优先级：P2 / 不单独做。**

### 7.4 native fused prefill

- 现状：prefill attention 是 Torch FP32 tiled BMM + `update_online`（`experiment.py:182-191`，`attention_math.py:22-50`），没有原生融合 kernel；decode 已经有（`asc:162`）且带 `__mix__(1,2)` 的 Cube/Vector 协作。
- 收益上限：若把 prefill attention 减半，0.6B −111 ms（−5.4% 整请求）、4B −75 ms（−4.2%）；但 4B 的 MLP 已占 prefill 46.7%（11-05 REPORT:51），进一步说明 4B 的瓶颈不在 attention。工作量约 1 月（tiling、mask、GQA、FP32 累加、与原 ring 的配合）。
- 风险：精度（必须保持严格 FP32 与 `allow_hf32=False`，`experiment.py:520-521`）与工程量。
- **优先级：P2。**

---

## 8. 方案 W7：运行时 / HCCL 旋钮与图执行

### 8.1 远程只读核查结果（环境事实）

| 项目 | 值 | 来源 |
| --- | --- | --- |
| 宿主机 | worker03，8× 910B3，HBM 64 GB/卡；卡间全 HCCS；驱动 `25.3.rc1`（ascendhal 7.35.23） | `npu-smi` / `driver/version.info` |
| 宿主 CANN | `8.5.T8.0.B060`（8.5.0.alpha002），含 `HCCL_BUFFSIZE / HCCL_DETERMINISTIC / HCCL_EXEC_TIMEOUT / HCCL_CONNECT_TIMEOUT / HCCL_INTRA_ROCE_ENABLE / HCCL_INTRA_PCIE_ENABLE / HCCL_ALGO` 等 | `/usr/local/Ascend/ascend-toolkit/latest/version.cfg`、`libhccl.so` strings |
| 容器（实际实验环境） | `quay.io/ascend/vllm-ascend:v0.20.2rc1`，`ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.0.0` ⇒ 实验跑在 **CANN 9.0.0** 上；镜像自带 `TASK_QUEUE_ENABLE=1`、`OMP_NUM_THREADS=1`、`LCCL_DETERMINISTIC=0`，**没有**设 `HCCL_OP_EXPANSION_MODE` 与 `CPU_AFFINITY_CONF` | `docker image inspect … .Config.Env` |
| 卡的 CPU 亲和区间 | NPU4: 0–23，NPU7: 48–71（不同 NUMA） | `../2026-11-05-cp-profile/remote-final-check.txt:1-9` |
| 运行入口固定项 | `HCCL_CONNECT_TIMEOUT=120`、`HCCL_EXEC_TIMEOUT=300`、`torch.set_num_threads(4)`、`dist.init_process_group("hccl", timeout=300)` | `ascend/context_parallel_profile/run.sh:58`、`experiment.py:517,522` |
| AIV 能力 | `libhccl` 内有 `HcclCommConfig` 的 `opExpansionMode`（0=default/1=host/3=aiv/4=aivOnly）与 "aiv only support range: allreduce, reducescatter, **allgather**, alltoall…" 字样 | 宿主 CANN 8.5 `libhccl.so` strings（容器 CANN 9.0 需以微基准确认） |
| AIV 与图 | vllm-ascend 调优文档推荐 `export HCCL_OP_EXPANSION_MODE="AIV"`；ACL Graph 文档说明 AIV 可提高可捕获形状数，CP 属"通信密集"会降低 graph 预算，piecewise ≈ 1 graph/layer | 宿主只读 `/root/zhang/vllm-ascend-pspkv/docs/source/…` |

### 8.2 低风险可立即 A/B（不改语义，先测再加）

1. **`HCCL_OP_EXPANSION_MODE=AIV`**：本方案的 decode 正好是 allgather（AIV 支持列表内），AIV 模式把通信调度从 AI CPU 换到 AI Vector core，可能降低小消息启动开销与 CPU 抖动。预期：0–数 %（未知，必须 A/B）；风险：all_gather 无归约，数值不应变，但仍要复核 token；图执行下它还能提高可捕获形状数。
2. **`CPU_AFFINITY_CONF=1`**（torch_npu 内置绑定）：把 rank 线程绑到所属卡的 NUMA（NPU4:0–23 / NPU7:48–71）。实测 host 侧 0.18 ms/次、两 rank 到达差 0.6–1.1 ms/次，绑核+同 NUMA 是针对该现象的正解；vllm-ascend 调优文档原话是"greatly improve the CPU bottleneck model"。预期：可回收 decode 通信归因的一部分（上限是 0.211/0.380 ms/层 中由抖动贡献的部分）；风险低。
3. **`TASK_QUEUE_ENABLE=2`**：镜像默认 1；文档说优化算子下发队列、但影响显存峰值。低风险 A/B。
4. **`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`**：多 stream 方案（§5）下让通信流的显存可提前复用；与 A/B 3 一起试。
5. **`HCCL_BUFFSIZE`**：默认 200 MB；对 147 KB 的统计量 all-gather 基本无影响，对 16–33 MB 的 ring 可能改变分块方式。只在 HCCL 微基准里试，**不建议默认改**。
6. **确定性**：`HCCL_DETERMINISTIC` 默认 0，**不要默认打开**——它会关掉部分快速算法（可能更慢），只在需要逐位复现时开；容器里 `LCCL_DETERMINISTIC=0` 已是默认。
7. 超时保持现状（`run.sh:58`），不要为提速调小。

### 8.3 图执行（ACL graph / `torch.npu.graph`）

- 可行性的正面证据：原生 decode kernel 已经为图回放设计——`PspkvFp32CubeInitCounters` 每次回放清零两个单调计数器（`asc:70-71` 注释 "Every graph replay clears the two monotonic counters for each Cube group"）；vllm-ascend 的 ACL Graph 文档明确把"降低 host launch 开销"作为目标，并给出 attention 参数用 `graph_task_update_begin/end` + `ExternalEvent` 更新的做法。
- 改造点：① 先做 §2.2 的缓冲复用（捕获区内禁止分配）；② `lengths` 用固定 device tensor，回放前用一次小 kernel 更新；③ KV writer/attention 的元数据更新走 graph task update；④ HCCL 捕获与 stream 预算（CP 场景预算更低，AIV 可放宽）。
- 收益上限：每次 all-gather 的 0.18 ms host 时间 × 36（4B）/28（0.6B）≈ 6.5/5.0 ms 每 step，占 decode step 的 9.0%/9.7%；叠加上其它小算子的启动开销，可能更高，但也可能被现有 host/设备重叠吃掉一部分。**必须实测**。
- 风险：捕获失败回退、KV 语义（每步写入位置变化）、显存峰值、流预算；用"逐 step 输出 token 一致 + `--reference`"验证。
- **优先级：P1。**

---

## 9. 实施路线（1 天 / 1 周 / 1 月）与"不能默认开启"清单

### 9.1 路线

**1 天（零/极低风险，先拿确定收益）**

1. 采纳 control 报告口径：**decode 通信代价 = CP=2 − CP=1 的墙钟差**，不要再用 Event 占比；把 `--reference` 加进 A/B（本批 control run 没开 reference，token 一致性用的是 CP1/CP2 与 FP32/FP16 KV 的交叉比对）。
2. **合入 ring 重叠**（§5）：原型已验证 TTFT −7.68%（0.6B）/ −2.61%（4B）、token 与 logits 不变；合入后默认开启，并用 8192 输入复测暴露占比。
3. 环境旋钮 A/B：`HCCL_OP_EXPANSION_MODE=AIV`、`CPU_AFFINITY_CONF=1`、`TASK_QUEUE_ENABLE=2`（2 轮反转顺序，比较 `ttft/decode` 与 ring/gather 的 Event 范围 + host range）。
4. 缓冲复用（远程原型开关名 `--reuse-buffers`，本仓库需按 §2.2 实现）与 `splits=min(splits,pages)`（§7.1）：预期 0.3–0.7% 整请求，零风险。
5. 明确**不做**统计量 FP16（§3）：已实测 decode +14.4%、logits 变差，收益上限只有 0.1%；避免把 A/B 时间花在噪声上。

**1 周（本轮核心）**

1. W5a decode 全量 KV 复制（§6.1）：最小改动版 → `--reference`/token digest 验证 → 8K/32K 的 CP=1/CP=2 各一轮补 L 扫描。预期 decode 相对现状 −11.3%/−18.9%，整请求 −8.8%/−11.5%。
2. 长上下文复测 ring 重叠与 W5a（8192 输入）：ring 暴露占比、以及全量复制后 attention 页数增长，两者要在同一轮里测（§5.4/§6.1）。
3. prefill tile 扫参（§7.2）。

**1 月（结构性/工程量大）**

1. W5b PD 分离 / decode 池化（§6.2）+ 多请求吞吐评估。
2. ACL graph 捕获 decode step（§8.3），与 W5a 叠加（复制后 decode 无 cross-rank 依赖，更适合图捕获）。
3. W5c FP8/FP4 副本（§6.3，把复制方案推到 32K/128K）、native fused prefill（§7.4）、FP8 ring transport 与 causal 裁剪（§9.2）。

### 9.2 会牺牲精度/容量/确定性、不能默认开启

| 方案 | 牺牲什么 | 建议 |
| --- | --- | --- |
| 统计量 FP16/BF16 | 精度（max 舍入 ~6% 权重偏差；长上下文 denominator/acc 溢出） | 不开启；如做只作诊断 |
| FP8/FP4 KV 副本或 ring transport | 精度（量化误差）、需要新的 kernel 路径 | 默认关；仅在内存不足时按开关开启，需参考与长文评估 |
| 全量 KV 复制（W5a） | 每卡 KV 容量翻倍 | 由配置开关控制；B8+32K 以上要配合 FP8；B8+128K 不可用 |
| `HCCL_DETERMINISTIC=1` | 速度（关掉快速算法） | 默认关；只在复现实验开 |
| 激进调小 `HCCL_BUFFSIZE` / 加大图捕获形状数 | 稳定性/显存峰值/流预算 | 只作为微基准；不默认改 |
| ring causal 裁剪（只发对端需要的 key） | 无精度损失，但**与 W5a 互斥**：全量复制需要整块分片，裁剪会破坏它 | 仅在"保持 decode CP"的路线里考虑；P=2 下双向字节最多省 25%（`attention_math.py:52-56` 已给出每 owner 的 needed 数），若 HCCS 全双工则实际可能为 0，需先测单向/双向带宽 |

### 9.3 与 task-1/task-2 产出的关系（避免重复测量）

- `control/`：CP=1/CP=2 墙钟对照（已在本报告 §1/§6.1 使用）；它是所有 decode 方案的分母/基线。
- `micro/`（HCCL 小 collective 微基准，进行中）：将给出"固定开销 vs 载荷"的独立曲线，可直接验证本报告 §1.2 的推断（wire 只占 few µs、固定开销与到达差占大头）以及 AIV/BUFFSIZE 的效果。
- `overlap/`（**已完成**，overlap 报告）：实测 ① ring 重叠有效（TTFT −7.68%/−2.61%，Event 暴露 51.87→0.01 ms）——此前"同 stream 改序只是计时迁移"的判断被实测推翻，机制是 torch_npu 的 HCCL P2P 在独立 stream 上执行、提交即返回；② 统计量 FP16 为负收益（decode +14.4%、logits 变差）；③ decode 每层 all-gather 位于 attention 输出与 o_proj 之间，没有可重叠的独立计算。本报告 §3/§5 已按实测修订；其"载荷压缩必须由原生 kernel 直接产出/消费 FP16 统计量"的建议已并入 §3.2。

---

## 10. 最值得先做的 3 件事

1. **把 prefill ring 已经搬过的 KV 留下来，让 decode 不再每层同步（§6.1）。**
   这是唯一"零新增通信、零精度风险、收益已由 CP=1 对照实测"的方案：decode 相对现状 −11.3%/−18.9%（最保守配对 −9.6%/−16.2%），整请求 −8.8%/−11.5%（等价于消掉 CP=2 原本比 CP=1 慢的 12.7%/23.3%）；代价只是每卡 KV 内存翻倍（4B B8/1K 1.13 GiB，可用公式外推）。它同时改变问题结构——decode 之后可以放心做图执行和 PD 分离。
2. **prefill ring 重叠（已实测，直接合入，§5）。**
   把提交移到 hop 计算之前、只在计算后等残余：0.6B TTFT −7.68%、4B −2.61%，ring Event 暴露 51.87→0.01 ms，token/logits 不变，改动约 15 行；合入后用 8192/长上下文复测暴露占比（上限仍是 51.1/33.8 ms，实测回收约 67–70%/54%）。
3. **先跑低风险旋钮 A/B，并把"不做压缩"定下来（§8.2、§3）。**
   `HCCL_OP_EXPANSION_MODE=AIV` + `CPU_AFFINITY_CONF=1` + `TASK_QUEUE_ENABLE=2` 的组合针对"每层 0.18 ms 启动 + 0.6–1.1 ms 到达差"这两个真正的成本项，零代码即可测；同时明确**统计量 FP16 收益 ≤0.1% 而精度风险 6% 级**，把宝贵时间留给上面两件事。

---

## 附录 A：公式与口径

### A.1 关键公式

- wire 时间：`T_wire = bytes / BW`，`BW ≈ 18.48 GB/s/方向`（512 MiB/29.054 ms、256 MiB/14.830 ms 两点实测，11-01 报告）。
- decode 每层净增（墙钟）：`Δ_decode = (T_cp2_decode − T_cp1_decode) / (steps × layers)`；本批 0.6B 0.211 ms、4B 0.380 ms（FP16 KV）。
- 全量复制后的 decode：`T_decode_replicated ≈ T_cp1_decode + T_copy`，`T_copy ≈ (全量 KV bytes) / 片内拷贝带宽`，本批 2–4 ms/请求。
- 全量 KV 内存：`M = B × L × layers × 2 × kv_heads × head_dim × bytes`；0.6B、4B 都是 `kv_heads=8, head_dim=128` ⇒ FP16 每 token 112 KiB / 144 KiB。
- ring：`T_ring/层 ≈ (2×B×kv_heads×L_local×head_dim×bytes) / BW`；0.6B 1024 token ⇒ 32 MiB ⇒ 1.82 ms；4B 512 token ⇒ 16 MiB ⇒ 0.91 ms。
- 输出长度临界点（来自 control 报告 §3.5）：`N* = prefill 收益 / 每步 decode 净增` = 108/76（0.6B FP16/FP32）、59/50（4B FP16/FP32）；本批 32/16 token 远小于临界值。
- 小 collective 次数：`calls = layers × decode_steps`；0.6B 28×31=868，4B 36×15=540（与 `collective_tensor_bytes` 精确吻合）。

### A.2 数值边界（不要误用）

- 11-05 的通信占比（prefill 20.4%/9.2%，decode 26.7%/19.6% 等）是 **Event 范围占比**，含等待与 enqueue 间隙，不能当"删掉通信就能省这么多"；本报告只把它用于定位（哪些调用在关键路径上），decode 的实际代价用 control 报告的 CP1 对照。
- Event 范围内同一 collective 在两 rank 上的归属不对称（一侧 0.03–0.08 ms，另一侧 0.6–1.1 ms），因此"两 rank 平均"不是任一 rank 的真实等待；本报告引用时都标了"两 rank 合计/平均/单侧"。
- profile 全量采样会显著拉长 decode（11-05 REPORT 的计时干扰表：组件采样 +14.9%~+20.6%，全量 +49.5%~+82.1%），因此 0.5–0.6 ms/层的"compute"含工具开销，仅用于比例估算。

### A.3 全量复制方案的推荐实现（更彻底、少拷贝）

1. `CPLayer` 直接按**全局位置**分配全量 KV（capacity = 全局长度 + outputs，向上对齐），prefill 写入时按本地 token 的全局位置写（zigzag 每 rank 最多 2 段，`attention_math.py:10-20`）。
2. `ring_prefill` 不再 `contiguous()` 打包（省掉 `kv_pack`），改为按最多 2 段从 KV cache 直接 `isend`，对端按 2 段 `irecv` 落到全局位置（P=2 时 2 个 P2P；P>2 时保持现有中继缓冲 + 落到全局位置）。
3. decode 用全局 `lengths` 走本地 attention（`experiment.py:240-241` 分支）。
收益：省掉 `kv_pack`（0.6B 0.63 ms/层、4B 0.43 ms/层）与全部额外拷贝，只多 1 个 P2P 条目/层；风险：prefill attention 的 hop 循环要从"单段连续"改成"多段"，改动面比最小版大。**建议先做最小版拿收益，再按需演进。**

## 附录 B：证据索引

本地（相对仓库根）：

- [experiment.py:107-218](../../context_parallel_profile/experiment.py#L107-L218) `ring_prefill` 全文；`[123-129]` pack 与双缓冲；`[141-153]` hop/limit；`[154-177]` tile cast；`[178-191]` attention；`[192-209]` ring 提交与立即等待
- [experiment.py:220-251](../../context_parallel_profile/experiment.py#L220-L251) `decode`：`[223]` statistics 分配；`[240-241]` world==1 早退；`[242]` gathered 分配；`[243-247]` all_gather；`[248-249]` merge
- [experiment.py:254-307](../../context_parallel_profile/experiment.py#L254-L307) `CPLayer`（capacity 计算 `[264-268]`、writer `[283-292]`）
- [experiment.py:468-475](../../context_parallel_profile/experiment.py#L468-L475) `query_tile/kv_tile/splits/profile` 默认值；`[517-522]` 线程数/HCCL 初始化；`[584-588,608-614]` `--reference` 精度检查
- [native/cp_fp32_cube.asc:22](../../context_parallel_profile/native/cp_fp32_cube.asc#L22) `CUBE_TILE=2048`；`[70-71]` 图回放计数器；`[162]` `__mix__(1,2)`；`[220-227]` job/pages/split 划分；`[243-256]` 空分片快路径；`[390-398]` 统计量布局；`[439-510]` merge；`[529-556]` host 校验与 20 core 调度
- [attention_math.py:10-20](../../context_parallel_profile/attention_math.py#L10-L20) zigzag；`[52-56]` `causal_key_count`；`[59-62]` `local_decode_length`
- [verify.py:35-97](../../context_parallel_profile/verify.py#L35-L97) ring 基准（`payload_sent_per_rank` `[81-87]`）
- [run.sh:58](../../context_parallel_profile/run.sh#L58) HCCL 超时
- [2026-11-05 REPORT:7-9,15-41,43-65,80-86,88-93,107-109](../2026-11-05-cp-profile/REPORT.zh-CN.md) 结论、正式延迟、组件表、decode 通信原因、后续顺序、无 CP=1 对照的限制
- [2026-11-05 PARALLELISM:73-90,96-102](../2026-11-05-cp-profile/PARALLELISM.zh-CN.md) Ascend CP 两层并行、卡内任务、差别表
- [2026-11-01 REPORT:51-82,132-144](../2026-11-01-context-parallel/REPORT.zh-CN.md) 正确性、ring 带宽实测、剩余瓶颈
- [control/RESULTS.zh-CN.md](control/RESULTS.zh-CN.md) CP=1/CP=2 墙钟、派生量、token 一致性、临界输出长度
- [remote-final-check.txt:1-9](../2026-11-05-cp-profile/remote-final-check.txt) HCCS 拓扑与每卡 CPU 亲和区间

远程只读核查（2026-11-06T03:14Z，未占卡、未写远程文件）：

- 宿主：`/usr/local/Ascend/ascend-toolkit/latest/version.cfg`、`/usr/local/Ascend/driver/version.info`、`npu-smi info`、`hccn_tool -i 0 -link -g`、`libhccl.so` strings（`opExpansionMode`、aiv-only 支持列表）
- 容器：`docker image inspect quay.io/ascend/vllm-ascend:v0.20.2rc1`（CANN 9.0.0、`TASK_QUEUE_ENABLE=1`、无 `HCCL_OP_EXPANSION_MODE`/`CPU_AFFINITY_CONF`）
- vllm-ascend 文档（宿主只读）：`/root/zhang/vllm-ascend-pspkv/docs/source/developer_guide/performance_and_debug/optimization_and_tuning.md`（AIV/CPU_AFFINITY_CONF/TASK_QUEUE_ENABLE/PYTORCH_NPU_ALLOC_CONF/HCCL_BUFFSIZE）、`.../Design_Documents/ACL_Graph.md`（图预算、AIV 与可捕获形状、attention 参数更新）
- 原型代码（宿主只读）：`/root/zhang/pspkv-cp-comm-20261106/overlap-source/experiment.py`（`--ring-overlap/--stats-fp16/--reuse-buffers` 的实现方式；本报告按代码判断其 ring 版本为同 stream）

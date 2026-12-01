# Ascend CP 并行：通信对推理的影响与解决方案（总报告）

日期：2026-11-06。现场：`worker03`（8× Ascend 910B3，HCCS），容器 CANN 9.0.0 / 驱动 25.3.rc1。
本轮在空闲物理卡 0/1/4/7 上补测了 CP=1 对照、prefill ring 重叠原型、decode 统计量载荷原型与 8192 长上下文，
并汇总了 2026-11-05 的组件 profile。所有数字均来自实测；正负结果、离群轮次都保留并标注口径。

---

## 0. 执行摘要

1. **CP 的收益几乎全部在 prefill**：CP=2 相对 CP=1，0.6B prefill 加速 **2.149×（FP32 KV）/2.411×（FP16 KV）**，
   4B 加速 **2.055×/2.158×**。这是 CP 真正的价值（长输入、短输出的场景）。
2. **CP 的代价在 decode**：decode 的线性层（QKV/O/MLP/norm/LM head）在各 rank 复制执行，只有 attention 的 KV 分片
   被切分；每层还要一次 FP32 统计量 all-gather + merge。净效果是 CP=2 每步 decode **慢 12.7%–26.3%**
   （0.6B +5.9~7.7 ms/step，4B +13.7~15.7 ms/step）。它的成本形态是"每层一次跨卡同步"，不是"字节多"：
   每次 wire 只有 4–8 µs，但 host 启动约 0.18 ms、设备固定开销 26–82 µs、两侧到达差最高 0.6–1.1 ms。
3. **prefill 的 ring 是带宽型、旧实现 100% 暴露**：FP16 KV 下 in-situ ring 每层 1.822 ms（0.6B）/0.939 ms（4B），
   单请求 51.0/33.8 ms，占 prefill 的 11.2%/4.8%（FP32 KV 为 104.1/67.3 ms，20.4%/9.2%）。batch=8 时 0.6B 每层
   每 rank 载荷为 32 MiB（FP16）/64 MiB（FP32），按实测 HCCS ~18.5 GB/s 应为 1.80/3.6 ms，与 Event 范围差 <3%
   → **几乎全是链路时间**。因此减少 ring 字节（KV 精度）能直接、近似 1:1 地缩短 TTFT；重叠则把这段链路时间
   藏到本地 attention 计算下面。
4. **已实现并实测有效的优化：prefill ring 与计算重叠**。把每层 `isend/irecv` 从"算完再提交并等待"改成
   "计算前提交、算完只等残余"（约 15 行）：通信采样中 ring 暴露 **51.87 ms → 0.01 ms**，
   0.6B TTFT **-7.68%**（454.8→419.9 ms），4B/1024 **-2.61%**，4B/8192 长上下文 TTFT **-220 ms（-1.48%）**，
   token 与单卡 FP32 参考逐 token 相同、logits 误差与对照完全一致。
5. **下一个应做的是结构性方案：decode 全量 KV 复制**。把 prefill ring 已经收到的对端 KV 分片留下来，
   decode 不再需要每层 all-gather。它不需要新增通信（字节本来就在 ring 里传过），代价只是每卡 KV 内存翻倍；
   按 CP=1 对照，收益上限是 decode **-11.3%（0.6B）/-18.9%（4B）**、整请求 **-8.8%/-11.5%**。
6. **明确不要做**：统计量 FP16/BF16 压缩。载荷减半的 wire 收益只有 1.7–2.2 ms/请求（≤0.12%），
   而 Python 层每层多 2 个 Cast kernel 实测让 decode **慢 14.4%**；精度上 max/denominator 降到 FP16 还有溢出与偏置风险。
7. **另外两项常见"优化"实测无效**：decode all-gather 改 async 提交（0.6B +0.22%/4B +17.1%）、`HCCL_OP_EXPANSION_MODE=AIV`
   （decode +3.0%/+6.7%）——说明 decode 的问题是"每层同步一次"的协议结构，不是 host 提交或 HCCL 算法。
8. **决策规则**：prefill 主导（长输入、短输出）用 CP=2 + ring 重叠；decode 主导（长输出）用 CP=1 或
   "prefill CP + decode 单卡/PD 分离"。CP=2 总时间反超 CP=1 的临界输出长度实测约
   **0.6B 76/109 token、4B 50/60 token**（FP32/FP16 KV）。

---

## 1. 这个文件夹是什么（我的理解）

工作区是 **vLLM 0.20.2 的定制 fork**：在标准 vLLM 上接入了 Virthub 的 **PSP-KV（Precision-Scalable Paged KV-Cache）**
后端——按 block 选择 KV 精度（FP16 / FP8 / FP8+residual / 裁剪），目标是压缩 KV 显存；核心是自定义
`AttentionBackend`、CUDA/Hopper 的 BT-KV 布局与多级 KV store。`ascend/` 是迁移到昇腾 910B3 的实验分支：
既有 `vllm-ascend` 在线服务路径（`smoke_910b3.sh`、平台 patch、Ascend C 原生 FP8/FP4 kernel），也有一批
**独立于 vLLM 的 Transformers 进程内实验**，用固定 batch、严格 FP32 计算，专门验证精度/性能机制。
`ascend/results/*` 是逐日现场记录（格式对照、量化、pipeline、TTFT、context parallel 等），每个目录都保留
原始 JSON/日志和中文报告，并明确区分"能说明"与"不能说明"。

与本任务直接相关的是其中三块：

| 目录 | 作用 |
| --- | --- |
| `ascend/context_parallel/`、`context_parallel_opt/` | CP 独立实验：zigzag 上下文分片、prefill KV ring、decode 统计量 all-gather、原生 Ascend C Cube/merge kernel |
| `ascend/results/2026-11-05-cp-profile/` | 上一轮组件 profile：prefill ring 与 decode all-gather 的分阶段耗时、通信占比、计时干扰核对 |
| `ascend/context_parallel_profile/` | 本轮 A/B 的基线入口；`ascend/context_parallel_overlap/` 是本次新增的重叠原型 |

因此本报告讨论的"CP 并行"是**这个 fork 里的 Ascend CP 实验路径**，不是 vLLM 官方 TP/PP，也不是已经接入
continuous batching 的生产服务实现；每卡复制权重、固定 batch、进程内同步计时，这些边界在引用数字时必须保留。

---

## 2. 远程访问与现场环境

- **中转站**：`121.43.96.35:2222`，用户 `Administrator`，实际是 Windows Server（`WIN-N1T8K4BAF7J`，Windows 10.0.19045）；
  本地默认 SSH key 可直接免密登录。它同时是到内网的 Tailscale 出口。
- **目标机**：`100.127.0.22:22022`，用户 `root`，`worker03`，Kylin V10 aarch64，8× Ascend 910B3。
  在本地用 **ProxyJump** 连接（目标机只认本地 key；在跳板机上直接 `ssh` 到目标机会 `Permission denied`）：

  ```bash
  ssh -o BatchMode=yes -J Administrator@121.43.96.35:2222 -p 22022 root@100.127.0.22
  scp -J Administrator@121.43.96.35:2222 -P 22022 <local> root@100.127.0.22:<remote>
  ```

- **现场状态**（11:01 与 11:10 两次核对）：8 卡健康；NPU 2/3（vLLM TP 服务）与 NPU 5（另一个 vLLM 服务）
  被其他人的任务占用，未触碰；**NPU 0/1/4/6/7 空闲**。本轮只使用 0/1（HCCL 微基准）与 4/7（CP A/B）。
- **实验资产**：CP 源码与 assets 在 `/root/zhang/pspkv-cp-profile-20261105`，sha256 与本地
  `ascend/context_parallel_profile/` 逐一相同；镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1` 已存在；
  模型缓存 `/root/vllm-ascend-smoke-cache`。本轮所有实验都用新目录，不覆盖历史结果、不改冻结资产。

---

## 3. 通信对推理的影响：实测数据

### 3.1 CP=2 相对 CP=1（本轮新测，请求时间，不含模型加载；两轮均值、每轮取最慢 rank）

0.6B，input 2048 / outputs 32 / batch 8（31 个 decode step）：

| 指标 | CP=1 FP16 KV | CP=2 FP16 KV | CP2/CP1 |
| --- | ---: | ---: | ---: |
| TTFT | 1.0935 s | 0.4545 s | 0.4156（**2.41× 加速**） |
| prefill | 1.0929 s | 0.4532 s | 0.4147（2.41×） |
| decode | 1.4361 s | 1.6191 s | 1.1274（**慢 12.7%**） |
| total | 2.5296 s | 2.0736 s | 0.8198（-18.0%） |

4B，input 1024 / outputs 16 / batch 8（15 步）：

| 指标 | CP=1 FP16 KV | CP=2 FP16 KV | CP2/CP1 |
| --- | ---: | ---: | ---: |
| TTFT | 1.5090 s | 0.7005 s | 0.4642（**2.16×**） |
| prefill | 1.5085 s | 0.6989 s | 0.4633（2.16×） |
| decode | 0.8795 s | 1.0844 s | 1.2330（**慢 23.3%**） |
| total | 2.3885 s | 1.7850 s | 0.7473（-25.3%） |

FP32 KV 模式的结论相同（prefill 2.15×/2.06×，decode 慢 17.2%/26.3%），且这一批所有组合
（CP=1/CP=2、rank0/rank1、FP32/FP16 KV）的 greedy token **逐 token 完全相同**。
完整表格、每轮原始值与复算脚本见 [`control/RESULTS.zh-CN.md`](control/RESULTS.zh-CN.md)。

### 3.2 通信在阶段里的占比（2026-11-05 profile，FP16 KV）

| 模型 | prefill ring | decode all-gather | 每层 decode 净增（CP1↔CP2 墙钟） |
| --- | ---: | ---: | ---: |
| 0.6B | 51.1 ms（prefill 的 11.3%） | 450.8 ms（decode 的 27.6%），868 次 × 73,728 B | +0.211 ms |
| 4B | 33.8 ms（prefill 的 4.8%） | 226.3 ms（decode 的 18.5%），540 次 × 147,456 B | +0.380 ms |

注意口径：profile 里的通信范围是 **NPU Event 范围**，包含 HCCL 等待、两 rank 到达差、host enqueue 间隙，
不是纯 HCCS wire time，**不能当成"删掉通信就能省这么多"**。这一点被 §3.1 的 CP=1 对照证实：
用"T_cp2 - T_cp1/2"算出的 prefill 暴露是负的（0.6B -38/-93 ms、4B -20/-55 ms），因为单卡的每卡工作集更大、
kernel 效率不同；只有 decode 的 CP=1↔CP=2 差值是可靠的净代价。

### 3.3 为什么 decode 通信贵、为什么 prefill 通信"只是带宽"

- **decode 的载荷很小**：每次 73,728/147,456 B，按实测 18.48 GB/s 只有 **4/8 µs**。但它是"每层一次"的同步：
  host 派发约 **0.18 ms/次**，锁步时设备固定开销 26–82 µs，两侧到达差可达 0.6–1.1 ms。同步次数是
  `层数 × 步数`（868/540 次），固定成本按次数累积，这才是 26–32% decode 占用的来源。
- **依赖链无法跨层合并**：`attention_local(L) → stats(L) → all-gather(L) → merge(L) → o_proj(L) → MLP(L) → …`，
  第 L+1 层的统计量在 L 层 merge 完成前不存在，"把 28 层合并成一次大 collective"不成立。
- **prefill 的 ring 是纯带宽成本**：每层传整个本地 KV 分片（batch=8 时 FP16：0.6B 32 MiB、4B 16 MiB；
  FP32 翻倍）。FP32→FP16 的 prefill 时间差 54.95/34.73 ms 与 ring Event 范围差 53.01/33.49 ms 几乎相等，
  且两者都等于 `bytes/18.5GB/s`（误差 <3%），说明 **ring 时间就是链路传输时间**，减半载荷近似 1:1 缩短 TTFT。
  旧实现"算完才提交并立即 wait"让它 100% 暴露；重叠则用本地 attention 计算把它盖住（实测能盖住约 2/3）。

### 3.4 纯 HCCL 微基准的归因（本轮独立测量，卡 1/6）

| 量 | 0.6B | 4B | 结论 |
| --- | ---: | ---: | --- |
| decode 每次 all-gather 纯 HCCL（73/147 KB，Event 中位） | 0.156 ms | 0.156 ms | **载荷翻倍耗时不变 → 延迟受限** |
| decode 每次 all-gather（868 连续口径） | 0.110 ms | 0.116 ms | 每次约 0.11 ms 是固定开销 |
| in-situ decode all-gather 暴露（11-05 profile） | 0.577 ms/层 | 0.419 ms/层 | 纯 HCCL 只占 27% / 37% |
| prefill ring 纯 HCCL（同载荷外推） | ~1.80 ms/层 | ~0.90 ms/层 | in-situ 的 97–99%（带宽受限） |
| async 重叠（gather+0.5 ms matmul） | 41% | — | 每迭代 wait 后相对顺序只省 1.8% |
| AIV 对 868 连续 all-gather | 0.110→0.075 ms | — | 但 CP 模型级无收益（实测，见 4.3） |

**归因结论**：**decode 和 prefill 的通信性质完全不同**。decode 的 0.577/0.419 ms/层暴露中纯 HCCL 只占 27%/37%，
其余 73%/63% 是两 rank 到达差与 host 间隙 → 减载荷无用，要消除"每层同步"（§4.2）或压固定开销；
prefill ring 则 97–99% 是链路时间 → 减字节（FP16/FP8）和重叠都直接有效。本轮 FP32→FP16 的 TTFT 收益
（0.6B +10.8%、4B +4.9%，见 §3.5/新报告）正是 prefill ring 减半的 1:1 体现。微基准报告见
[`micro/RESULTS.zh-CN.md`](micro/RESULTS.zh-CN.md)（文首有对 ring 归因的修正说明）。

### 3.5 CP 内部 FP32 vs FP16：通信影响有多大（专门报告）

用户关心的"同一 CP 设置下 FP32 vs FP16"完整分析见
[`REPORT-CP-fp32-vs-fp16.zh-CN.md`](REPORT-CP-fp32-vs-fp16.zh-CN.md)。一句话结论：
FP32→FP16 使 prefill ring 载荷与时间精确减半（0.6B 104.1→51.0 ms、4B 67.3→33.8 ms），
TTFT 近似 1:1 下降（0.6B **-10.8%**、4B **-4.7%**；0.6B 输出 2/8/32 的 Total 收益 +9.97%/+8.47%/+2.03%）；
但 **decode 完全不受益**（统计量仍 FP32，字节数与 KV 精度无关），所以精度只治 prefill。
同会话 2×2 矩阵显示：FP16 单独 -11.0% TTFT、ring 重叠单独 -13.2%，合用 -17.7%（0.6B）；
重叠盖住约 60–68% 的 ring 线速时间，两者部分叠加。

### 3.6 器件时间占比（Ascend Profiler 实测）

新增的 NPU 器件级 profile 见 [`hardware-profile/REPORT.zh-CN.md`](hardware-profile/REPORT.zh-CN.md)。一句话结论：
- **prefill 是计算密集型**：设备时间 460 ms 中 Computing 87.3%（其中 AI Vector 45.8%、AI Cube 34.5%）、
  HCCL 通信器件 11.2%（51.5 ms，与软件 Event 的 51.0 ms 吻合）、设备空转 1.5%。
- **decode 不是计算密集型**：每步约 57.9 ms（未开 profiler 参考）中，器件忙碌计算约 25.2 ms（43.5%，
  其中融合 attention kernel 15.3 ms）、HCCL 引擎只 3.3 ms（5.8%）、设备空转/等待约 29.4 ms（50.7%）。
  软件口径的"all-gather 32.1%"里有一大半是等对端的设备空转（约 11.3 ms/步），不是通信器件忙碌。
- **多 batch 补充（batch=1/8/32）**：decode 的设备计算占比从 17.6% → 43.8% → **95.0%**，
  空转/等待从 82.4% → 56.2% → **5.0%**；每请求步长从 55.0 ms → 7.2 ms → **2.36 ms**。
  机制不是"请求间互相填充"（当前每层只有一次覆盖整 batch 的 all-gather），而是固定同步/host 成本被计算摊薄；
  batch 足够大时 decode 变成计算受限，通信影响自然被压小。详见硬件报告 §6。
- 优化含义：prefill 先打 Vector 小算子（native fused prefill）与 ring 重叠；decode 先消除每层同步 + 图执行，
  继续压通信字节对 decode 帮助有限；对吞吐场景，最直接的手段是增大 batch 直到 decode 计算受限。

### 3.7 多 batch 下的量化收益（FP32 KV vs FP16 KV）

新建 [`quant-batch/REPORT.zh-CN.md`](quant-batch/REPORT.zh-CN.md)。同一 CP=2/0.6B/2K 形状，batch=1/8/32/64 的
FP32 KV vs FP16 KV 实测（2 轮、反转精度顺序、token 全一致）：
- **batch=1**：FP16 反而慢（TTFT +2.83%，Total +2.36%）——ring 太小，Cast/打包固定开销盖过通信节省；
- **batch=8**：TTFT -10.94%，decode 噪声内（同日另一对照组仅 -1.2%），Total 无法下结论；
- **batch=32**：TTFT -9.26%、decode -6.63%、Total **-7.89%**；
- **batch=64**：TTFT -9.47%、decode -8.04%、Total **-8.76%**；每请求 Total 145.0→132.3 ms。
设备级证据（batch=32）：prefill 的 HCCL 器件 464.3→231.8 ms（精确减半，计算不变）；decode 的 attention
MIX_AIC 66.14→59.79 ms/步（-9.6%，KV 读字节减半），而 all-gather 统计量仍是 FP32、通信不变。
结论：**量化在多请求/大 batch 下收益显著变好，且不再只省 prefill——大 batch 的 decode 变成访存受限，
KV 量化才落到关键路径上；单请求时量化不划算。**

### 3.8 输出长度临界点（CP 什么时候不再划算）

用 control 数据换算：CP=2 总时间开始劣于 CP=1 的临界输出长度约为
**0.6B 76（FP32 KV）/109（FP16 KV）token，4B 50/60 token**。也就是说 CP=2 只适合"prefill 主导"的请求；
输出越长，decode 的每步代价越会吃掉 prefill 收益。

---

## 4. 解决方案（按优先级）

### 4.1 P0-1：prefill ring 与计算重叠 —— 已实现、已实测

**改法**（`ascend/context_parallel_overlap/experiment.py`，新增 `--ring-overlap`，默认关闭）：

```python
for hop in range(self.world):
    if hop + 1 < self.world and self.args.ring_overlap:
        receive = buffers[hop % len(buffers)]
        pending = dist.batch_isend_irecv([... isend current ..., ... irecv receive ...])  # 计算前提交
    ...本 hop 的 KV tile Cast + FP32 attention（旧实现正是在这里算完后才提交）...
    if receive is not None:
        with self.measure("kv_ring_communication"):
            for request in pending: request.wait()   # 只等残余
        current = receive
```

**结果**（0.6B/2048/b8，FP16 KV，两轮，配对 run）：

| 指标 | 控制 | ring 重叠 |
| --- | ---: | ---: |
| `prefill.kv_ring_communication`（Event 范围） | 51.87 ms | **0.01 ms** |
| TTFT（communication profile 配对） | 455.5 ms | **420.8 ms（-7.62%）** |
| TTFT（无 profiler 配对） | 454.8 ms | **419.9 ms（-7.68%）** |
| 4B/1024 TTFT | 700.3 ms | **682.1 ms（-2.61%）** |
| 4B/8192 TTFT（长上下文） | 14887.8 ms | **14667.3 ms（-220.5 ms，-1.48%）** |

- 4B/8192 每次请求每 rank 的 ring 字节为 4.83 GB，按线速约 245–261 ms；实测省 220 ms，即 **~85–90% 被隐藏**。
- token 与单卡 FP32 参考逐 token 相同，`last_logits_max_abs_diff` 与对照完全一致 → 纯调度变化、零精度影响。
- 机制：torch_npu 的 HCCL P2P 在独立 HCCL stream 上执行，提交即返回，主 stream 只在显式 `wait()` 处建立依赖，
  所以"先提交、再算、最后等残余"就是真重叠；**不需要**再自己建 comm_stream（但评价必须看 TTFT，
  只看通信范围会误判成"计时迁移"）。
- 剩余可恢复空间：0.6B 51.87 ms 中拿到约 35 ms（67%），其余是 host enqueue 与到达差，本就不全在关键路径；
  要再往下压需要 side-stream 状态机/把 wait 下沉到下一层（P1）。
- 绝对收益随上下文增长（0.6B/2K -35 ms、4B/8K -220 ms），**长上下文是最有价值的场景**；相对收益取决于
  prefill 计算占比（8K 4B 的 FP32 prefill 14.9 s，ring 只占 1.7%）。

复现与完整数据：[`overlap/REPORT.zh-CN.md`](overlap/REPORT.zh-CN.md)、`overlap/metrics.json`、
`overlap/scripts/*.sh`。建议合入正式 CP 路径（默认开启或按 shape 开关），并在 8192/32K 上复测。

### 4.2 P0-2：decode 全量 KV 复制 —— 下一件最该做的事（未实现，收益已由对照给出）

**思路**：prefill 的 ring 本来就把每个 rank 的 KV 分片发给所有对端；当前实现收下、用完就丢。
如果把这些分片按"全局位置"写进一块全量 KV 副本，**prefill 结束后每卡就拥有完整上下文**，
decode 的 attention 直接在本地全量 KV 上算 → 每层 all-gather + merge 全部消失，decode 等价于 CP=1。
它**不新增任何通信字节**（只是把已经传过的数据留下来），代价是每卡 KV 内存翻倍。

- **收益上限**（CP=1 对照实测）：0.6B decode 从 1.6191 s 回到约 1.4361 s（-11.3%），
  4B 从 1.0844 s 回到约 0.8795 s（-18.9%）；折合整请求约 **-8.8% / -11.5%**。
  这是"上界"——还要加上把分片写入全局位置的一次性拷贝（本批 2–4 ms/请求量级）。
  另一个独立口径来自 HCCL 微基准：直接消掉 11-05 FP32 decode 的等待后，0.6B/4B 分别为 **-22.3%/-14.4%**；
  两个口径都指向同一量级但不能相加：CP=1 对照是"CP=2 回到 CP=1"（含 CP=1 更重的全量 attention），
  微基准的"消等待"没有把 attention 变重的代价算进去，且基于 11-05 的 FP32 数据（当天 0.6B decode 比本轮慢约 9%）。
- **内存公式**：`M = B × (L + outputs) × layers × 2 × kv_heads × head_dim × bytes`
  （本实验两个模型都是 `kv_heads=8, head_dim=128`，FP16 每 token 约 112/144 KiB）。
  4B/B8/1K 约 1.13 GiB；4B/B8/32K 约 36 GiB（需要 FP8 压缩副本或回收本地分片）；
  128K 级别不可行，除非引入 PSP-KV 的 FP8/FP4 存储副本。
- **实现要点**：`CPLayer` 按全局位置分配 capacity；ring 的接收直接落到全局位置（zigzag 每 rank 两段，
  可以 2 个 P2P 代替打包拷贝，顺便省掉 `kv_pack`）；decode 的 `world==1` 分支即可复用（`experiment.py:240`）。
- **风险**：每卡 KV 容量翻倍；上下文 >2048 时 attention 页数/寻址变化；与"ring 只发对端需要的 key"裁剪互斥。
- **工作量**：约 2–4 人日（含正确性、长上下文与内存评估）。

### 4.3 P0-3：低风险运行时/HCCL 旋钮（零代码，先 A/B 再决定）

- `HCCL_OP_EXPANSION_MODE=AIV`：把 all-gather 的通信调度从 AI CPU 换到 Vector core，针对小消息固定开销；
  `libhccl` 支持列表包含 allgather。未实测，需 token 一致性 A/B。
- `CPU_AFFINITY_CONF=1`：把 rank 线程绑到所属卡 NUMA（NPU4: 0–23，NPU7: 48–71），直接针对 0.18 ms host 启动与
  0.6–1.1 ms 到达差；vllm-ascend 调优文档称对 CPU 瓶颈模型有明显改善。
- `TASK_QUEUE_ENABLE=2`（镜像默认 1）、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（多流/图执行前置）。
- **本轮已实测两项、均无收益**：① decode all-gather 改 `async_op=True` + 立即 wait：0.6B +0.22%、4B +17.1%
  （微基准里异步入队 host 0.0455 ms vs 同步 0.16 ms，但模型级被设备执行掩盖，4B 反而更慢）；
  ② `HCCL_OP_EXPANSION_MODE=AIV`：TTFT 持平（+0.04%/+0.32%），decode +3.0%/+6.7%。
  结论：decode 的瓶颈是"每层同步一次"的协议结构，不是 host 提交方式或 HCCL 算法选择。
- 先做 `--reuse-buffers` + `splits=min(splits, pages)` 这类零风险小项（预估 0.3–0.7%）。
- **不要**默认开 `HCCL_DETERMINISTIC=1`（可能变慢）、不要为提速调小超时。

### 4.4 P1：图执行与卡内优化

- **ACL graph 捕获 decode step**：每次 all-gather 的 host 时间 0.18 ms × 28/36 层 ≈ 5.0/6.5 ms/step，
  占 0.6B/4B decode step 的 9.7%/9.0%；图执行是唯一能系统性回收这笔 host 成本的手段。
  前置条件是 4.3 的缓冲复用；原生 decode kernel 已为图回放设计（每层回放清零计数器）。
  风险是 HCCL 捕获、流预算、KV 写入语义；P1。
- **prefill 参数**：`query_tile=256`、`kv_tile=4096`、`splits=4` 未针对短分片扫参；
  2K CP=2 时每卡本地约 1K token，`splits=4 × tile=2048` 会出空 split，扫参预计再拿 prefill 的 5–15%。
- **native fused prefill**：把 Torch tiled BMM/online softmax 换成原生 kernel；收益大但工作量大（~1 月），
  4B 的 MLP 已占 prefill 约 47%，要按 Amdahl 折减。
- **PD 分离**（prefill CP + decode 单卡/独立实例）：单请求 decode 的收益与 4.2 相同，真正的价值在多请求吞吐
  （本实验是同一 prompt 复制 batch，无法量化吞吐）；需要调度器与 KV 换卡（82–114 ms 量级）。P1/P2。

### 4.5 已否决 / 不推荐

| 方案 | 结论 |
| --- | --- |
| 统计量 FP16/BF16 压缩（`--stats-fp16`） | **实测负收益**：decode 1646.9→1884.8 ms（+14.4%）；wire 只省 1.7–2.2 ms/请求（≤0.12%），却每层多 2 个 Cast kernel；且 max/denominator 到 FP16 有溢出与 ~6% 权重偏置风险。除非原生 kernel 直接产出/消费 FP16（且 batch 更大），否则不做 |
| 按 head 组/微批切分让 gather 与计算重叠 | 集合通信次数 ×2、启动成本 ×2，可隐藏量只有 ~0.3 ms/层，预期净收益 ≈0 或负；应在图执行落地后再评估 |
| 不做 ring 重叠而只压缩 ring 字节（FP8 ring） | 与重叠不叠加：重叠已把暴露压到 ~0，再省字节意义有限；FP8 transport 还会引入精度问题 |
| decode all-gather 改 async 提交 | 实测无收益（0.6B +0.22%、4B +17.1%），同步路径的 host 成本已被设备执行掩盖，见 4.3 |
| `HCCL_OP_EXPANSION_MODE=AIV` | 微基准里 868 连续 all-gather 0.110→0.070 ms，但模型级 TTFT 持平、decode +3.0%/+6.7%；不作默认 |

完整 A/B 数据见 [`overlap/REPORT.zh-CN.md`](overlap/REPORT.zh-CN.md) §9。

---

## 5. 怎么选（给实际部署的决策表）

| 场景 | 建议 |
| --- | --- |
| 长输入、短输出（TTFT 主导，如 RAG/摘要/批处理） | CP=2 + ring 重叠（已实测 prefill 2.05–2.41×，TTFT 再 -1.5%～-7.7%） |
| 长输出（decode 主导，如自由生成/Agent） | CP=1，或 prefill CP + decode 单卡/PD；输出超过 ~50–109 token 后 CP=2 总时间反超 |
| 上下文极长、KV 内存是硬约束 | CP + PSP-KV 压缩（FP8/FP4）是唯一可行方向；全量 KV 复制只在 32K 以内、或用压缩副本 |
| 当前实验脚本 → 生产 vLLM | 还缺 continuous batching/调度器接入；本报告的 CP 数据不能直接当 HTTP 服务性能 |

---

## 6. 测量口径与注意事项

- 所有延迟都是**请求时间**，不含模型加载、HCCL 初始化与 warmup；每轮取 total 最慢 rank，再对两轮取均值。
- profile 范围 ≠ 可加时间：Event 范围含等待/enqueue，CP=1 对照证明 prefill 的加性模型会高估 CP=1/2。
- decode 对共享宿主机负载极敏感：本轮轮间最大波动 17.4%，长上下文 ring run 甚至出现一轮 +78% 的离群；
  **结论必须用配对/多轮口径**，方向（CP=2 decode 更慢）在最保守配对下仍成立（1.087–1.193×）。
- 本轮期间 NPU 0/1 有并行的 HCCL 微基准，decode 数字受影响；prefill/TTFT 数字在两个独立 run pair 中复现。
- 统计力有限：每配置 2 轮、CP=2 两个 rank；CP=1 只用卡 4，未消除卡 4/7 个体差异（HCCS 健康）。
- 未实现/未验证：全量 KV 复制、`CPU_AFFINITY_CONF`/`TASK_QUEUE_ENABLE` 的 CP 级 A/B、ACL graph、8192 以外的长上下文、CP=2×2 四卡；
  AIV 与 async 提交已在 CP 级实测为无收益（见 4.3/4.5）。

---

## 7. 产物索引

| 内容 | 路径 |
| --- | --- |
| CP=1 vs CP=2 报告 + 原始四组结果 + metrics | [`control/RESULTS.zh-CN.md`](control/RESULTS.zh-CN.md)、`control/` |
| ring 重叠 / stats-FP16 A/B 报告 + 原始结果 + 复算脚本 | [`overlap/REPORT.zh-CN.md`](overlap/REPORT.zh-CN.md)、`overlap/metrics.json`、`overlap/analyze_overlap.py` |
| 优化方案清单（代码行号、公式、风险、路线图） | [`solutions.zh-CN.md`](solutions.zh-CN.md) |
| 重叠原型源码（可审计补丁） | `ascend/context_parallel_overlap/`（新增 `--ring-overlap/--stats-fp16/--reuse-buffers`） |
| HCCL 纯通信微基准（正确性、per-call、868 连续、放大、P2P、async、AIV/BUFFSIZE/ALGO 变体、0/1 卡失败日志） | `micro/`（原始结果与日志；报告见 `micro/RESULTS.zh-CN.md`） |
| 历史组件 profile | [`../2026-11-05-cp-profile/REPORT.zh-CN.md`](../2026-11-05-cp-profile/REPORT.zh-CN.md) |

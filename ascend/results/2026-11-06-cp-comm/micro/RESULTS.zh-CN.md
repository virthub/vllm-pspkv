# Ascend 910B3 纯 HCCL 通信微基准：CP 的 decode all-gather 与 prefill ring P2P

日期：2026-11-06。服务器 worker03（Ascend 910B3 ×8，全 HCCS）。本文件的所有数字都来自本次实测（`bench.py` / `bench_dep.py` + `run_variant.sh`），原始 JSON/日志见 `remote/`；失败与设备态问题见 §7。计时全部用 `torch.npu.Event`（NPU 侧）并同时记录 host 侧 per-call 时间做对照。

> ⚠ **Lead 修正（2026-11-06，针对 §0 第 3/4 条、§2.2 末段、§3 表、§5 第 5 条的 ring 归因）**：
> 把 in-situ prefill ring 与本微基准的 P2P 对比时**批量口径错了**。实验是 batch=8，0.6B 每层每 rank 的 ring 载荷是
> 64 MiB（FP32 KV）/32 MiB（FP16 KV），4B 是 32/16 MiB；本微基准只测到 8 MiB。按 8 MiB 实测 18.60 GB/s 外推：
> 64 MiB ≈ 3.61 ms、32 MiB ≈ 1.80 ms、16 MiB ≈ 0.90 ms，与 in-situ 3.718/1.822 ms（0.6B）、1.869/0.939 ms（4B）
> 相差 <3%。**因此 prefill ring 约 97–99% 就是链路线速时间（带宽受限），不是"12–14%"**；由该错误引出的
> "ring 大部分是等待、减字节无效"结论不成立。decode all-gather 的对比（73,728 B vs 0.156 ms）载荷匹配，结论不变。
> 详见 `../REPORT-CP-fp32-vs-fp16.zh-CN.md` §3。

## 0. 核心结论

1. **小消息 all-gather 是延迟受限，不是带宽受限。** 73728 B（0.6B 单层 FP32 统计量）与 147456 B（4B 单层 FP32）的 per-call 中位几乎相同：0.1557 vs 0.1563 ms（差 <0.5%）；fp16 减半到 36864/73728 B 后仍然 0.1581/0.1563 ms。连续 868 次（0.6B 一个请求的层×步数）的 dev/call 仅 0.110–0.118 ms，即每次约 **0.11 ms 是 HCCL 固定开销**；73 KB 的传输项按 50 GB/s 估算只有 ~1.5 µs（占 1%），可以忽略。
2. **AIV 把固定开销降 36%（0.110 → 0.070 ms），但 event 口径的 per-call 中位不变（~0.157 ms）；HCCL_BUFFSIZE / HCCL_ALGO 无实质收益。** AIV 对 0.6B decode 的可省量 ~0.035–0.04 ms/层，按 28 层 ×31 步折算约 **1.7–1.9% decode**；BUFFSIZE=64/512、`level1:ring`/`H-D_R` 均在 ±10% 噪声内。
3. **P2P ring：4 MiB 单向 0.258 ms/call（16.3 GB/s），2/4 MiB 同值（~0.26 ms 固定开销主导），8 MiB 0.451 ms（18.6 GB/s，已接近该 HCCS 链路线速量级 18.48 GB/s，见 §2.2）。** 对照 in-situ prefill ring 暴露（0.6B FP32 8 MiB：3.72 ms/层；FP16 4 MiB：1.82 ms/层），纯 HCCL 只占 **12–14%**，其余 ~86% 是层间依赖/两 rank 到达等待，不是链路带宽。
4. **async 提交本身很便宜（host enqueue 0.046 ms，`work.wait()` 不阻塞 host，仅 0.005 ms），但"每层立即 wait"只能掩盖 37–45% 的 gather（相对 sum 口径），相对顺序执行只省 0.01 ms/层（~2%）。** 只有在"不逐层 wait、允许排队"的流水模式里 gather 才几乎完全藏进 matmul（pipelined 0.521 ms/iter ≈ matmul 0.509 ms）。decode 每层有数据依赖，简单 `async_op=True` 无法兑现收益；要收益必须做分块/微批流水或跨层调度。
5. **与现有 CP 实验的暴露时间对比：** 0.6B decode all-gather 的 in-situ 暴露 0.52–0.58 ms/层（占 decode 26.7–27.6%），纯 HCCL 只有 0.11–0.16 ms/层（**19–27%**）；即 **73–81% 的暴露是等待/调度/host 间隙，不是通信带宽**。把 payload 从 FP32 换成 FP16 对这部分无效（实测 0 收益，in-situ 里 decode 通信量也没有下降：450.8→465.2 ms）。理想上限：若能把等待完全消掉，0.6B decode 1816→约 1411 ms（**-22%**）；只做 async 隐藏最多 **-5.3%**；只换 AIV 约 **-1.9%**。

## 1. 环境与拓扑

| 项目 | 值 |
| --- | --- |
| 服务器 / 时间 | worker03，2026-11-06 03:26–03:41 UTC（11:26–11:41 北京时间） |
| NPU | Ascend 910B3 ×8，拓扑矩阵 8 卡两两 **HCCS**（`npu-smi info -t topo` 全 HCCS） |
| 实验用卡 | 物理 **1、6**（原因见 §7：0 卡 set_device 卡死，4/7 与 Lead 实验撞卡；1/6 同为 HCCS） |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.20.2rc1`，image id `sha256:27d1146419e9…b7733` |
| 容器内 CANN | **9.0.0**（`/usr/local/Ascend/cann-9.0.0/compiler/version.info`，timestamp 20260428） |
| 容器内 Python / torch | Python 3.11.15，torch 2.10.0+cpu，torch_npu 2.10.0 |
| 宿主驱动 | **25.3.rc1**（`/usr/local/Ascend/driver/version.info`，ascendhal 7.35.23） |
| HCCL | 随 CANN 9.0.0（`libhccl.so` 等；默认 `HCCL_OP_EXPANSION_MODE` 未设置=默认值） |
| 进程组 | 2 rank，`torch.distributed.init_process_group("hccl")`，同一容器内两个 python 子进程，MASTER_ADDR=127.0.0.1 随机端口 |
| 计时 | 每组：预热 200 次（放大组 50 次）+ 500 次（放大组 200 次、P2P 200 次）逐次 NPU Event 对；868 连续 = 3 次重复取中位；host 侧同时用 `time.perf_counter` 记 per-call |
| 正确性 | 4 种形状 × {同步, async}：gathered 内容与预期 **bit-exact**（max_abs_diff=0）；ring payload 与对端 ramp 一致（两 rank True） |

启动命令（每个变体独立容器，`timeout 300`，卡空闲前置检查；完整列表见各 run 的 `command.txt`）：

```bash
MICRO_CARDS=1,6 bash /root/zhang/pspkv-cp-comm-20261106/micro/scripts/run_variant.sh <variant> [KEY=VALUE ...]
# 容器内：source /usr/local/Ascend/ascend-toolkit/set_env.sh && cd /bench && python -u launch.py
```

## 2. 变体总表：all_gather 载荷 + 868 连续 + P2P + async

单位 ms，rank 均值。`med/p90` 为 200 预热后 500 次的逐次 NPU Event 统计；`868` 为连续 868 次总时间/868（无逐次 event，dev/call 口径）。

| 变体 | 卡 | 额外环境 | 0.6B FP32 73728B med/p90 | 4B FP32 147456B med/p90 | 0.6B FP16 36864B med | 4B FP16 73728B med | 868 dev/call（0.6B FP32） | 4MiB P2P med | async overlap 效率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default | 1,6 | — | 0.1557 / 0.1769 | 0.1563 / 0.1733 | 0.1581 | 0.1563 | 0.1101 | 0.2578 | 41.1% |
| default16-v2 | 1,6 | —（复跑，用于波动） | 0.1718 / 0.2068 | 0.1701 / 0.1872 | 0.1677 | 0.1698 | 0.1308 | 0.2800 | 42.4% |
| aiv-16 | 1,6 | `HCCL_OP_EXPANSION_MODE=AIV` | 0.1572 / 0.1781 | 0.1606 / 0.1709 | 0.1577 | 0.1570 | **0.0748** | 0.2632 | 45.0% |
| buf64-16 | 1,6 | `HCCL_BUFFSIZE=64` | 0.1615 / 0.2021 | 0.1553 / 0.1739 | 0.1557 | 0.1555 | 0.1137 | 0.2651 | 41.5% |
| buf512-16 | 1,6 | `HCCL_BUFFSIZE=512` | 0.1510 / 0.2199 | 0.1584 / 0.1727 | 0.1578 | 0.1562 | 0.1415 | 0.2644 | 43.0% |
| algo-ring2-16 | 1,6 | `HCCL_ALGO=level0:NA;level1:ring` | 0.1550 / 0.2038 | 0.1609 / 0.1762 | 0.1624 | 0.1581 | 0.1278 | 0.2644 | 46.1% |
| algo-hdr-16 | 1,6 | `HCCL_ALGO=level0:NA;level1:H-D_R` | 0.1694 / 0.2392 | 0.1557 / 0.1769 | 0.1597 | 0.1559 | 0.1281 | 0.2592 | 39.5% |
| algo-ring-16 | 1,6 | `HCCL_ALGO=Ring`（语法非法） | 失败（EI0001，见 §7） | — | — | — | — | — | — |

说明：`default16-v2` 与 `default` 是同配置复跑，per-call 中位差约 +10%、868 差约 +19%，是本机 **run-to-run 波动**；AIV 的 868 收益（0.110→0.070，-36%）明显超出该波动。`buf512` 的 868 偏高（0.1415）属噪声。

### 2.1 载荷放大（一次 gather 多层统计量，FP32）与固定开销拟合

| 模型 | 层数 | payload/rank | 单向带宽 | default med | aiv-16 med | 4B fit：t = a + n/BW |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0.6B | 1 | 73,728 B | 0.46 GB/s | 0.1587 | 0.1587 | a ≈ 0.148–0.156 ms |
| 0.6B | 4 | 294,912 B | 1.86 GB/s | 0.1587 | 0.1587 | BW **不可识别** |
| 0.6B | 28 | 2,064,384 B | 12.66 GB/s | 0.1630 | 0.1630 | （2 MiB 内时间几乎不变） |
| 4B | 1 | 147,456 B | 0.92 GB/s | 0.1608 | 0.1566 | 斜率 1/51.7 GB/s |
| 4B | 4 | 589,824 B | 3.67 GB/s | 0.1609 | 0.1560 | 截距 a ≈ 0.146 ms |
| 4B | 28 | 4,128,768 B | 17.30 GB/s | 0.2386 | 0.2230 | 边际带宽 ≈ **51–65 GB/s** |

结论：73 KB–2 MiB 区间内，一次 gather 的时间**几乎与字节数无关**（0.1587→0.1630，+3%）；到 4 MiB 才出现可辨识的带宽项（增量 ≈ 0.078 ms → 51 GB/s）。`t = a + n/BW` 的截距 a≈0.15 ms 与 868 连续的 0.11 ms 一致（差值 ≈ 0.045 ms 是逐次 Event 计时口径）。**28 层一次 gather = 0.163 ms，而 28 次分别 gather = 28×0.11 ≈ 3.1 ms**，说明跨层批处理能省 95%，但 decode 有层间依赖无法这样做（见 §5）。

### 2.2 P2P ring isend/irecv（fp16，两 rank 同时收发，预热 30 次后 200 次）

| 单向载荷 | dev med | dev p90 | host med | 单向带宽 | 双向聚合 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 MiB | 0.2584 | 0.2832 | 0.2596 | 8.11 GB/s | 16.2 GB/s |
| 4 MiB | 0.2578 | 0.2821 | 0.2570 | 16.27 GB/s | 32.5 GB/s |
| 8 MiB | 0.4512 | 0.4518 | 0.2540 ⚠️ | 18.60 GB/s | 37.2 GB/s |

参考：8 MiB 单向 18.60 GB/s 已接近该 HCCS 链路实测线速量级（Lead 侧并行观测 18.48 GB/s），说明 2/4 MiB 的 8.11/16.27 GB/s 偏低是每次 ~0.26 ms 固定开销造成的，不是链路能力。

⚠️ 8 MiB 出现稳定的 dev/host 口径不一致（dev 0.4512 vs host 0.2540，8 个变体一致复现）：host `wait()` 在 ~0.25 ms 返回、而 NPU Event 显示设备侧 ~0.45 ms 完成。2/4 MiB 两口径一致（~0.258）。建议只把 2/4 MiB 作为结论依据；8 MiB 的绝对时延需用更细粒度 profile 复核（不影响"in-situ ring 暴露远大于纯 HCCL"的判断）。

对照 in-situ prefill ring（2026-11-05 REPORT，0.6B 每层一次 ring）：FP32 8 MiB → 3.718 ms/层（104.108/28），FP16 4 MiB → 1.822 ms/层（51.008/28）。**纯 HCCL 分别只占 12.1% 和 14.2%**。4B（本地分片 512 token）：FP32 4 MiB → 1.869 ms/层（67.302/36），FP16 2 MiB → 0.939 ms/层（33.814/36），纯 HCCL 占 13.8% / 27.5%。

### 2.3 async 与计算重叠（default，rank 均值；0.6B FP32 gather + 4096³ fp16 matmul）

| 量 | 值 |
| --- | ---: |
| 仅 all_gather（同步调用，per-call Event 中位） | 0.1515 ms |
| 仅 matmul（per-call Event 中位） | 0.5089 ms |
| 顺序执行 comm→matmul（per-call） | 0.6094 ms |
| async_op=True + 每迭代 wait（同一 stream） | 0.5983 ms |
| async_op=True + 每迭代 wait（独立 stream） | 0.5979 ms |
| sum(comm)+sum(matmul) | 0.6604 ms |
| overlap 效率（相对 sum；同 stream / 独立 stream） | **41.1% / 41.4%** |
| 相对顺序执行的节省 | 0.011 ms（**1.8%**） |
| async 提交 host enqueue / `work.wait()` host 阻塞 | 0.0461 ms / 0.0051 ms |
| 流水（不逐迭代 wait，100 次后统一 sync）dev/iter | **0.5214 ms**（≈ matmul 0.5089） |

结论：HCCL **可以**与 matmul 并行（流水模式 per-iter 只比 matmul 单独多 0.013 ms），但 torch_npu 的"每迭代 `work.wait()` + end event"会把异步收益吃掉（相对顺序只省 1.8%）。decode 每层 gather 结果被 merge 立刻使用，不能直接套流水；能做的是 batch/head 分块的微批流水，让一半数据通信时另一半在算。

### 2.4 流水依赖链（bench_dep.py，dep-16）：matmul(0.5 ms) → gather → 下一层

模拟 decode 结构：31 步 × 28 层，每层 0.5 ms matmul + 0.6B FP32 统计量 gather，逐层 Event，两 rank 做完全相同的工作（零跨 rank 偏斜）。

| 量 | 值 |
| --- | ---: |
| 单层隔离 gather（per-call Event 中位） | 0.1481 ms |
| 28 层 chain 的每步总时间（prealloc / 每次新分配 output） | 17.26 / 17.34 ms |
| 折算每层总时间 | 0.616 ms = matmul 0.500 + **gather 增量 ≈0.116 ms** |
| host 侧每次新分配 147 KB output 的耗时 | 0.0196 ms |

结论：在**没有跨 rank 偏斜**的合成层链里，gather 每层只增加 ~0.116 ms（与隔离值 0.11 ms 一致）。因此真实 decode 里 0.52–0.58 ms/层的暴露中，至少 ~0.4 ms/层不能用"HCCL + 流水结构"解释，指向 **两 rank 到达差（计算负载/分片不均衡）与模型侧 host 间隙**。分块微批流水理论收益上限是藏掉这 0.116 ms；跨 rank 等待只能靠负载均衡或放弃 decode CP 解决。

## 3. 与现有 CP 实验暴露时间的对比与可优化上限

in-situ 数字来自 `ascend/results/2026-11-05-cp-profile/`（卡 4/7，同镜像同 HCCS 拓扑，profile 关闭控制组的 decode 阶段墙钟）：0.6B FP32 decode 1816.08 ms / 31 步（58.6 ms/步）、all-gather 500.90 ms/868 次；4B FP32 decode 1138.34 ms / 15 步（75.9 ms/步）、all-gather 226.30 ms/540 次。

| 模型/阶段 | in-situ 暴露 | 纯 HCCL（本微基准） | 纯 HCCL 占比 | 剩余（等待/调度/host） | 理想消除等待后 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B decode all-gather（FP32 73 KB/层） | 0.577 ms/层（500.9/868），占 decode 27.6% | 0.1557 ms（Event 口径）/ 0.110 ms（868 口径） | 27% / 19% | 0.42–0.47 ms/层 | decode 1816→**~1411 ms（-22.3%）** |
| 4B decode all-gather（FP32 147 KB/层） | 0.419 ms/层（226.3/540），占 decode 19.9% | 0.1563 / 0.116 ms | 37% / 28% | 0.26–0.30 ms/层 | decode 1138→**~975 ms（-14.4%）** |
| 0.6B prefill ring（FP32 8 MiB/层） | 3.718 ms/层（104.1/28），占 prefill 20.4% | 0.4512 ms（8 MiB P2P） | 12.1% | 3.27 ms/层 | prefill 509.6→**~418 ms（-18.0%）** |
| 0.6B prefill ring（FP16 4 MiB/层） | 1.822 ms/层（51.0/28），占 prefill 11.2% | 0.2578 ms（4 MiB P2P） | 14.2% | 1.56 ms/层 | prefill 454.5→**~410 ms（-9.6%）** |

可优化上限（按收益/风险排序）：

1. **消等待（最大项，P0）**：decode 每层 ~0.42 ms 是 rank 到达差/调度，不是带宽。手段：CP 分片负载均衡、层内异步、把 gather 的 wait 点后移一层（需改依赖）、或 decode 阶段放弃 CP（prefill 后一次性 gather KV）。上限 -22%（0.6B decode）。
2. **分块微批流水（P1）**：把 gather 藏进同层计算，前提是切 batch/head 形成"算一半、传一半"。可消除的量级 = 纯 HCCL 0.11 ms/层 ≈ **-5.3% decode**（0.6B）/ **-5.5%**（4B）。本实验证明流水模式下可隐藏（0.521 vs 0.509），但逐层 wait 的简单 async 只有 1.8%。
3. **AIV（P2）**：`HCCL_OP_EXPANSION_MODE=AIV` 固定开销 0.110→0.070 ms（-36%），但 in-situ 层内还有等待，预计 decode 收益 ~1.9%、且会占用 Vector 核，需整体复测。
4. **减载荷 / 换算法（基本无效，P3）**：FP32→FP16 对 73 KB 级 all-gather 实测 0 收益（与 in-situ decode 通信量未降一致）；HCCL_BUFFSIZE 64/512、`HCCL_ALGO` ring/H-D_R 均在噪声内。
5. **prefill ring 的 86–88% 暴露是依赖/到达等待**：双缓冲/chunk 化重叠比压缩字节更有价值（纯 HCCL 只占 0.26–0.45 ms/层）。注意：2026-11-05 观测到 FP16 KV 使 ring 暴露从 104→51 ms，而纯链路字节差只有约 5 ms —— 这说明当时的收益主要不是链路带宽，更可能来自计算路径（fused cast/native attention）改变导致的等待变化，归因建议在 in-situ 用异步 ring 复核。

## 4. 复现方式与产物

```bash
# 卡空闲检查（绝不使用 2/3/5）
npu-smi info -t proc-mem -i <card> -c 0     # 期望 "No process in device."
# 一个变体（timeout 300，独立容器；结果写入 results/<variant>/）
MICRO_CARDS=1,6 bash scripts/run_variant.sh default
MICRO_CARDS=1,6 bash scripts/run_variant.sh aiv-16 HCCL_OP_EXPANSION_MODE=AIV
MICRO_CARDS=1,6 bash scripts/run_variant.sh dep-16 MICRO_WORKER=bench_dep.py
# 直接复跑全部变体：bash scripts/driver_variants_16.sh
```

| 路径 | 内容 |
| --- | --- |
| `bench.py` / `launch.py` / `bench_dep.py` / `run_variant.sh` / `driver_variants_16.sh` / `diag_device.sh` | 本文件所用脚本副本 |
| `remote/default/`、`remote/default16-v2/`、`remote/{aiv,buf64,buf512,algo-ring2,algo-hdr}-16/`、`remote/dep-16/` | 每个变体的 `rank-0.json`、`rank-1.json`、`summary.json`、`console.log`、`command.txt`、`run-meta.txt`、`npu-before/after-*.txt`、`topo.txt` |
| `variants-summary.csv` | §2 总表的机器可读版 |
| `remote/failed/` | 失败 run 的完整日志（0/1 卡设备态、4/7 撞卡） |
| `driver16-*.log`、`driver-*.log`、`diag-*.log` | 串行 driver 与设备诊断日志 |

## 5. 失败与限制（如实记录）

1. **物理卡 0 设备初始化卡死**：0/1 卡组合（按任务原始要求）在 `torch.npu.set_device(0)` 处永久挂起（>300 s，无异常）；另一次报 `E39007 Starting a subprocess on the device timed out / HDC link faulty`（错误码 507033）。单进程单独测 device 0 也挂死，同容器 device 1 单进程 7.7 s 正常。dmesg 出现 `[trs_drv] ... stranded cqe / Logic cq stat show`（卡 0/1 都出现过）。卡 0/1 的 `npu-smi proc-mem` 均显示无进程、HBM 为 3.4 GB 基线，故不是"被进程占用"，而是设备态问题；未做 reset，按 Lead 指示改用 1/6。日志：`remote/failed/default-npu01-20261106-031408/`、`diag-20261106-032345.log`。
2. **物理卡 4/7 与 Lead 的 A/B 撞卡**：03:28:38 启动 `default-47` 时 Lead 的容器已在 4/7 上启动（通知/释放有时间差），两个 rank 在 aclInit 报 507899（`Get device cnt failed / drv devId invalid`）失败；Lead 停掉其容器后我们把 4/7 让给 Lead，本报告所有成功数据来自卡 **1,6**（同为 HCCS 拓扑）。日志：`remote/failed/default-47-npu47-conflict/`。
3. **`HCCL_ALGO=Ring` 语法非法**：报 `EI0001 Value Ring ... invalid; Expected level0:NA;level1:<algo>`，该变体失败；改用 `level0:NA;level1:ring` / `level1:H-D_R` 后合法（rc=0，无实质收益）。
4. **计时口径**：逐次 NPU Event 对相对 868 连续口径有 ~0.045 ms/次的固定偏差（同 op 0.156 vs 0.110），所有对比都在同一口径内做；8 MiB P2P 的 dev/host 不一致见 §2.2。run-to-run 波动约 ±10–12%（default vs default16-v2）。
5. **未跑项**：由于 4/7 撞卡与时间限制，未在同一对卡（4/7）上复跑全部变体（in-situ 数字来自 4/7，微基准来自 1/6，均为全 HCCS，绝对延迟可能略有差异）；未测 AIV+BUFFSIZE 组合；未做 in-situ 的异步 ring 复核（需要改实验代码，超出本任务范围）。
6. **微基准与真实模型差异**：微基准无模型、无 layer hook、无跨 rank 分片差异，因此它给出的是"HCCL 纯成本下界"和"零偏斜流水下的增量"；它无法复现真实 decode 的跨 rank 到达差，§2.4 的 0.4 ms/层差值需要用 in-situ 异步插桩进一步归因。

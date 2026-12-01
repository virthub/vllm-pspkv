# CP 通信优化原型 A/B：prefill ring 重叠与 decode 统计量 FP16 传输

日期：2026-11-06。服务器 worker03，Ascend 910B3，物理 NPU 4、7（HCCS）。模型 Qwen3-0.6B / Qwen3-4B-Instruct-2507，
计算恒为严格 FP32（`allow_hf32=False`），KV 只改变存储/传输精度。所有 run 使用完整形状 warmup、两轮正式测量，
输出 token 与单卡 FP32 参考逐 token 相同。

本目录是**独立诊断副本**：源码从 `ascend/context_parallel_profile/` 复制后修改，新增三个默认关闭的开关，
旧实验入口、旧 assets 与历史结果均未改动。对照组是同一份新代码的默认路径（与 11-05 profile 源码逐行等价，
只是通信 post/wait 位置重构后默认路径行为不变）。

## 结论

1. **prefill KV ring 与本地 attention 重叠是有效的**：`--ring-overlap` 把每层 `isend/irecv` 从"计算后提交并等待"
   改成"计算前提交、计算后只等残余"。通信采样中暴露的 ring 时间从 **51.87 ms 降到 0.01 ms**（0.6B，28 层 × 全量计时），
   0.6B TTFT 从 **454.8/455.5 ms 降到 419.9/420.8 ms（-34.7 ~ -36.7 ms，-7.6% ~ -8.0%）**，
   两个独立 run pair（有/无 profiler）结果一致。4B 1024 输入 TTFT 从 700.3 ms 降到 682.1 ms（-2.6%）。
2. **数值没有变化**：ring 重叠后生成 token 与对照逐 token 相同，且与单卡 FP32 参考的
   `last_logits_max_abs_diff` 完全相同（0.009143352508544922），说明只是调度变化、不是数值重排。
3. **decode 统计量用 torch 层 FP16 传输是负收益**：`--stats-fp16` 把 all-gather 载荷减半（73,728 → 36,864 B/层），
   但每层多出 2 个 `to(dtype)` kernel，decode 反而慢 **+14.4%**（1646.9 → 1884.8 ms），
   token 仍与参考一致（logits 最大误差从 0.009143 增到 0.010909）。
   结论：**载荷压缩必须由原生 kernel 直接产出/消费 FP16 统计量，不能在 Python 层加 Cast**；
   该方向的收益上限还需要 HCCL 微基准给出（见 `../micro/`）。
4. **decode 的 CP 通信不能靠"重叠"解决**：每层 all-gather 位于 attention 输出与 o_proj 之间，没有可重叠的独立计算；
   要降低 decode 代价只能走"减少调用/降低固定开销/结构性方案（prefill CP + decode 单卡、KV 复制）"。

## 1. 改动

源码：`ascend/context_parallel_overlap/`（从 `ascend/context_parallel_profile/` 复制）。
补丁只动 `experiment.py`，其余文件未改（sha256 与 profile 版相同）。

| 开关 | 作用 | 默认 |
| --- | --- | --- |
| `--ring-overlap` | prefill 每 hop 计算前先 `batch_isend_irecv`，计算结束只 `wait()` 残余；`min(2, world-1)` 双缓冲保持不变（world=2 用 1 个接收缓冲，无覆盖冲突） | 关闭 |
| `--stats-fp16` | decode 统计量 `statistics → fp16 → all_gather → fp32 → merge`，只用于验证载荷效应 | 关闭 |
| `--reuse-buffers` | 复用 decode 的 statistics/gathered 缓冲，避免每层 `torch.empty` | 关闭 |

ring 重叠的关键代码（`experiment.py` 的 `Runtime.ring_prefill`）：

```python
pending = None
for hop in range(self.world):
    if hop + 1 < self.world and self.args.ring_overlap:
        receive = buffers[hop % len(buffers)]
        with self.measure("kv_ring_launch"):        # communication 级采样不记录该范围
            pending = dist.batch_isend_irecv([...isend current..., ...irecv receive...])
    ...本 hop 的 tile Cast 与 FP32 attention 计算...
    if receive is not None:
        with self.measure("kv_ring_communication"):  # 只统计残余等待
            for request in pending: request.wait()
        current = receive
```

与旧实现的差别只有顺序：旧代码在整层计算结束后才 `batch_isend_irecv + wait`（通信完全暴露），
新代码先提交再计算、最后等待。缓冲、环向、zigzag 分区、因果 mask 与 online softmax 全部不变。

## 2. 正式延迟（无 profiler，FP16 KV，两轮均值、每轮取最慢 rank）

| run | TTFT ms | prefill ms | decode ms | total ms |
| --- | ---: | ---: | ---: | ---: |
| 0.6B 控制（默认路径） | 454.8 | 453.5 | 1674.3 | 2129.1 |
| 0.6B `--ring-overlap` | **419.9** | **417.3** | 1831.2* | 2251.1* |
| 0.6B 控制 + communication profile | 455.5 | 454.0 | 1646.9 | 2102.5 |
| 0.6B `--ring-overlap` + communication profile | **420.8** | **417.8** | 1659.3 | 2080.1 |
| 0.6B `--stats-fp16 --reuse-buffers` | 454.4 | 452.8 | **1884.8** | 2339.2 |
| 4B 控制 | 700.3 | 698.9 | 1074.6 | 1774.9 |
| 4B `--ring-overlap` | **682.1** | **680.7** | 1059.9 | 1742.0 |

\* 该行 decode 比控制慢 9.37% 是**无关噪声**：本次改动不触碰 decode 代码，且时间相邻的另一组配对
（profiled：1646.9 → 1659.3 ms，+0.75%）几乎相同。decode 是"每层小 collective + 单 token 计算"形态，
对共享宿主机负载最敏感；本轮期间 11:14–11:18 另有 HCCL 微基准在 NPU 0/1 上运行，
0.6B 的 decode 轮间/run 间波动可达 ±10%。prefill/TTFT 在所有 4 个 0.6B run 中高度稳定。

派生量：

| 对照 | TTFT 变化 | prefill 变化 | decode 变化 |
| --- | ---: | ---: | ---: |
| 06b ring vs control | -34.9 ms（-7.68%） | -36.2 ms（-7.99%） | +156.9 ms（噪声，见上） |
| 06b ring-comm vs control-comm | -34.7 ms（-7.62%） | -36.2 ms（-7.98%） | +12.4 ms（+0.75%，噪声） |
| 4b ring vs control | -18.2 ms（-2.61%） | -18.2 ms（-2.61%） | -14.7 ms（-1.36%） |

## 3. 通信范围实测：暴露时间被吃掉

`--profile-level communication --profile-stride 8` 只给 KV ring 与 decode all-gather 计时，
0.6B 的 prefill ring 每次调用全部计时（28 次/轮），decode all-gather 每 8 次采样 1 次后外推。
下表是 `rank-*.json` 的 `profile_ms` 均值（两 rank、两轮；decode 为采样 109 次的总和，不是外推值）：

| 组件 | 控制 | ring 重叠 | 说明 |
| --- | ---: | ---: | --- |
| `prefill.kv_ring_communication` | **51.87 ms** | **0.01 ms** | 0.6B，28 层 × 4 个 case；重叠后只剩残余 wait |
| `decode.decode_fp32_stats_allgather` | 55.10 ms | 57.11 ms | 采样 109 次的总和（≈0.50 ms/次）；不受 ring 改动影响 |

TTFT 实际下降 34.7–36.7 ms，小于采样到的 51.87 ms 暴露范围，原因是 Event 范围还包含 host enqueue 间隙与
两 rank 到达差，这部分本来就不全在关键路径上；**能消掉的是其中约 2/3**。这与
`2026-11-05-cp-profile/REPORT.zh-CN.md` 的判断一致：组件范围不是可加性的纯 HCCL 时间。

## 4. decode 统计量 FP16 传输：负结果与原因

`--stats-fp16` 在 Python 层做 `statistics.to(fp16)`、all-gather 后再 `.to(fp32)` 交给现有 FP32 merge kernel。
每层多出 2 个 Cast kernel（28 层 × 31 步 = 868 次 → 多 1736 个 kernel），decode 反而慢 14.4%。
精度方面（0.6B，对照单卡 FP32 参考）：

| run | token 与参考一致 | `last_logits_max_abs_diff` |
| --- | --- | --- |
| 控制（FP32 统计量） | 是 | 0.009143352508544922 |
| `--stats-fp16` | 是 | 0.010908842086791992 |

所以：**"载荷减半"本身不是问题，"在 Python 层加两次 Cast"才是问题**。若要继续这条路线，必须：
1. 让 decode Cube/Vector kernel 直接写出 FP16（或 BF16）统计量，merge kernel 直接读 FP16 并在 FP32 累加；
2. 用 HCCL 纯通信微基准先量出 73,728→36,864 B 的 all-gather 到底能省多少（若单次只省 0.05 ms，
   decode 最多省 ~43 ms/请求，需先确认收益大于新增 kernel 成本）；
3. 若 batch 更大（统计量载荷随 batch 线性增长），载荷压缩的收益才会明显。

## 5. 正确性与边界

- ring 重叠后 0.6B/4B 所有 case 的生成 token 与单卡 FP32 参考逐 token 相同；0.6B 的
  `last_logits_max_abs_diff` 与控制完全相同；4B 同样一致（0.011690616607666016）。
- `--stats-fp16` token 仍与参考一致，但 logits 误差增加约 1.8e-3；不能据此宣称"量化统计量无损"。
- 本轮 ring 重叠只隐藏 **prefill** 通信；decode 的每层 all-gather 仍完全暴露，这是协议决定的（见结论 4）。
- 4B 只测 1024 输入、16 输出；0.6B 只测 2048 输入、32 输出；更长上下文下 ring 暴露占比会变化，
  但重叠机制与载荷无关（compute 与 transfer 同步增长），趋势应保持。
- 测量期间 NPU 0/1 有并行的 HCCL 微基准，宿主机为共享环境；prefill 数字（-7.6%/-2.6%）在两个独立
  run pair 中复现，decode 数字按配对 run 解释。

## 6. 复现

远程源码：`/root/zhang/pspkv-cp-comm-20261106/overlap-source/`
远程结果：`/root/zhang/pspkv-cp-comm-20261106/results/{06b-control,06b-control-comm,06b-ring,06b-ring-comm,06b-stats16,06b-combo,4b-control,4b-ring}/`
runner：`/root/zhang/pspkv-cp-comm-20261106/scripts/run_overlap_ab.sh`（本目录 `scripts/run_overlap_ab.sh` 的副本）

```bash
# 单个 run 示例（卡 4,7；结果目录必须不存在）
PSPKV_CP_CARDS=4,7 \
PSPKV_CP_ROOT=/root/zhang/pspkv-cp-profile-20261105 \
PSPKV_CP_RESULTS=/root/zhang/pspkv-cp-comm-20261106/results/your-new-dir \
bash /root/zhang/pspkv-cp-comm-20261106/overlap-source/run.sh \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 2048 --outputs 32 --batch 8 --rounds 2 --warmup-input 2048 \
  --fused-cast --fused-writer --modes fp16 --reference --ring-overlap
```

本地复算：`cd ascend/results/2026-11-06-cp-comm/overlap && ../../../.venv/bin/python analyze_overlap.py raw`
（会重算本报告 §2 的表并输出 `metrics.json`）。

## 7. 下一步

1. 把 ring 重叠合入正式 CP 路径（默认开启或按 shape 开关），并用 8192/长上下文复测收益；
2. decode 侧按 `../micro/` 的纯 HCCL 结论决定是否做原生 FP16 统计量 kernel；
3. 结构性方案（prefill CP + decode 单卡 / PD 分离）的收益上限，由 `../control/RESULTS.zh-CN.md`
   的 CP=1 vs CP=2 数据给出：decode 长输出时 CP 净负收益，临界输出约 76/109（0.6B）、50/60（4B）。

## 8. 长上下文补充：4B / 8192 输入 / batch 8（CP=2，FP16 KV）

为验证"上下文越长、ring 暴露越大、重叠收益绝对值越大"，追加一组 8192 输入的长上下文 A/B
（无 profiler、两轮、完整形状 warmup；两 rank 全部 case 的 token 逐 token 相同）：

| 指标 | control | ring 重叠 | 变化 |
| --- | ---: | ---: | ---: |
| TTFT | 14887.8 ms | **14667.3 ms** | **-220.5 ms（-1.48%）** |
| prefill | 14884.6 ms | 14569.7 ms | -314.9 ms（-2.12%） |
| decode（round0 / round1） | 1021.0 / 1057.0 ms | 982.5 / **1751.9** ms | round0 -3.8%，round1 为宿主机噪声 |

- 每次请求每 rank ring 发送 4,831,838,208 B = 36 层 × 128 MiB，按 18.48 GB/s 估算线速约 245–261 ms；
  实测 TTFT 节省 220 ms，即 **约 85–90% 的 ring 时间被藏到本地 attention 下面**。
- 相对收益从 0.6B/2K 的 -7.7% 降到 4B/8K 的 -1.5%，原因是本形状下 FP32 prefill 计算（14.9 s）远大于 ring（0.25 s），
  分母变大；**绝对节省随上下文增长**（2K 0.6B -35 ms → 8K 4B -220 ms），长上下文才是该优化最有价值的场景。
- decode 的 round1（1.75 s）是宿主机共享负载造成的离群轮次：round0（0.98 s）与 control（1.02 s）一致，
  且 ring 重叠不修改 decode 代码。该项再次说明 decode 测量的轮间波动可达 ±70%，必须用配对/多轮口径解读。

## 9. 补充负结果：async 提交 all-gather 与 HCCL AIV 模式

由 HCCL 微基准的两条线索驱动，追加了两组 CP 级 A/B（同形状、两轮、FP16 KV、`--reference`，token 均与参考一致）：

**(a) decode all-gather 改 `async_op=True` + 立即 `wait()`**（新增 `--async-allgather`）。微基准里异步入队 host 只需 0.0455 ms、
同步 host 约 0.16 ms，但模型级没有收益：

| 模型 | decode 同步 | decode 异步 | 变化 |
| --- | ---: | ---: | ---: |
| 0.6B | 1668.96 ms | 1672.70 ms | +0.22%（噪声级） |
| 4B | 1003.73 ms | 1175.61 ms | +17.1%（两轮一致，真实变慢） |

说明当前 `all_gather_into_tensor` 同步路径的 host 成本已在设备执行下被部分掩盖，再包一层 async 只是多一次 wait/调度开销；
4B 载荷更大，负收益更明显。**不建议在生产路径改 async 提交。**

**(b) 容器环境 `HCCL_OP_EXPANSION_MODE=AIV`**（run.sh 副本加 `-e`，其余不变）。微基准里 AIV 让 868 连续
all-gather 的 dev/call 从 0.110 ms 降到 0.070 ms，但模型级：

| 模型 | 默认 | AIV | 变化 |
| --- | ---: | ---: | ---: |
| 0.6B TTFT / decode | 454.80 / 1668.96 ms | 454.96 / 1719.52 ms | +0.04% / +3.0% |
| 4B TTFT / decode | 699.09 / 1003.73 ms | 701.34 / 1070.81 ms | +0.32% / +6.7% |

AIV 的收益出现在"背靠背连续 collective"的微基准里；CP decode 是"每层一次 collective + 中间夹计算"，
AIV 没有帮上忙，4B decode 反而变慢（两轮一致）。**AIV 不作为 CP 路径的默认优化，最多留作其他通信密集场景的 A/B 项。**

这两组负结果反过来支持最终判断：**decode 的问题不是 host 提交方式，也不是 HCCL 算法选择，而是"每层必须同步一次"的协议结构本身**；
要动就动结构（prefill ring 重叠已做，下一步是 decode 全量 KV 复制）。

## 10. 与 HCCL 微基准的对照（`../micro/`）

微基准在空闲卡 1/6 上测得（详见 `../micro/RESULTS.zh-CN.md` 及 `../micro/remote/default/`）：

- all_gather 73728 B 与 147456 B 的 per-call 设备中位都约 **0.153–0.158 ms**，p90 约 0.17 ms；
  **载荷翻倍不改变耗时** → 完全延迟受限。868 次连续时 dev/call 约 **0.110–0.119 ms**。
- 把 1→28 层统计量合并成一次 gather，2.06 MB 时约 0.18 ms（~11 GB/s）：**只有把调用次数降下来才有带宽收益**，
  但 decode 的层间依赖不允许跨层合并。
- P2P ring：2/4/8 MiB 分别为 **8.11/16.27/18.60 GB/s**，与 11-05 报告拟合的 18.48 GB/s 一致；
  8 MiB 已接近线速，按此外推 batch=8 实验的 32/64 MiB 载荷正好得到 1.80/3.6 ms，与 in-situ ring 1.822/3.718 ms 吻合
  → **prefill ring 是带宽受限，不是等待受限**（微基准报告文首已修正其原"12–14%"的说法）。
- async overlap：gather(0.154 ms)+matmul(0.499 ms) 的重叠只能掩盖 **37–45%** 的 gather，同 stream 与独立 stream 几乎一样
  （再次说明 torch_npu collective 在独立 HCCL stream 上执行）。
- 这些数字与 CP 现场的比例关系一致：decode 每层净增 0.211/0.380 ms > 纯 collective 0.15 ms，差额是到达差/等待/merge。


## 11. 补充：精度 × 重叠的 2×2 矩阵（同会话，回答"两种手段是否叠加"）

同会话、同卡 4/7、两轮、完整形状预热、`--reference`；每个格子的 token 都与单卡 FP32 参考逐 token 相同。
完整数据见 `raw/{06b,4b}-fp{32,16}-{base,ring}/`，脚本 `scripts/run_matrix_ab.sh`；分析见
`../../REPORT-CP-fp32-vs-fp16.zh-CN.md`。

0.6B / 2048 / 32 / b8，CP=2：

| 配置 | TTFT ms | prefill ms |
| --- | ---: | ---: |
| FP32 KV，无重叠 | 509.75 | 508.06 |
| FP32 KV + ring 重叠 | 442.61（-13.17%） | 439.50 |
| FP16 KV，无重叠 | 453.84（-10.97%） | 452.46 |
| FP16 KV + ring 重叠 | **419.70（-17.66%）** | 414.81 |

4B / 1024 / 16 / b8，CP=2：

| 配置 | TTFT ms | prefill ms |
| --- | ---: | ---: |
| FP32 KV，无重叠 | 736.15 | 734.35 |
| FP32 KV + ring 重叠 | 691.46（-6.07%） | 688.94 |
| FP16 KV，无重叠 | 701.38（-4.72%） | 699.58 |
| FP16 KV + ring 重叠 | **681.74（-7.39%）** | 680.00 |

结论：**FP16（减少 ring 字节）与 ring 重叠（把 ring 藏到计算下面）是两个独立杠杆、部分叠加**。
0.6B 的 ring 线速时间约 101.6/50.8 ms（FP32/FP16），重叠能盖住约 60–68%，残留约 1/3；
所以单独用任一项可省 55–67 ms，合用省 90 ms，而不是两者相加的 123 ms。
decode 列波动 ±6%，再次说明 KV 精度不是 decode 的杠杆：decode 的通信量由 FP32 统计量决定，与 KV 精度无关。

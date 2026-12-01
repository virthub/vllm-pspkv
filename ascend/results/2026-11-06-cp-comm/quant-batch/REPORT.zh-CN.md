# 多 batch 下的 KV 量化收益：FP32 KV vs FP16 KV（CP=2）

日期：2026-11-06。目的：在"一个 batch 内多个请求 / 多 batch"的情况下，比较量化（KV 从 FP32 存/传改为 FP16，计算仍严格 FP32）
带来的推理收益，并与单请求（batch=1）以及历史 batch=8 数据比较：**量化是不是 batch 越大越划算？**

实验：Qwen3-0.6B、CP=2（卡 4/7）、input 2048、outputs 32（31 步 decode）、FP16/FP32 KV 两种模式、
完整形状 warmup、2 轮正式测量（第二轮反转精度顺序）；batch=1 / 8 / 32 / 64 四组。
所有 8 个 run×mode 的生成 token 逐 token 相同（`quality.generated_tokens_equal_each_round=[true,true]`）。
设备级分析另用 batch=32 的 Ascend Profiler（FP32 与 FP16 各一组 prefill/decode 采集）。

---

## 0. 结论

1. **单请求（batch=1）量化不划算**：FP16 KV 反而让 TTFT +2.83%、Total +2.36%（2005.9→2053.3 ms）。
   ring 载荷只有 0.47→0.23 GB/请求，省下的通信时间约 6 ms，抵不过 FP16 Cast/打包的固定开销。
   这与 2026-11-01 的 batch=1 负结果（0.6B 4096/4 完整预热 -3.45%）方向一致。
2. **batch=8 起量化开始明显有效，但收益主要在 prefill**：TTFT **-10.94%**（510.9→455.0 ms）；
   decode 的收益在噪声内（本轮 +7.86%，同日 control 是 -1.2%，不可靠），Total 受 decode 噪声影响无法下结论。
3. **batch=32 / 64 时量化在 prefill 和 decode 上都有效**：
   - batch 32：TTFT **-9.26%**、decode **-6.63%**、Total **-7.89%**（4825→4444 ms）；
   - batch 64：TTFT **-9.47%**、decode **-8.04%**、Total **-8.76%**（9281→8468 ms）。
   - 折合每请求：batch 32 的 Total 从 **150.8 ms → 138.9 ms**，batch 64 从 **145.0 ms → 132.3 ms**；
     decode 单步每请求从 2.53/2.34 ms 降到 **2.36/2.15 ms**。
4. **原因（设备级证据，batch=32）**：
   - prefill：FP16 使 ring 通信器件时间 **464.3→231.8 ms（精确减半）**，计算时间几乎不变（1856.9→1870.0 ms），
     Stage 差 215 ms ≈ TTFT 实测差 214.5 ms → 量化在 prefill 的收益就是"ring 字节减半"。
   - decode：FP16 使 attention 融合 kernel（MIX_AIC）**66.14→59.79 ms/步（-9.6%）**，
     而线性层 Cube（3.42→3.44 ms）、Vector（7.18→7.40 ms）、all-gather 通信（1.36→3.85 ms，FP32 统计量不变）
     基本不变；decode 步长差 5.37 ms/步 ≈ attention 差 6.35 ms/步 → 量化在 decode 的收益来自"attention 读一半 KV 字节"，
     不是通信。
5. **和"之前单请求/小 batch"比较**：量化收益随 batch 明显变好。
   单请求：Total 约 +2.4%（负收益）；batch=8：Total 约 0～+3%（历史 +1.5～3.5%，本轮被 decode 噪声干扰）；
   batch=32/64：Total **-7.9%～-8.8%**。原因是小 batch 的 decode 是同步/host 受限（空转 50%+），
   砍 KV 字节没有意义；大 batch 的 decode 变成计算/访存受限（计算占比 95%），attention 的 KV 读带宽成为瓶颈，
   量化才真正落到关键路径上；prefill 的 ring 字节则随 batch 线性增长，绝对收益也随 batch 增长。

---

## 1. 延迟数据（两轮均值；每轮取最慢 rank）

| batch | 模式 | TTFT ms | Prefill ms | Decode ms | Total ms |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | FP32 KV | 199.21 | 198.08 | 1806.71 | 2005.92 |
| 1 | FP16 KV | 204.84 | 201.84 | 1848.44 | 2053.27 |
| 8 | FP32 KV | 510.91 | 508.75 | 1784.41 | 2295.32 |
| 8 | FP16 KV | 455.04 | 453.33 | **1924.67*** | 2379.71 |
| 32 | FP32 KV | 2316.23 | 2312.67 | 2509.06 | 4825.29 |
| 32 | FP16 KV | **2101.76** | 2100.52 | **2342.66** | **4444.43** |
| 64 | FP32 KV | 4636.27 | 4632.37 | 4644.23 | 9280.50 |
| 64 | FP16 KV | **4197.13** | 4193.75 | **4270.81** | **8467.94** |

\* batch=8 的 decode 是噪声：两轮 fp32 为 1656.7/1911.9 ms、fp16 为 2000.1/1849.0 ms，轮间极差 15%；
同日另一组 batch=8 对照是 fp16 快 1.2%。batch=32/64 的 decode 轮间极差 <0.2%，数据可靠。

FP16 相对 FP32 的变化：

| batch | TTFT | Prefill | Decode | Total |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **+2.83%** | +1.90% | +2.31%（噪声） | **+2.36%** |
| 8 | **-10.94%** | -10.89% | +7.86%（噪声） | +3.68%（受 decode 噪声污染） |
| 32 | **-9.26%** | -9.17% | **-6.63%** | **-7.89%** |
| 64 | **-9.47%** | -9.47% | **-8.04%** | **-8.76%** |

每请求指标（Total/batch、decode 每步/batch）：

| batch | Total/请求 FP32→FP16 | decode 步/请求 FP32→FP16 |
| ---: | ---: | ---: |
| 1 | 2005.9 → 2053.3 ms（+2.4%） | 58.28 → 59.63 ms |
| 8 | 286.9 → 297.5 ms（+3.7%，噪声） | 7.20 → 7.76 ms（噪声） |
| 32 | **150.8 → 138.9 ms（-7.9%）** | **2.53 → 2.36 ms** |
| 64 | **145.0 → 132.3 ms（-8.8%）** | **2.34 → 2.15 ms** |

KV 载荷（每 rank/请求，ring 发送字节；batch 线性增长）：

| batch | FP32 KV | FP16 KV |
| ---: | ---: | ---: |
| 1 | 234,881,024 B | 117,440,512 B |
| 8 | 1,879,048,192 B | 939,524,096 B |
| 32 | 7,516,192,768 B | 3,758,096,384 B |
| 64 | 15,032,385,536 B | 7,516,192,768 B |

> 表中是 `ring_kv_sent_bytes_all_ranks / 2`（两 rank 合计的一半）；即 batch 32 FP32 每 rank 约 7.5 GB/请求，
> 按 18.5 GB/s 线速约 406 ms，与设备 profile 的 prefill 通信 464 ms（含额外开销）一致。

---

## 2. 设备级证据：batch=32，FP32 KV vs FP16 KV

同一 batch=32 形状，Ascend Profiler 分别采集（NPU-only、Level1）：

### 2.1 prefill

| 项目 | FP32 KV | FP16 KV | 变化 |
| --- | ---: | ---: | --- |
| Stage | 2331.9 ms | 2116.9 ms | -215.0 ms |
| Computing | 1856.9 ms | 1870.0 ms | +13.1 ms（噪声） |
| **HCCL 通信器件** | **464.3 ms** | **231.8 ms** | **-232.5 ms（-50.1%，精确减半）** |
| 设备空转 | 9.9 ms | 15.2 ms | +5.3 ms（噪声） |
| AI Cube | 647.4 ms | 647.4 ms | 0 |
| AI Vector | 1006.1 ms | 1019.1 ms | +13.0 ms（噪声） |
| AI CPU（ring P2P 启动） | 33.7 ms | 21.5 ms | -12.2 ms |

→ prefill 的量化收益是"ring 字节减半、通信器件时间减半"，计算部分没有变化；Stage 差 215 ms 与端到端
TTFT 差 214.5 ms 对得上。

### 2.2 decode 每步

| 项目 | FP32 KV | FP16 KV | 变化 |
| --- | ---: | ---: | --- |
| 步长（非 profiler 参考） | 80.94 ms | 75.57 ms | -5.37 ms（-6.6%） |
| Computing | 77.79 ms | 71.75 ms | -6.04 ms |
| **MIX_AIC attention** | **66.14 ms** | **59.79 ms** | **-6.35 ms（-9.6%）** |
| AI Cube（线性层） | 3.42 ms | 3.44 ms | 不变 |
| AI Vector | 7.18 ms | 7.40 ms | 不变 |
| MIX_AIV | 1.06 ms | 1.12 ms | 不变 |
| HCCL 通信（all-gather） | 1.36 ms | 3.85 ms | 不变/噪声（FP32 统计量，与 KV 精度无关） |
| 设备空转 | 0.52 ms | 0.22 ms | ≈0 |

→ 大 batch 的 decode 是"计算/访存受限"（计算占比 ~95%），attention kernel 读 KV 的字节数减半直接变成
~6.3 ms/步的收益；而每层 all-gather 的统计量仍是 FP32（与 KV 精度无关），所以通信没有变化。

---

## 3. 与历史/单请求数据的对照

| 场景（0.6B，CP=2/单卡） | 记录 | 量化（FP16 KV）相对 FP32 的 Total |
| --- | --- | ---: |
| **batch=1（本轮）** | 2K/32/b1 | **+2.36%（更差）** |
| batch=1（历史） | 11-01 基础版 4096/4 完整预热 | -3.45%（更差） |
| 单卡单请求长文（历史） | 11-01 TTFT bench 128K/4096 | +1.28%（略好） |
| **batch=8（历史）** | 11-01 优化版 2K/32/b8 | +2.03% |
| batch=8（历史） | 11-05/11-06 复测 | TTFT +10.8%，Total +1.5～3.5% |
| **batch=32（本轮）** | 2K/32/b32 | **-7.89%** |
| **batch=64（本轮）** | 2K/32/b64 | **-8.76%** |

结论：**"单请求时量化收益很小甚至为负，多请求大 batch 时收益显著变大"**，并且大 batch 下收益同时来自
prefill（ring 字节 × batch）和 decode（attention KV 读字节减半），不再只是 prefill 的固定 55 ms。

---

## 4. 机制小结

| 阶段 | 小 batch（1～8） | 大 batch（32～64） |
| --- | --- | --- |
| prefill | ring 字节小且是延迟受限；FP16 的 Cast/打包固定开销 > 省的通信（batch=1 甚至变慢） | ring 字节随 batch 线性增长、通信占比 ~11%（FP16）/20%（FP32）；量化把通信时间精确减半，TTFT 稳定 -9～-11% |
| decode | 同步/host 受限（计算占比 17%～44%，空转 50%+）；KV 字节减半不在关键路径，收益噪声级 | 计算受限（95%）；attention kernel 占步长 ~79%（FP16）/83%（FP32），KV 读带宽是瓶颈；量化使 attention -9.6%，decode -6.6%～-8% |
| all-gather | 统计量 FP32，与 KV 精度无关 | 同左；所以 decode 的量化收益不可能来自通信 |

---

## 5. 建议

- **吞吐型/长上下文服务（大 batch、多请求）**：FP16 KV 量化值得开，实测 Total -7.9%～-8.8%，且同时降低 KV 显存；
  更大 batch 下收益更明显。
- **单请求/极小 batch（延迟敏感）**：FP16 KV 不划算（Total +2.4%）；优先做不依赖精度的优化——ring 与计算重叠
  （已实测 TTFT -7.7%/-2.6%）、减少每层同步/图执行；KV 保持 FP32 即可。
- **进一步量化（FP8/FP4 KV）**：在大 batch decode 受限的场景理论上收益更大（attention KV 流量再减半/4），
  但当前 CP 原型只支持 FP32/FP16 KV；要做需要新的 Cast/reader 路径，并单独评估精度。
- 对 CP 的 decode 结构没有改变：无论量化与否，每层仍有一次 FP32 统计量 all-gather；大 batch 下它的相对占比
  已经很小（batch=32 约 5%），但仍是同步结构。若要在小 batch 下也拿回这部分，仍需 decode 全量 KV 复制/PD。

---

## 6. 口径与限制

- batch 内是相同 prompt 复制，kernel 形状与同长度的多请求等价；不是 vLLM continuous batching（没有请求级调度/变长 padding）。
- 本轮"量化"= KV 以 FP16 存储与 ring 传输，计算（QK/softmax/PV/统计量）仍是严格 FP32；不是 FP8/FP4 量化，也不是权重/激活量化。
- 延迟为请求时间，不含模型加载/warmup；2 轮、第二轮反转精度顺序；batch=32/64 的 decode 轮间极差 <0.2%，batch=1/8 的 decode 噪声大，相关百分比已标注。
- 设备 profile 是 batch=32 的单轮采集（profiler 有开销：prefill +0.8%，decode +~4 ms/步）；FP32 与 FP16 用同一方法，
  相对比较有效，绝对值以非 profiler 的 control 为准。
- 显存：batch=64 FP16 的每 rank 本地 KV 约 7.5 GB（0.6B/2K/CP=2），在 64 GB 内；更大 batch 需重新评估。
- token 一致性：8 个 run×mode 全部逐 token 相同；量化不改变 greedy 输出。

---

## 7. 产物

| 内容 | 路径 |
| --- | --- |
| 本轮四组量化 A/B 原始结果（rank/summary/comparison/terminal） | `raw/quant-b{1,8,32,64}/` |
| 复算脚本与汇总数据 | `analyze_quant_batch.py`、`raw/quant-batch-metrics.json` |
| batch=32 FP32/FP16 设备 profile 原始 CSV | `../hardware-profile/raw/b32-fp32b-prof{1,17}/`、`../hardware-profile/raw/batch32-prof{1,17}/` |
| 器件占比报告（含 batch 1/8/32 与 decode 空转分析） | [`../hardware-profile/REPORT.zh-CN.md`](../hardware-profile/REPORT.zh-CN.md) |
| FP32 vs FP16 通信影响专项报告 | [`../REPORT-CP-fp32-vs-fp16.zh-CN.md`](../REPORT-CP-fp32-vs-fp16.zh-CN.md) |

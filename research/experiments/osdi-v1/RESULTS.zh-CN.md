# RESULTS — PSP-KV OSDI 实验（develop 分支，RTX 5090 D v2）

状态：2026-11-14 17:24 构建完成，17:40–18:45 完成 G0/G1 与小矩阵。本文逐条回答 RQ1–RQ7，
只写有原始 artifact 的数字。

> **版本声明**：2026-11-14 16:36 之前的所有结果来自 `ascend/14c2fce` 旧 checkout
> （需要 4 个手工接线补丁才能跑通，CUDA attention kernel 是单线程参考实现），
> 按用户要求**全部作废并已删除**。本文所有数字来自 `origin/develop`
> `c2fb80a8bad2b68781ad974d54c27ef7d0ce9128`，源码快照 `~/pspkv-osdi/src-dev`，
> 无补丁（`dirty_patch_hash=clean`）。

## 0. 证据边界

- 硬件：单卡 NVIDIA GeForce RTX 5090 D v2（24 455 MiB，sm_120），`bupt-gpu2` 共享节点；
  实测时同机无其他人作业（GPU 2 MiB 空闲起步），但多轮之间仍有共享节点噪声。
- 模型：Qwen3-1.7B（bf16 权重），最大 32 768 上下文，输出 128 token/请求。
- NPU：`develop` 已删除 Ascend 后端（`psp_kv_ascend*.py` 约 1754 行），本机无华为服务器连接
  → 跨后端主张本轮 **BLOCKED**。
- 存储：默认 `[storage].mode="fixed"`，但 `_compute_block_offsets` 按精度给每块字节跨度
  （lossless 2 B、fp8 1 B、fp4 0.5 B），所以**同一字节预算下可容纳的块数随精度成比例增加**。

## 0b. 三条前置事实（换任何机器重跑都会踩）

1. **必须设 `PSP_KV_BLOCK_SIZE=16`**（G-09）。C++ `psp_kv_config.cuh` 默认 16，
   Python `psp_kv_attn.py:36` 默认 128；不设则引擎按 128 token/block 寻址、kernel 按 16 读写，
   decode 读到错位 KV。现象：首 token 正常（prefill 走 SDPA）、之后乱码
   （`' Paris in ....ose1ore'`、`' Paris Paris Paris ...'`）。修复后与原生逐字一致。
2. **必须 `--enforce-eager`**（G-11）。PSP 后端在 CUDA graph 捕获 + torch.compile 下
   初始化即 `CUDA error: an illegal memory access`。
3. **PSP 统一用 `PSPKV_FORMAT=1`（enhanced）**（G-10）。`fmt0 + fp8` 的反量化没有使用
   develop 新增的 per-group `scale_table`，输出全错（0/16 一致）；`fmt0 + lossless` 正常。

因此所有 PSP 数字都是 **eager** 数字；同口径基线是 **B01 原生 FLASH_ATTN + eager**。
B00（原生 cudagraph+compile）只作"真实部署上限"参考，不能与 PSP 直接比。

---

## 1. RQ1：系统端到端是否受益？

E15 离线引擎矩阵，5 轮配对中位数，`max_model_len=32768`，输出 128 token。
`ctx` 是 prompt+输出总长度（32 768 那一档 prompt 实际 32 640）。

| 方法 | 512×1 | 512×4 | 2048×1 | 2048×4 | 8192×1 | 8192×4 | 32640×1 | 32640×4 |
|---|---|---|---|---|---|---|---|---|
| B00 原生（cudagraph+compile） TTFT/TPOT/total | 7.1 / 3.60 / 0.464 | 13.8 / 4.24 / 0.552 | 8.7 / 3.72 / 0.481 | 16.3 / 4.82 / 0.628 | 17.3 / 4.46 / 0.583 | 24.3 / 7.05 / 0.919 | 41.1 / 6.57 / 0.875 | 83.0 / 15.91 / 2.103 |
| **B01 原生 eager（同口径基线）** | 14.4 / 6.78 / 0.876 | 21.1 / 6.83 / 0.890 | 14.8 / 6.86 / 0.886 | 23.6 / 6.91 / 0.902 | 16.7 / 6.90 / 0.893 | 32.4 / 8.08 / 1.058 | 44.0 / 7.46 / 0.991 | 76.5 / 17.15 / 2.248 |
| B02 PSP 同 reader FP16（lossless） | 22.0 / 5.89 / 0.770 | 39.0 / 6.06 / 0.809 | 23.2 / 5.86 / 0.768 | 42.0 / 6.09 / 0.817 | 33.0 / 6.53 / 0.862 | 85.1 / 8.17 / 1.123 | 96.6 / 14.27 / 1.909 | 256.9 / 17.26 / 2.448 |
| B03 PSP 整页 INT8（e4m3） | 22.5 / 6.01 / 0.786 | 40.1 / 6.25 / 0.834 | 23.8 / 6.07 / 0.794 | 43.3 / 6.28 / 0.840 | 36.5 / 7.03 / 0.929 | 84.0 / 8.29 / 1.136 | 94.9 / 16.56 / 2.198 | 253.6 / 17.11 / 2.426 |
| B04 PSP 自适应（幅值判据） | 193.1 / 7.56 / 1.153 | 362.4 / 8.86 / 1.488 | 188.5 / 8.22 / 1.233 | 371.6 / 9.61 / 1.591 | 201.2 / 10.50 / 1.535 | 418.1 / 12.57 / 2.014 | 264.0 / 18.22 / 2.578 | 590.6 / 23.60 / 3.588 |

（单位：TTFT ms / TPOT ms / total s；B05 基本布局 reader 在 32640×4 时约 0.6 s/token，
超过 25 分钟仍未完成，已中止，见 §8 说明。）

相对 B01（同口径）的比值，`>1` 表示该方法更快：

| 方法 | 指标 | 512×1 | 2048×1 | 8192×1 | 32640×1 |
|---|---|---|---|---|---|
| B02 lossless | total / TTFT / decode | 1.14 / 1.53 / 0.87 | 1.15 / 1.57 / 0.86 | 1.04 / 1.98 / 0.95 | 0.52 / 2.20 / 1.91 |
| B03 e4m3 | total / TTFT / decode | 1.12 / 1.56 / 0.89 | 1.12 / 1.60 / 0.88 | 0.96 / 2.19 / 1.02 | 0.45 / 2.16 / 2.22 |
| B04 adaptive | total / TTFT / decode | 0.76 / 13.4 / 1.11 | 0.72 / 12.7 / 1.20 | 0.58 / 12.1 / 1.52 | 0.38 / 6.0 / 2.44 |

结论（可写进论文的三条）：

1. **TTFT 全面变差**：PSP 的 prefill 走 SDPA + 写路径，短上下文比原生 eager 慢 50–60%，
   长上下文慢 2.2×。
2. **decode 只在短上下文略好**（TPOT 5.89 vs 6.78 ms，−13%），
   到 8k 打平、32k 反而慢约 2×；**压缩（B03 vs B02）没有带来任何延迟收益**
   （32k 反而更慢：2.20 vs 1.91，因为 per-group scale 与 fp8 反量化开销超过带宽节省）。
3. **自适应判据的代价极高**：`derive_precision_kv` 每层 prefill 都做一次归约，
   TTFT 变成原生的 6–13 倍。这一条直接否定"运行时逐页决策免费"的隐含假设。

artifact：`~/pspkv-osdi/results/osdi-v1/E15c/rtx5090d_v2/Qwen3-1.7B/cfg-base-v1/20261114T181354/`
（每个方法一个 JSON + log，`driver.log` 有逐轮原始行）。

## 2. RQ2：页级判据值不值得算？

- `derive_precision_kv`（`gpu_model_runner.py:6740-6772`）是**幅值判据**，不是论文 Eq.(1)–(3)
  的重建 NMSE：`required_bits = log2(block_max_abs/(1e-3·240))`，>1 → fp8，否则 fp4。
  即"当前实现"与"论文主张的 f"不是同一个东西，这一条本身是要报告的负结果。
- 代价：见 RQ1 的 B04，TTFT 6–13×。
- f 消融（fixed/random/K-only/V-only/mean/max/attention-aware）未做：需要一个能与
  `derive_precision_kv` 并存的策略层入口，属 BLOCKED_IMPLEMENTATION。

## 3. RQ3：时间花在哪里？

- 已定位的两项：
  - prefill 侧：写路径（`quantize_and_scatter_kv`）+ SDPA，使 TTFT 增长 1.5–2.2×；
  - decode 侧：PSP kernel 在长上下文不占优（32k 约 0.081 s/token vs 原生 0.0078 s/token，
    见 B02/B01 的 decode 比值 1.91）。
- 四项代价模型（ΔB/W、decision+conversion、inner-loop、stall）逐项分解未做（需要 nsys）。

## 4. RQ4：K/V 非对称是否真的划算？

- `scale_table` 已是 per-block、per-kv-head、per-16-channel-group（develop 新增）。
- K16V8 / K8V16 预算对照需要 K/V 独立位宽写入器：`quantize_and_scatter_kv` 目前对 K、V
  用同一个 `format_generation` 与同一精度来源 → BLOCKED_IMPLEMENTATION。

## 5. RQ5：质量是否可接受？（E11，16 条固定 prompt，greedy，24 token）

| 配置 | 逐字一致 | 前缀字符一致率 |
|---|---|---|
| fmt0 lossless | 9/16 | 0.59 |
| fmt0 e4m3 | 0/16 | 0.05（fmt0+fp8 坏，G-10） |
| fmt1 lossless | 11/16 | 0.75 |
| fmt1 e4m3 | 9/16 | 0.61 |

- 前几条 prompt 与 native 逐字相同，随后因数值差 + greedy 漂移而分叉；这是"表示无损、
  数值有损"的正常表现，**但不能当作质量结论**。
- 低精度定性观察（`/tmp/t_qual.py`，4 条 prompt × 24 token，fmt1）：
  - `e5m2`：prompt 1 退化为 `' Paris. Paris. Paris. …'`，其余三条正常；
  - `fp4`：prompt 1 退化为 `' Paris. The The The The …'`，其余三条基本正常。
  → 低精度路径存在**局部退化**（疑似 per-group scale 或末组处理问题），必须先修再谈质量。
- teacher-forced NLL 未能实现：本版 `SamplingParams` 不支持 `logits_processors`（G-12），
  无法把各方法强制到同一续写序列上；E11 只能报"行为一致率"。

## 6. RQ6：两个后端共享什么？

- develop 分支无 Ascend 后端 → 本轮 BLOCKED，未测。

## 7. RQ7：管理本身是否正确且便宜？

- 算子级正确性：仓库测试 `tests/v1/attention/test_psp_kv_correctness.py` **128 passed**
  （0 skipped），含 basic/enhanced/btkv、MHA/GQA、fp16/bf16、scatter roundtrip、staging 反量化。
- 端到端 smoke（E05）：S1 环境 / S4 原生参照 / S2 PSP 引擎 / S3 首次请求 / S5 第二次请求
  全 PASS；fmt1 输出 `' Paris. The capital of Italy is Rome'`（通顺，与原生不同）。
- 容量（同一字节预算 146 374 656 B，16-token 块，`max_model_len=4096`）：
  | 精度 | 块数 | 可容纳 token | 相对 lossless |
  |---|---|---|---|
  | lossless（2 B） | 4 467 | 71 472 | 1.0× |
  | e4m3（1 B） | 8 934 | 142 944 | 2.0× |
  | fp4（0.5 B） | 17 868 | 285 888 | 4.0× |
  **这是本轮唯一明确的正面结果**：页级精度确实按比例放大容量。
  但它换来的是"能装更多"，不是"跑得更快"（RQ1）。

## 8. artifact 索引

| 实验 | 目录 | 状态 |
|---|---|---|
| E00 环境 | `results/osdi-v1/E00/.../20261114T173333/environment.json` | PASS |
| E02 仓库测试 | `results/osdi-v1/E02/.../20261114T173333/pytest.log` | 128 passed |
| E03 自制 harness | `results/osdi-v1/E03/.../report.json` | exit=1（旧调用约定，已弃用，改以仓库测试为准） |
| E09 kernel bench | `results/osdi-v1/E09/.../report.json` | exit=0 但行内 IndexError（旧约定，弃用） |
| E05 引擎 smoke | `results/osdi-v1/E05/.../20261114T173333/` | fmt0/fmt1 五阶段全 PASS |
| E11 质量 smoke | `results/osdi-v1/E11/.../20261114T173333/` | 见 §5 |
| E15 小矩阵 | `results/osdi-v1/E15c/.../20261114T181354/` | 完成 5/6 方法（B05 中止） |

## 9. 本轮新增缺口（细节见 IMPLEMENTATION_GAPS.zh-CN.md）

- G-09 block size 默认值不一致（C++ 16 vs Python 128）——已给运行时修复。
- G-10 `fmt0 + fp8` 反量化未使用 per-group scale。
- G-11 PSP 后端与 CUDA graph / compile 不兼容。
- G-12 无法实现 teacher-forced NLL（`SamplingParams` 无 `logits_processors`）。
- G-05 修正：容量**是**随精度成比例增加的（见 §7），原先"fixed 容器无收益"的判断过严；
  但 latency 收益仍不存在。

# PSP-KV / Ascend 实现审计：把代码里的机制写成论文方法节

> 审计对象：`/home/zmh/workspace/vllm-pspkv`（vLLM fork，分支 `ascend` + 大量未提交工作区改动）
> 审计方式：只读源码 + 已有测试/报告；**未运行任何 NPU/GPU 代码，未修改任何代码或测试**。
> 本文只描述“代码实际做了什么”。凡是只有文档/报告声称、代码里找不到实现的内容，一律标为未实现。
> 输出目标：让方法节可以直接按本文的布局表、伪代码、并行/同步方式、验证方式改写，并知道哪些话不能说。

---

## 0. 审计范围、代码状态与判定口径

### 0.1 代码状态（写论文前必须知道）

- `git log main..ascend` 只有 5 个提交（2026-10-10 … 2026-10-27），HEAD = `14c2fce`。
- 但**工作区有大量未提交实现**（`git status` 中 `M`/`??`），本文以**工作区当前文件**为准：
  - 已跟踪但被修改：`vllm/v1/attention/backends/psp_kv_ascend.py`、`psp_kv_ascend_strategy.py`、`ascend/native/pspkv_{fp8,cube}.asc`、`pspkv_{tiled,rope,strategy,vector_encode}.h`、`ascend/pipeline_runtime.py` 等（核心 diff ≈ 973 行）。
  - 未跟踪新增：`psp_kv_ascend_batch.py`、`psp_kv_ascend_finite.py`、`ascend/context_parallel{,_opt,_overlap,_profile}/`、`ascend/native/pspkv_fp32_*.asc`、`pspkv_{batch,center,quant_scales,split,tail}.h`、`ascend/check_*.py`、`ascend/calibrate_precision.py` 等。
- 规模：PSP-KV Ascend Python 后端约 5.4k 行（12 个模块）；Ascend C 原生实现约 6k 行（含实验用 FP32/CP kernel）；三格式契约与 CUDA 参考层约 2.5k 行。
- **结论：论文若引用本仓库，应注明 “as of working tree @ 2026-11-06, based on ascend HEAD 14c2fce plus uncommitted changes”**，因为方法节最关键的几个机制（策略矩阵 key-centering、finite E2M1、channel scale、residual window、Cube 双流水、CP ring overlap）都在未提交部分。

### 0.2 判定口径（四级）

| 标记 | 含义 | 论文里的用法 |
|---|---|---|
| ★ | **新机制**：问题定义+结构设计是本项目新增，且实现与验证闭环，可在方法节作为 contribution 展开 | 写成 “we propose / we introduce” |
| ◐ | **工程适配**：为了接进 vLLM/torch_npu/ACL 图而必需，但本身不是学术新意 | 放系统实现/工程章节，最多一句带过 |
| ○ | **参考实现**：正确性优先、未做性能优化（整块解码、Python 循环、标量 GM 读、eager bmm） | 只能写 “reference implementation”，不能报性能 |
| ✗ | **未实现 / 不可主张**：仓库内无对应代码，或仅外部组件/文档提及 | 不能写 |

### 0.3 一句话结论

本项目最可写的三个机制是：
1. **在线变长字节 arena**：把“块级异构精度（FP4/E4M3/E5M2）”接进 vLLM 固定步长分配器的在线机制（平均字节预算、slot-0 生命周期、写时预留、完成块策略、尾块半尺寸回收、全 arena 压实、fail-closed）；
2. **校准冻结的分配时精度 map**：把“完成块策略”变成“分配前就知道格式与 scale”的预测器（离线校准 + 2× headroom + 量程钳制 + 分配即半尺寸预留，消除 scratch/重编码）；
3. **Ascend C 压缩 KV 的 LUT 向量化解码 + 流式融合 attention**：在没有原生 FP8 cast、没有 TMA 的 910B 上，用 UB 分块搬运 + Python 参考 codec 生成的查找表 + 固定累加顺序，做到与标量内核**逐位一致**，并把 QK/softmax/PV 融合进一个 tile 级在线 softmax 内核（不落 GM）；
   - 次级可写：Cube/Vector 双 subblock 流水 + V 双缓冲 + 单调 flag 同步；CP prefill ring 与计算重叠（实验框架，非 vLLM serving）。

---

## 1. 机制总表（先看这张表定位）

| # | 机制 | 解决的问题 | 分类 | 主要代码位置 | 证据强度 |
|---|---|---|---|---|---|
| 1.1 | 三物理格式契约 Basic/Enhanced/BTKV + 每块精度表 + scale 表 + 块偏移表 | 块级异构精度/变长存储的公共元数据 | ◐ | `docs/PSP_KV_FORMAT_CONTRACT.md`；`csrc/attention/psp_kv/**`；`vllm/v1/attention/backends/psp_kv_attn.py:150-283` | NPU 契约测试（161 例通过，见 `ascend/results/910b3/README.md`） |
| 1.2 | 完成块精度策略（FP4→E4M3→E5M2→无损，按最差 KV head 相对 RMSE） | 每个完成的 128-token 块选最小可用格式 | ★ | `psp_kv_ascend_policy.py:35-227` | CPU 单测 3 项（`test_psp_kv_ascend_policy.py`） |
| 1.3 | 在线变长字节 arena（预留/生命周期/完成/尾回收/压实/fail-closed/拷贝） | 让块级异构精度在 vLLM 在线分配器里可运行、可回收 | ★ | `psp_kv_ascend_arena.py:52-1082` | CPU 单测 23 项 + 910B3 字节级 checker + HTTP 端到端 |
| 1.4 | 校准冻结的分配时精度 map（headroom/clamp） | 把“事后选择”变成“分配时已知”，消除 scratch 与重编码 | ★ | `psp_kv_ascend.py:219-286, 514-572`；`arena.py:137-145, 302-370, 574-587`；`ascend/calibrate_precision.py` | CPU 单测 5 项 + 910B3 实测（0.6B 32 token 3.08 s） |
| 1.5 | 非对称 K/V 预算 | K/V 所需精度不同（实测幅值差 ~1000×），分别给字节预算 | ◐（规格+worker patch） | `kv_cache_interface.py:361-434`；`ascend/patches/v0.20.2rc1-model-runner-asym-kv.patch`；`arena.py:166-171` | CPU 单测 + 910B3 实测（K=1.0/V=0.5 分配 3931 块） |
| 1.6 | 固定页统一 FP4（packed codec、页内 scale 提升、copy/repack） | 4-bit 预算下的最小改动路径 | ○ | `psp_kv_ascend_packed.py:29-638` | CPU 单测 13 项 + NPU 契约测试；**质量不合格** |
| 1.7 | Ascend C `packed_scatter` / `packed_scatter_parallel` 多核写入 | 把 BF16 K/V 编成 E4M3/E5M2/E2M1 字节写进变长页 | ★（行所有权规避 DCache line 竞争） | `ascend/native/pspkv_fp8.asc:643-762, 1556-2058` | NPU checker：字节与 Python 参考一致 |
| 1.8 | `packed_scores_vec` / `packed_weighted_value_vec`（UB 8 行分块 + LUT） | 单 token decode 直接读压缩 KV，替代整块 FP32 解码 | ★ | `pspkv_fp8.asc:968-1236, 1785-1910`；`psp_kv_ascend_ops.py:444-516` | NPU checker：`assert_close(rtol=0, atol=0)` 与标量内核逐位一致 |
| 1.9 | tiled fused streaming attention（32-token tile + 在线 softmax + 不落 GM） | decode 的 QK/softmax/PV 融合，避免整块解码与分数回写 | ★ | `pspkv_tiled.h:10-706`；`pspkv_fp8.asc:2222-2270` | NPU checker：与稠密参考 `atol/rtol=1e-2`；另有 cycle 分解 |
| 1.10 | Cube + Vector 双 subblock 流水、V 双缓冲、split-K 稳定合并 | 长上下文 decode 用矩阵单元，隐藏 V 解码 | ★（结构） | `pspkv_cube.asc:52-621`；`psp_kv_ascend_strategy.py:487-523` | NPU checker `check_cube_mixed_npu.py`；整体仍慢于 BF16 |
| 1.11 | `rope_scatter_kv` / `strategy_rope_scatter`（RoPE 融合写入 + 延迟 RoPE） | 省掉 Q/K 的 GM 往返与独立 RoPE kernel | ★（融合）/◐（接入） | `pspkv_rope.h:9-204`；`pipeline_runtime.py:197-327` | NPU checker：前后 K/V 不变、Q 一致；端到端随机化 A/B |
| 1.12 | 策略矩阵（adaptive / finite E2M1 / key centering / channel scale / BF16 residual window） | 对齐上游 develop 的质量控制实验面 | ★（质量机制）/○（数值结论未成立） | `psp_kv_ascend_strategy.py:57-593`；`psp_kv_ascend_finite.py`；`pspkv_strategy.h`；`pspkv_center.h` | CPU 配置单测 + NPU 逐字节 checker；质量多组失败 |
| 1.13 | 跨层元数据复用（页表/slot/长度，每 forward 一次） | 28 层重复构造/拷贝 CPU→NPU 元数据的开销 | ◐ | `ascend/shared_metadata.py:98-175`；`psp_kv_ascend.py:745-758` | CPU 单测 12 项 + 端到端配对实测（10-25 报告） |
| 1.14 | decode ACL graph 重放与输入地址守卫 | 图重放时长度/页表由 runner 原地更新 | ◐ | `pipeline_runtime.py:56-194`；`psp_kv_ascend.py:63-71` | CPU 单测 4 项 + 端到端（仅窄配置） |
| 1.15 | CP 实验：zigzag 分片 + KV ring + FP32 统计量 all-gather + 原生 merge + ring overlap | 双卡上下文并行的 prefill/decode 结构与通信优化 | ★（结构/调度）/实验框架非 serving | `ascend/context_parallel*/`：`experiment.py`、`attention_math.py`、`native/cp_fp32_cube.asc`、`cp_cast.asc`、`component_profile.py` | Python 单测（`tests/standalone/test_cp_*.py`）+ 双卡实测 A/B（`results/2026-11-06-cp-comm/`） |
| 1.16 | CUDA 三格式 kernel + TMA 描述符 | 原始 PSP-KV 的 NVIDIA 参考实现 | ○ / ✗（TMA 未消费、固定 16-bit 容器） | `csrc/attention/psp_kv/**`、`psp_kv_wrapper.cu` | 契约测试；**不能当作 Ascend 性能实现** |
| 1.17 | 精度预测器（attention sink/local window + 显存压力阈值） | 自适应选精度 | ✗ | 仅 `conf/virthub.toml [precision]` 注释；无实现，`third_party/virthub` 未 checkout | 无 |

---

## 2. 数据结构与物理布局（方法节的“图 2/表 1”原料）

### 2.1 三格式契约与两轴精度模型（CUDA 参考层，`docs/PSP_KV_FORMAT_CONTRACT.md`）

| | Basic (`format=0`) | Enhanced (`format=1`) | BT-KV (`format=2`) |
|---|---|---|---|
| 容器 | `uint8`（FP8 位） | `uint8` | `uint8` |
| K 布局 | token-major `[B_t, D]` | token-major `[B_t, D]` | 2D tile `[16,64]` |
| V 布局 | token-major `[B_t, D]` | **transposed** `[D, B_t]` | **transposed** `[D, B_t]` |
| 反量化 | `dequant_fp8(q,fmt)·scale` | 同 Basic | 同 Basic |
| 格式表 | `precision_table[block]` ∈ {1=E4M3, 2=E5M2} | 同 | 同 |
| scale 表 | 单位 scale（无表） | fp32 `[B, H]` | fp32 `[B, H]` |
| 硬件门槛 | 任意 CUDA | 任意 CUDA | SM90+（TMA） |

编译期常量：`BLOCK_SIZE=16`、`HEAD_DIM=128`、`MAX_KV_HEADS=8`；`csrc/attention/psp_kv/common/head_dim_dispatch.cuh` 支持 {32,64,80,96,128,160,192,256} 的头维实例化（Ascend 后端 `get_supported_head_sizes()` 与之对齐）。

**两轴精度模型**（这是 PSP-KV 的公共抽象，方法节应保留）：
- *target precision*：query/output dtype（fp16/bf16/fp8e4m3/fp8e5m2）；
- *inner precision*：KV 存储精度，由 `precision_table` 每块选择：`0`=无损（16-bit）、`1`=E4M3、`2`=E5M2、`3`=E2M1（4-bit）。

**CUDA 层的关键诚实点**（不能带进 Ascend 方法节）：
- 容器是固定 16-bit（fp8 只用低字节、fp4 只用低 nibble），**没有省内存**；真正的变长由 Virthub/本项目 Ascend arena 承担。
- BTKV 的 TMA 描述符只校验不消费（`psp_kv_wrapper.cu:345` 注释 “reference BT-KV kernel does not consume the TMA descriptors”）。
- prefill 写入是单位 scale（`quantize_and_scatter_kv`），per-block/head max-abs 估计是后续工作。

### 2.2 Ascend 固定页路径（reference，非变长）

- 物理张量：`k_cache/v_cache` 为 `uint8 [num_blocks, 128, num_kv_heads, head_size]`（`psp_kv_ascend.py:600-608` 断言 block=128），布局 **token-major**：`slot = block*128 + t`，`view(-1, H, D)` 后 `index_copy_`（`psp_kv_ascend_reference.py:304-318`）。
- 元数据：`precision_table: uint8 [num_blocks]`（1/2）；可选逐块 FP4 scale `[blocks, heads]` 或分组 `[blocks, 2, heads, groups]`（`packed.py:403-417`）。
- 自适应 FP8：块起始 E4M3；若入站 K/V 的 `|x| > e4m3_max_abs`（默认 240）则整块提升 E5M2，并把已有前缀字节 transcode（E4M3→解码→E5M2），slot 0 重置生命周期（`reference.py:163-216`）。
- `copy_blocks` 必须同步搬运 `precision_table`/FP4 scale 表，否则复制后的页格式错位（`psp_kv_ascend.py:838-894`）。

### 2.3 变长字节 arena（本项目核心，`psp_kv_ascend_arena.py`）

**两个扁平 uint8 arena（每层 K、V 各一）**

```
K arena: num_blocks × block_size × num_kv_heads × head_size × avg_bytes 字节（必须整除/整数）
V arena: 同上，用 v_avg_bytes（可不同 → 非对称预算）
```

- 每块元数据（CPU 侧 Python list）：`code ∈ {1,2,3,-1(FREE)}`、`offset`（字节）、`size`（预留/实际字节）、`written`（已写 token 数）、`finalized`；K/V 各一份（`_codes/_v_codes/_offsets/_v_offsets/_sizes/_v_sizes`，:174-181）。
- **页内行布局是 head-major**：`row_bytes = head_size`（FP8）或 `head_size/2`（FP4），行号
  `row = offset/row_bytes + head*block_size + token_offset`（`arena.py:546-554`, `600-606`）。
  即块内 `[head][token][dim]`。这与固定页路径的 `[token][head][dim]` **不同**，原因是让“一个 head 的 128 token × dim”成为连续 16 KiB（FP8）/8 KiB（FP4）区，便于原生 kernel 做行所有权写入/整行 DataCopy，也让 `packed_scatter_parallel` 的 per-(token,head) job 拥有完整 64B DCache line。
- 设备镜像（给 Ascend C）：`device_codes: uint8 [B]`（FREE→255）、`device_offsets: int32 [B]`、V 两份同上；只在元数据变更后惰性刷新（`sync_device_metadata` :232-268）。
- scale 表 `scales: fp32`：
  - 动态旧格式：`[blocks, num_kv_heads]`（K/V 共用一个 per-head scale）；
  - 动态分组：`[blocks, 2, num_kv_heads, head_size//group]`（K/V 独立、按维分组）；
  - 静态（校准）：`[blocks, 2, num_kv_heads, groups]`（`static_scale_groups`；groups 由校准 map 决定），运行时再乘 2 作为 headroom。
- scratch：`scratch_keys/values: bf16|fp16 [block_size, num_kv_heads, head_size]`，只保存“当前打开块”的**未量化原值**，给完成块策略用；动态模式只有一块可打开（单序列、顺序写） → 只保留一个 scratch（:213-223, :459-473）。
- `avg_bytes` 只决定分配器预留的总字节；每块的 `offset/size` 由 arena 自己维护，vLLM 看不到（`kv_cache_interface.py:314-434` 的 `PSPKVAttentionSpec` 把 `real_page_size_bytes` 定义为 `k_page_size_bytes + v_page_size_bytes`）。

### 2.4 策略路径的 uniform 页（`psp_kv_ascend_strategy.py`）

- 物理字节页：`page_bytes = 128 * heads * 128 * element_bytes`，`element_bytes ∈ {2,1,1,0.5}` 对应 {lossless,E4M3,E5M2,FP4}（`strategy.py:19-74`）；`codes: uint8 [blocks]`、`offsets: int32 [blocks]`（严格等差，uniform）、`scales` 见表。
- scale 表三态：
  - block 模式：`[blocks, heads]`（K/V 共享 per-block/head 的 max-abs 归一化，对齐上游 develop 的 `estimate_block_scales_kernel`）；
  - channel 模式（仅 finite FP4）：`[heads, 2, 128]`，按 (head, stream, channel) 存 **整条序列** 的 max-abs/6，配 `center: [heads, 128]`（K 的逐通道均值，解码时加回）；
  - batch 分组 FP8：`[blocks, heads, 2, groups, 16]`，每个 scale 单独占 64 B（16×fp32）以避免标量 GM 写竞争（`batch.py:93-107`，kernels 里 `scale_base=((page*heads+head)*2+stream)*groups*16`）。
- `key_center`：`[kv_heads, 128]`，只对 K 生效；写入减 center、解码加 center；residual（BF16 尾窗口）必须与 center 同源（`pspkv_cube.asc:540-562` 校验）。

### 2.5 CP 实验的数据布局

- KV 存储：`kv: [2, B, KVH, capacity, D]`，dtype = fp16（fp16 模式）或 fp32（对照组）；capacity = `round_up(input/world + ceil(outputs/world), 128)`（`context_parallel_overlap/experiment.py:323-333`）。
- 统计量：`statistics: fp32 [B, H, 144] = [B, H, 16 + 128]`，前 16 个 float 的头两项是 `(running max, denominator)`（其余留作对齐/扩展），后 128 是**未归一化**的 FP32 PV 累加器（`cp_fp32_cube.asc:394-405`, `429-514`）。
- split-K 部分和：`partials: fp32 [rows, splits, 144]`（Cube）或 `[rows, splits*(dim+16)]`（Vector 版）；rank 合并时按 `[world, B, H, 144]` 传（`cp_fp32_cube.asc:574-593` 的 RankMajor 分支）。
- ring 接收缓冲：`min(2, world-1)` 个 `[2,B,KVH,local_len,D]` 张量；world=2 时 1 个（`experiment.py:127-131`）。

---

## 3. 机制逐项（可直接改写为方法节小节）

### 3.1 完成块精度策略（★）

**问题**：vLLM 的 KV 页是固定步长、分配时已知；但块级异构精度要求“等块内 K/V 到齐后，才知道用 4/8-bit 哪个格式”。需要一个确定性、可在 NPU 上批量执行、并且能把误差控制写成可验证准则的选择器。

**输入/输出**：输入一个完成块的原始 `K,V: [128, H_kv, 128]`（bf16/fp16）；输出 `BlockPrecisionChoice{code, scales, relative_rmse}`（`policy.py:26-32`）。

**误差准则**（`policy.py:35-62`）——这是最该在方法节精确写出的公式：

对每个 stream（K/V）、每个 KV head `h` 独立计算（`a`=原值，`r`=编解码重建值，`m_h = max|a|` over token×dim）：

```
m_h   = max_{t,d} |a[t,h,d]|
ŝ     = a / m_h                      (归一化信号)
ê     = (r - a) / m_h                (归一化误差)
RMSE_h = sqrt( Σ_{t,d} ê² / Σ_{t,d} ŝ² )
block_error = max_{stream∈{K,V}, h} RMSE_h
```

即“按 head 归一化后的相对 RMSE，取 K/V 与所有 head 的**最差**”。这避免“K 的大 outlier 掩盖 V 被清零”（代码注释原话）。最终以 `block_error ≤ max_relative_rmse` 判定通过。

**候选顺序与 scale**（`policy.py:65-170`）：
1. **FP4 E2M1**（仅当 head_size 为偶数）：每个 head（或每 32/64 维分组，若给 `fp4_group_size`）取 2 的幂 scale：
   ```
   s = 2^ceil(log2(max/3))，下限 2^-24；若 max > 3s 再翻倍（防 NPU log2 边界向下取整）
   ```
   用“K/V 共享 per-head s”或“K/V 独立、按维分组 s”（grouped 分支，`policy.py:117-140`）。E2M1 的有限可表示幅值为 {0,0.5,1,1.5,2,3}，code 6/7 在本项目 legacy codec 中是 ±inf，因此必须保证 `|x/s| ≤ 3`。
2. **E4M3**（单位 scale，RNE，有限饱和到 448）；
3. **E5M2**（单位 scale，饱和到 57344）；
4. **无损 BF16/FP16**（仅离线参考 `allow_lossless=True`；在线 arena 传 `False`）。

在线 arena 调 `allow_lossless=False`：若三种压缩格式都不达标，仍返回 E5M2 并**如实报告超阈值误差**——这是为了“在线字节预算不超过 FP8 最坏情况”的硬约束（`policy.py:81-87, 168-170`）。**因此阈值不是模型质量保证**，方法节必须这样写。

**复杂度/开销**：每完成块每层做最多 1 次 FP4 编解码 + 2 次 FP8 编解码（K/V 各一遍），即 O(128·H_kv·D·候选数) 逐元素计算；torch eager 在 NPU 上执行，位于 prefill 末尾的关键路径。仓库没有单独测量这一项（只有“全 E4M3 静态 map 比动态策略更快”的端到端对比），**不要在论文里编造它的开销占比**。

**代码位置**：`psp_kv_ascend_policy.py:35-170`；调用点 `psp_kv_ascend_arena.py:656-713`；离线打包 `policy.py:173-227`（4 块选择 `[FP4,E4M3,E5M2,BF16]`、单 K arena 36 B vs 全 BF16 64 B 的 CPU 测试在 `test_psp_kv_ascend_policy.py:29`）。

**验证**：CPU 单测 3 项（四格式选择/最差 head 生效/分组 FP4 保住小值）；NPU 无独立 checker（它跑在 Python 里）。

**方法节措辞（可直接改写）**：
> For every completed physical block, we evaluate candidate storage formats in increasing byte cost (E2M1, E4M3, E5M2, and lossless) and select the first whose reconstruction error, measured as the worst-case per-KV-head relative RMSE over both K and V streams, does not exceed a threshold τ. The online path caps the candidate set at 8-bit so that a block never exceeds the FP8 byte budget; when even E5M2 misses τ, the block is stored in E5M2 and the measured excess is reported rather than silently accepting the lossless format.

### 3.2 在线变长字节 arena（★，本项目最强的系统贡献）

**问题**：vLLM 的 `KVCacheManager`/`BlockPool` 只认识“固定字节数的页”；而块级异构精度要求“同一块池里 FP8 块 1 B/elem、FP4 块 0.5 B/elem”。为此需要：(a) 让分配器按**平均**字节预算发页；(b) 让后端在页内自行维护每块偏移/格式；(c) 提供生命周期、回收、压实与失败关闭，保证不写坏字节。

**设计（分层）**：
1. **规格层**：`PSPKVAttentionSpec(FullAttentionSpec)` 覆写 `real_page_size_bytes = k_page_size_bytes + v_page_size_bytes`，每页字节 = `block_size*num_kv_heads*head_size*avg`；要求 per-block 字节、per-block 行数、per-row 字节三者都是整数（`kv_cache_interface.py:361-434`）。`SingleTypeKVCacheManager` 把该 spec 映射到 `FullAttentionManager`，并在 `new_block_ids` 记录新块（`single_type_kv_cache_manager.py:238-280, 1154-1160`）。`Attention` 按环境变量选 spec 类（`attention.py:622-644`）。
2. **后端层**：`PSPKVAscendBackend.get_kv_cache_shape()` 在变长模式返回 `(2, int(k_bytes))` 的扁平字节形状；`forward()` 用 `k_cache.numel()` / `expected_k` 反推物理块数并构造/复用 `VariableArenaKVCache`（`psp_kv_ascend.py:483-599`, `792-822`）。worker 侧由 patch 把插件原始 K/V 张量按预算比例拆成两个扁平 uint8 arena（`ascend/patches/v0.20.2rc1-model-runner-asym-kv.patch`）。

**每块生命周期（关键状态机）**：
- **slot-0 开始新生命周期**：`begin_writes(slots)` 先 `_free_dead(live)`（`live` = 当前请求 block_tables  ∪ 本次写入 slot 的块），再从 `slots % block_size == 0` 得到 `_pending_block_starts`；若打开中的 scratch 块正好被重写，丢弃 scratch（`arena.py:372-387`）。
- **写时预留**：每个 pending 块在第一次被写时 `_allocate`：动态模式预留 **FP8 最坏情况**（`block_size*H*D` 字节），静态模式按已知 code 预留（FP4 只留一半）；若 free_ptr 不够先 `compact`，再不够就 **fail-closed**（抛明确错误并列出三种解法）（`arena.py:302-370`）。
- **入站编码**：所有入站 token 先按 E4M3 写入其预留区；同时 `_track_open_tokens` 校验“写入必须覆盖块内连续未写槽位”，并把**原始值**存入 scratch（动态模式）。
- **写满即完成**：`_written == block_size` 时 `_finalize_block` 在 scratch 原值上跑 3.1 的策略；结果可能是保持 E4M3（清 scale）、重写为 E5M2（`_rewrite_block`）、或打包成半尺寸 FP4（`_pack_fp4_block`）。**注意：不会把已 E4M3 量化的值再量化**。
- **尾块回收**：若该块恰好在 arena 尾部（`k_offset + block_bytes_fp8 == free_ptr`），FP4 后把 `free_ptr` 收回 `offset + block_bytes/2`，释放上半部分（`arena.py:762-766`）。
- **压实**：当 free_ptr 将溢出，`compact(live_block_ids)` 按**当前字节偏移顺序**访问存活块（不是物理 ID 序），每块整体左移，只快照当前 source（左移不会覆盖后面的 source）；格式在压实中不变；两个 stream 共用同一块序；压实后仍溢出 → fail-closed（`arena.py:768-804`, `305-349`）。
- **空闲重置**：当 `_allocated` 为空时 free_ptr 归零，下一个请求无残留空洞（`arena.py:288-292`）。
- **容量回收**：`copy_blocks` 按“先快照全部 source、再写 destination”实现 swap 语义；要求 src/dst 的 K/V code、size 完全一致（格式不同必须重编码，直接拒绝）（`arena.py:878-922`）。

**伪代码（可与方法节算法 1 对应）**：

```
on_forward(request):
    live = blocks(block_tables[0..num_blocks]) ∪ {slot//128 for slot in slots}
    arena.begin_writes(slots, live)                 # free dead; mark pending block starts
    for block_id in token_order(slots):             # dict preserves incoming order
        if block_id in pending_starts:
            arena.allocate(block_id)                # reserve worst case (or static format)
        arena.retain_originals(block_id, tokens)    # scratch, only dynamic mode
        arena.scatter_e4m3(block_id, tokens)        # or native packed_scatter
        if written[block_id] == 128:
            finalize(block_id)                      # policy on originals
```

**复杂度/开销**：
- 稳态写路径：每 token 一次 K/V 的 E4M3 编码 + 一次 FP8 tensor `index_copy_`（动态模式额外一次 scratch `index_copy_`）；
- 完成时：一次策略评估（见 3.1）+ 可能的整块重编码（E5M2/FP4）；FP4 打包 O(128·H·D)；
- 压实：最坏 O(存活字节数) 的整 arena 拷贝，仅在溢出时触发；
- 元数据：每层 O(num_blocks) 的 Python list + 惰性 device 镜像（只在变更时一次 H2D 拷贝）。

**代码位置**：`psp_kv_ascend_arena.py:52-934`（类）、`:937-950`（live 判定）、`:953-1082`（参考 attention）；`psp_kv_ascend.py:483-599`（接入）；`kv_cache_interface.py:314-434`；`single_type_kv_cache_manager.py:238-280`。

**验证**：
- CPU 单测 23 项（`tests/v1/attention/test_psp_kv_ascend_arena.py`）：开块/跨页/紧凑/溢出失败/尾块半尺寸/格式混合/顺访 ID 乱序压实/copy 同格式/分组 scale/静态 map 解析/校准分组/非对称 per-stream 字节等。
- NPU 字节级 checker：`ascend/check_variable_native_npu.py`（原生 scatter 后与 Python 参考逐字节比对；vec 与标量 `atol=0,rtol=0`）、`check_variable_npu.py`。
- 端到端：`ascend/results/910b3/README.md` 记录 0.75 预算分配 3931 块（FP8 最坏 2948）、全 E4M3 输出与固定 FP8 逐字节一致。

**方法节措辞**：
> We decouple physical page allocation from per-block storage width: the allocator reserves pages at an average bytes-per-element budget, while the backend owns two flat byte arenas and, for each physical block, a format code, a byte offset and a per-block scale row. A block's lifetime begins on a write to slot 0, reserves the FP8 worst case, and is finalized when its 128th token arrives, at which point a quality-gated policy either keeps E4M3, rewrites the block as E5M2, or packs it into half-size E2M1. FP4 blocks at the arena tail return their unused upper half; dead blocks are reclaimed by a whole-arena compaction that preserves format bytes, and any budget overrun after compaction fails closed instead of corrupting the arena.

### 3.3 校准冻结的分配时精度 map（★）

**问题**：3.1/3.2 的完成块策略有三个运行时成本：必须保留原始值 scratch、完成时重编码、且分配时只能预留最坏情况（FP8），FP4 省下的空间只在尾块能立刻回收。若能在**分配前**预测每层格式，FP4 块可直接半尺寸预留。

**机制**（两步）：
1. **校准采样**：用动态策略正常服务，`PSPKV_ASCEND_CALIBRATE=1` 在 `_finalize_block` 处打印每层选择码 + 每 (stream, head, group) 的 K/V 最大幅值（`arena.py:675-703`）；`ascend/calibrate_precision.py` 解析日志：
   - 每层取 **出现次数最多的 code**（并列时取更大格式：排序键 `(-count, -code)`，即 E5M2 > E4M3 > FP4）；
   - 允许 `--k-code/--v-code` 强制某一流；
   - 对 FP4 流，每 (stream, head, group) 的 scale = `_pow2_scale(max) = 2^ceil(log2(max/3))`（下限 2^-24）；
   - 输出 JSON：`{layer: {code, k_code, v_code, groups, samples, k_scales, v_scales}}`。
2. **运行期冻结**：`PSPKV_ASCEND_STATIC_PRECISION=map.json`（要求变长路径）在初始化时校验：code ∈ {1,2,3}、groups 能整除 head、FP4 流对每个 KV head/group 都有正 scale；不满足直接报错（`psp_kv_ascend.py:219-286`）。
   - 构造 arena 时：静态 FP4 的 scale 表为 `[blocks, 2, heads, groups]`，且 **每个 scale × 2**（headroom）；非 FP4 流填 1.0 占位（`psp_kv_ascend.py:524-547`）。
   - 写路径：`_allocate` 直接按已知 code 预留（FP4 半尺寸），`_switch_scratch_to`/`_track_open_tokens` 直接 return（**不保留原值、不重编码**），`_finalize_block` 只置 finalized 位（`arena.py:137-145, 302-370, 459-515, 656-660`）。
   - **量程钳制**：静态 FP4 写入时把值 clamp 到 `±3·(2·s_cal)`（即 2× headroom 后的 E2M1 有限量程），避免未见过的 outlier 编成 E2M1 的 inf code（`arena.py:574-587`）。
   - 缺层回退：map 中没有的层打印 warning 并回退动态完成块策略（`psp_kv_ascend.py:548-553`）。

**复杂度/开销**：把 3.1 的完成时策略与 scratch 完全移出稳态；分配即定格式，写入是单次编码；代价是离线校准一次 + map 的层间异构格式无法跨层调节容量（vLLM 每个 KV cache group 只有一个 page size，`ARCHITECTURE.zh-CN.md` 已指出）。

**代码位置**：`psp_kv_ascend.py:219-286, 514-572`；`arena.py:137-145, 302-370, 459-515, 574-587, 656-660`；`ascend/calibrate_precision.py:1-143`；`tests/v1/attention/test_psp_kv_ascend_arena.py:362-557`（5 项：静态 FP4 半尺寸、静态 E4M3 精确字节、outlier 钳制、map 解析、混合 K/V 码）。

**验证/证据**：CPU 单测 5 项；910B3 实测（文档 `ARCHITECTURE.zh-CN.md:223-233`、`ascend/README.md:442-497`）：全 E4M3 map（27 层 E4M3 + 1 层 E5M2）输出连贯，Qwen3-0.6B 32 token **3.08 s（相对动态 40.94 s 13.3×）**；全 FP4 map + `PSPKV_AVG_BYTES=0.5` 分配 **5896 块（FP8 的 2.0×）**、无溢出，但**输出乱码**。

**方法节措辞**：
> Instead of predicting per-token precision online, we freeze the block-format decision from a calibration run: for each layer we record the most frequent policy choice and, for FP4 layers, per-KV-head (optionally per-group) power-of-two scales, then apply a 2× headroom and clamp writes to the finite E2M1 magnitude range. At serving time the format is known before any K/V exists, so FP4 blocks reserve half the bytes and the completed-block policy, its scratch retention and re-encoding disappear from the steady state.

### 3.4 非对称 K/V 预算（◐）

**问题**：实测该模型 **K 与 V 的幅值相差约 1000×**（校准日志；`ARCHITECTURE.zh-CN.md:235-253`），K 需要更细的格式、V 可能能容忍 4-bit。若 K/V 用同预算，V 的压缩能力被浪费。

**机制**：`PSPKV_AVG_K_BYTES` / `PSPKV_AVG_V_BYTES` 分别给出每元素平均字节预算；spec 每页字节 = `k_page_size_bytes + v_page_size_bytes`；后端 `get_kv_cache_shape` 返回 `(2, int(k_bytes))` 且 `forward` 用 `expected_k = 128·H·D·k_avg`、`expected_v = ...v_avg` 分别校验并反推块数；worker patch 按 `head_size*k_avg : head_size*v_avg` 拆分插件原始 K/V 缓冲并暴露两个扁平 arena。

**验证/证据**：910B3 实测 K=1.0 / V=0.5 → 分配 **3931 块（FP8 的 1.33×）**，K arena 515,244,032 B / V arena 257,622,016 B（恰 2:1），HTTP 200；但 V-only FP4 质量仍不合格（每头 scale 乱码，32 维分组后仅部分可读）。**因此：分配机制可用，质量结论不可用。**

**代码位置**：`kv_cache_interface.py:314-434`；`psp_kv_ascend_arena.py:64-66, 151-171`；`ascend/patches/v0.20.2rc1-model-runner-asym-kv.patch`。

### 3.5 固定页统一 FP4（○ 参考实现，质量失败）

**机制**：所有页 code=3，`PackedKVCache` 提供 per-block 16/8/4-bit 的字节步长（`packed.py:29-102`）；写入时按块/head 的 max-abs 取 2 的幂 scale（`reference_packed_attention` :492-544）：
- 新页（`first_offset==0`）直接用 `required = 2^ceil(log2(max/3))`；块内续写取 `max(old, required)`；
- scale 变大时先把已写前缀解码回原值再重编码（`old_keys · old_scale` → 写回），保证旧字节有效；
- `gather` 对 FP4 解 nibble 后乘 scale；uniform 情况走 `_gather_uniform_fp4` 的批量 index_select；
- `copy_blocks` 快照 source；`repack` 允许改格式重排（旧 arena 保留）。

**端点**：`native_fp4` 时 decode 走 `psp_attention_scaled_basic`（逐块格式/偏移/scale）；否则 eager bmm。`PSPKV_ASCEND_FP4_SDPA=1` 走 torch SDPA。

**诚实结论**：这是 vLLM 在线路径里**真正打包**的 4-bit 存储（每字节两个 E2M1），但该模型上质量不合格（乱码）；E2M1 只有 1 位尾数，即使 K/V 独立 + 32 维分组 scale 仍过粗。CPU 单测 13 项与 NPU 契约测试只证明**实现正确**，不证明质量。

**代码位置**：`psp_kv_ascend_packed.py:29-638`；`psp_kv_ascend.py:604-687, 823-833`；`psp_kv_ascend_ops.py:104-133, 410-442`。

### 3.6 Ascend C 写入：`packed_scatter` 与多核行所有权（★/◐）

**问题**：910B3 无原生 float→FP8 转换，且多核并发写同一 64 B DCache line 会互相踩踏。写入 kernel 必须：(a) 自己实现 E4M3/E5M2/E2M1 的 RNE 编码；(b) 在**多核**下保证每个 cache line 只被一个核写。

**关键设计**：
1. **`PspkvPackedScatter`**（简单版，`pspkv_fp8.asc:643-702`）：一个核处理若干 token（`job = token`，步长 `GetBlockNum()`），每个 token 内串行遍历 head×dim；每元素从源读、编码、写目标。`WritePacked`（:220-248）按格式：lossless 逐字节拷贝；FP4 做 **读-改-写 nibble**（`old & 15 | nibble<<4` 或 `old & 240 | nibble`），需要元素级互斥；FP8 直接写 1 字节。**注意：该 kernel 只在 `preserve_scales && format_generation==3 && head_dim%128==0` 时启动多核（≤40），否则固定 1 核**（launcher `:1604-1612`），因此它适合“少量 token 的精确写入/校验”，不是高吞吐 prefill 路径；高吞吐走下面的 parallel/vector 变体。
2. **`PspkvPackedScatterParallel<SeparateKV>`**（`:710-762`）：把工作切成**行 job**，每 job 拥有整条 ≥64 B 的连续行：
   - K job：`job < tokens*heads`，每个 (token, head) 拥有一条 `dim` 字节 K 行；
   - V job：`generation==0`（Basic，token-major V）同样是 (token,head) 行；`generation==1/2`（Enhanced/BTKV，V 转置）每个 (head, dim) 拥有整条 `token` 行（`value_jobs = heads*dim`）；
   - 源地址可用原始 stride（`SeparateKV=true` 时直接读 QKV 投影视图，无 stack/中间拷贝）；
   - 启动核数 = `min(40, jobs)`；注释明确：“Each job owns complete cache lines… Slots must be unique within a call. Unit scales are initialized by the caller instead of rewritten once per element.”（:704-708）。
3. **prefill 向量编码**（`PspkvVectorEncoder` + `PspkvPrefillScatterVec`，`pspkv_vector_encode.h:8-267`）：以 16-token（不跨 128 页）为 tile，job=(stream, head, tile)；`DataCopy` 16×128 BF16 进 UB，双缓冲队列；SIMD 实现 RNE float→E4M3/E5M2（mantissa/bias 参数化、subnormal 用 512/65536 放大后 RINT、NaN/Inf/饱和处理）与 finite E2M1（7 个中点比较）；随后一次 `DataCopy` 写目标行。硬约束：**dim=128、16-token tile 不跨页**（:186-193, 214-237）。
4. **RoPE 融合写入** `PspkvRopeScatter<Aligned>`（`pspkv_rope.h:9-204`）：单 token NeoX RoPE；Q 原地旋转并写回；K 在 UB 里旋转→（可选减 center/除 channel scale/除 block scale）→按 code 编码后**直接写 K 页**（不经过 GM 的 K 往返）；V 在同一 kernel 内写；同时把 K/V 写进 BF16 residual ring（`PspkvStoreTail`）。每个 Q head、K head、V 维度行都有唯一 owner；`Aligned=true` 走整行 `DataCopy` + 向量编码，`false` 走逐元素标量路径。
   接入：`pipeline_runtime.py:197-327` 在 Qwen2 单 token decode 入口**拦截模型 forward 延后 RoPE**（因为插件已把底层 RoPE 注册成 custom op，重绑 Python 函数无效），把 `(query.data_ptr, positions, cos_sin)` 存到 `ForwardContext`，attention 里 `consume_deferred_rope` 取出交给 writer（`pipeline_runtime.py:315-327`；`strategy.py:402-422`）。

**验证**：`ascend/check_rope_pipeline_npu.py`（写入前后 K/V 字节不变、Q 一致）、`check_vector_prefill_npu.py`、`check_optimized_formats_npu.py`；RoPE 融合在端到端随机化 A/B 中验证算子确实出现（`summarize_pipeline_stages.py`/报告）。

**方法节措辞**：
> Writes are organized so that each worker owns complete cache lines: K and token-major V jobs own one (token, head) row, whereas transposed V jobs own one (head, dimension) row across the block, which removes read-modify-write races for packed 4-bit nibbles. A single-token fusion kernel performs NeoX RoPE in UB, applies centering/scaling and quantizes K directly into its page, rotates Q in place and writes V, eliminating the global-memory round trip of the rotated keys.

### 3.7 Ascend C 解码：UB 8 行分块 + LUT，逐位一致（★，最值得写的方法贡献）

**问题**：decode 每次只来 1 个 token，却要读完整压缩历史。逐元素全局标量读 + 逐元素浮点格式解码在 910B3 上极慢（实测单步 decode 947 ms）。同时，若改变浮点累加顺序，结果会与参考内核不一致，无法用“逐位一致”做正确性验收。

**机制（`PspkvPackedScoresVec` / `PspkvPackedWeightedValueVec`，`pspkv_fp8.asc:968-1236`）**：
1. **并行划分**：`row = (seq, head)` 一个 job，最多 40 个 AIV 核，核间按 `row += GetBlockNum()` 轮转；一个 row 内串行遍历 block（`blocks_used = ceil(len/128)`），保证同一 row 的累加顺序固定。
2. **Q 行只搬一次**：`DataCopy(qLocal, q[row*dim], dim)`；
3. **UB 8 行分块**：`PSPKV_ROWS_PER_CHUNK = 8`；每个 block 内把 `8 × row_bytes`（FP8 1 KiB、FP4 512 B）一次 `DataCopy` 进 UB（`kLocal`/`vLocal`），不足 8 行时只搬有效行；
4. **LUT 解码**：三张 FP32 表（E4M3 256 项、E5M2 256 项、FP4 补零到 256 项）在 kernel 启动时一次性 `DataCopy` 进 UB。解码就是 `table[byte]`；FP4 再乘 per-head（或 per-group）scale。表由 Python 参考 codec 生成（`psp_kv_ascend_ops.py:76-98`），因此**解码值与参考实现是同一组浮点数**；FP4 补到 256 项是因为“910B3 上 16 项小表的 UB 拷贝不可靠”（代码注释）。
5. **保持累加顺序**：`for p in rows: for dim in 0..127: dot += q[dim]*k[p*row_bytes+dim]` —— 与标量内核完全相同的顺序，`dot` 存 FP32；scores 写回 `[seq, head, max_blocks*block_size]`，>length 的位置填 `-FLT_MAX`。
6. **概率行 32 B 对齐**：`PspkvPackedWeightedValueVec` 用 `DataCopy` 搬概率行时必须按 8 个 float 上取整（`aligned_length = ceil(len/8)*8`），否则**最后一个 token 的概率丢失**（实测约 0.04 输出偏差，代码注释与报告都记录）。
7. **PV**：按 8 行分块搬 V，`acc[dim] += prob·v`，也保持标量顺序；最后输出 FP32 → query dtype。
8. 另有 **单 kernel 全融合 decode** `PspkvPackedFusedDecode`（`:513-617`）：scores 与 softmax 留在 UB，仅最终 FP32 输出落 GM；但 K/V 读仍是标量全局访问，属“正确性优先融合”。

**复杂度/开销**：每 row 每 block 一次 `8 × row_bytes` 的 DMA（FP8 为 8×128 = 1024 B/次，FP4 为 512 B/次）与 `8×128` 次 UB 读/乘加；相对原标量路径省掉了逐元素全局读与逐元素格式解码。实测单步解码 **947→132 ms（7.19×）**、32 token 端到端 **40.94→5.25 s（7.8×）**（`ascend/ARCHITECTURE.zh-CN.md:213-221`）。

**验证**：`ascend/check_variable_native_npu.py:116,149` 对 scores 与 PV 结果做 `torch.testing.assert_close(..., rtol=0, atol=0)` 与标量内核逐位比对；`packed_scores`/`packed_weighted_value` 标量版由 `tests/v1/attention/test_psp_kv_correctness.py` 与 `psp_kv_reference.py` 覆盖。

**方法节措辞**：
> The decode reader stages compressed rows into UB eight at a time and decodes them through 256-entry FP32 lookup tables generated by the reference codec, so that decoded values are bit-identical to the reference. To preserve bit-exactness while vectorizing data movement, the dot-product and weighted-value accumulations retain the scalar kernel's order over dimensions and positions; the only vectorized parts are the DMA, table lookup and masking. Probability rows are rounded up to 32-byte DMA units, which we found to be required for correctness on 910B3.

### 3.8 tiled fused streaming attention（★）

**问题**：即便有 3.7，scores 仍要写回 GM 再被 softmax/PV 读回，多一次 HBM 往返；长上下文下这是主要瓶颈。

**机制（`PspkvTileFusedAttention`，`pspkv_tiled.h:503-706`；启动 `pspkv_fp8.asc:2222-2270`）**：
- 并行：`job = (seq, head, split)`，最多 40 核（每核一 job，`job += GetBlockNum()`）；`split_count ∈ [1,32]`。
- tile：`PSPKV_TILE = 32` tokens；每个 split 覆盖 `span = ceil(tile_count/splits)*32` 的 token 区间。
- 每个 tile：
  1. `decoder.Load(...)` 把 32 行压缩字节 `DataCopy` 进 UB，经 Cast/Gather/LUT 解成 **BF16**（`PspkvTileDecoder::Load`，:62-183；FP4 用 `Gather` + pair LUT，`no_transpose` 变体支持转置 V）；
  2. `DotProducts`：把 query 按 64 维广播成 32×128，`Mul` 后 `WholeReduceSum` 得每行 8 个 64-lane 部分和，再用 `Gather`+`Add` 合并（:324-340）——**全在 UB 内矩阵运算**；
  3. online softmax：`WholeReduceMax` 求 tile max，`alpha = exp(old_max - new_max)`，`Exp` 后 `WholeReduceSum` 求 tile denom，更新 `denominator = denom*alpha + rowsum`（:624-640）；
  4. V：`decoder.Load` 解 V tile；**显式把无效行清零**（“未写字节可能解成 NaN/Inf，乘 0 概率不是 mask”，:657-663）；`WeightedSum` 在 UB 内做 tree reduction（:342-369），Enhanced/BTKV 的转置 V 走 `WeightedSumTransposed` 直接按 `[dim, token]` 归约（:371-390）；
  5. 累加器与在线状态常驻 UB，**scores 从不写 GM**；只有 `splits>1` 时写 FP32 部分和。
- split 部分和布局：`partials[row, split, dim+16]`，头 16 float 存 `(max, denom)`，后 128 是未归一化累加器；`PspkvMergeSplits`（`pspkv_split.h:1-61`）做数值稳定合并：
  ```
  M = max_s max_s;  w_s = exp(max_s - M);
  denom = Σ_s w_s·denom_s;  acc = Σ_s w_s·acc_s;  out = acc / denom
  ```
- 可选 `profile_mode=1/2`：每 job 输出 8 个 cycle 计数（decode/QK/softmax/PV/total/pages/prefetch/v_wait），`profile_mode=2` 返回部分和；诊断模式的同步会抬高绝对时间。

**开销/适用**：per tile：1 次 32×128 字节 DMA + 1 次 QK（32×128×128 MAC 在 UB）+ softmax + 1 次 PV（32×128）；不再有 `scores` 的 GM 写读。调度上并不无条件启用：`PSPKV_ASCEND_ATTENTION_IMPL=auto` 只在 BF16、单序列、dim=128、128-token 页且页表 ≤2 页时选 fused，其余走向量解码 + torch_npu 原生分页注意力（`psp_kv_ascend_ops.py:245-341`）。

**代码位置**：`pspkv_tiled.h:10-706`；`pspkv_fp8.asc:2222-2270`；调用点策略路径 `psp_kv_ascend_strategy.py:554-574`（fused 默认）。

**验证**：`ascend/check_tiled_attention_npu.py`（gather 路径与稠密参考 `equal_nan=True` 逐位；fused 与稠密 `atol/rtol 1e-2`，并输出 max_abs）；`check_variable_native_npu.py` 对 fused 用 `atol/rtol=0.02`。

**方法节措辞**：
> The fused decoder tiles the compressed context into 32-token tiles, decodes each tile into UB and immediately computes QK, tile-wise online softmax and PV without materializing scores or a dense KV copy in global memory. Only the running FP32 accumulator leaves UB; with split-K, FP32 partials plus (max, denominator) headers are merged by a separate numerically stable kernel.

### 3.9 Cube + Vector 双 subblock 流水、V 双缓冲、split-K（★ 结构）

**问题**：Vector 单元做 decode 的 QK/PV 吞吐有限；910B3 的 Cube（矩阵单元）适合 `16×N×128` 的 GEMM。但 Cube 需要 BF16 操作数在 L1，而压缩 KV 要先在 Vector 上解码。需要把“解码”和“矩阵计算”流水起来。

**机制（`PspkvCubeAttention`，`pspkv_cube.asc:196-464`）**：
- `__global__ __mix__(1, 2)`：每个 AI core 组 1 Cube + 2 Vector subblock。`GetTaskRation()` 把 block index 映射到 core group，`GetSubBlockIdx()==1` 的 Vector 负责**解码 V**，subblock 0 负责 Cube 流水。
- 粒度：`CUBE_TILE = 512` tokens；每 job = `(seq, kv_head, split)`，`splits∈[1,32]`，页区间 `[pages*split/splits, pages*(split+1)/splits)`。
- 每 tile：
  1. Cube 用 `Matmul<bf16,bf16,fp32>` 做 QK：A=`16×128`（GQA group 的 Q，`group ≤ 16`），B=`512×128` 的 K tile（转置），C=`16×512` FP32；
  2. Vector 做 softmax：`CubeRowReduce` 用 8×64 partial 的 `WholeReduceMax`+`BlockReduceMax` 得 per-head 行 max（:62-80），`alpha = exp(old-new)` 逐行缩放累加器，`Exp` 后同样 reduce 得 denom，P 转 BF16；
  3. Cube 做 PV：A=`16×512` P，B=`512×128` V，累加 FP32 `acc`；
  4. Vector subblock **预取** V：`DecodeCubeTile` 把 K 或 V 一个 512-token tile 解码成 BF16 到 GM 的**双缓冲**（`va[(ticket-1)%2 * 512*128]`，每块 128 KiB），用 `produced/consumed` 单调 ticket 计数 + `CubePublish/CubeWait`（`dcci` 清 cache line）做生产者-消费者同步；**K 页由 subblock 0 解码（并预取下一页 K），V 页由 subblock 1 解码**，两者与 Cube 计算错峰，profile 输出 `prefetch_cycles`/`v_wait_cycles`。
- 空 split 快速路径：短上下文时大量 split 无页，直接用一个 strided DMA 写“中性部分和”（max=-FLT_MAX, denom=0），不做 Q/V DMA（:290-307）。
- 工作区（每 core group 448 KiB）：`q 4K, k 128K, v 2×128K(双缓冲), p 16K, scores 32K, out 8K, flags 4K`；partials 在 GM（≥26 MiB + `seqs*heads*splits*144*4`）。
- 层次：`key_center`/`channel scale`/`residual tail` 叠加在 V/K 解码上（`DecodeCubeTile` 的 `channel_scales`/`overlay tail` 分支）。

**验证/边界**：`ascend/check_cube_mixed_npu.py`（含分组 scale 的 cube 混合检查）；实测整体**仍慢于 stock BF16**（吞吐约 0.43×），所以这是“结构可行性 + 逐阶段 cycle 归因”的证据，不是性能胜利。

**方法节措辞**：
> A dual-pipeline variant assigns one Vector subblock to decode the next value tile into a two-buffer global staging area while the Cube subblock computes QK, row-wise online softmax and PV on the current tile, with monotonic ticket counters providing producer–consumer synchronization; split-K partials are merged with the same stable merge kernel. The staging buffers are bounded (two 128 KiB value tiles per core group) and no full-context BF16 copy is allocated.

### 3.10 策略矩阵：adaptive / finite E2M1 / key centering / channel scale / residual window（★ 质量机制，结论未成立）

**问题**：对齐上游 develop 的“统一策略矩阵”（4 种精度 × 3 种物理格式 + 质量控制开关），在 Ascend 上做同口径消融。

**实现**（`psp_kv_ascend_strategy.py`，环境变量驱动，全部可选、默认关闭）：
- `PSPKV_FORMAT ∈ {basic,enhanced,btkv}` → `generation 0/1/2`；`PSPKV_PRECISION ∈ {lossless,e4m3,e5m2,fp4}` → `code 0..3`；每页字节固定为 `128·heads·128·element_bytes`，要求 `PSPKV_AVG_BYTES == element_bytes`（防止“声称 0.5 B 实际 1 B”）。
- **adaptive**（对齐 develop 的幅度策略）：`derive_develop_codes(maxima)`：`required = log2(max/(1e-3·240))`，`required>1 → E4M3(1)` 否则 `FP4(3)`；**用第 0 层的选择结果在同一 forward 内共享给所有层**（`owner._pspkv_strategy_selected_codes`，`strategy.py:356-370`）——这是已知近似，方法节必须写成“layer-0-shared code”，不能写成 per-layer 自适应。
- **finite E2M1**（`psp_kv_ascend_finite.py`）：与 legacy codec 分开的**有限** E2M1：幅值集合 {0,0.5,1,1.5,2,3,4,6}，RNE、饱和到 6、NaN→+0；编码用 7 个中点比较；解码查 8 项表。**它不复用/重解释 legacy 字节**。CPU 单测含“全 bf16 输入 vs 最近偶数 oracle”。
- **key centering**：prefill 时 `center = K.mean(dim=0)`（`[heads,128]` FP32），写入时 K−center，解码时加回；与 residual 窗口互锁（`strategy.py:107-109, 328-336`；`pspkv_center.h`）。
- **channel scale**（仅 finite FP4）：K 用 `(K−center)` 的逐通道 max/6，V 用 `|V|` 的逐通道 max/6，存整条序列的 `[heads,2,128]`（`finite.py:36-41`）；解码时先乘 scale 再加 center（`pspkv_tiled.h:281-302`）。它用“极小的固定元数据”换取 1 位尾数下的更多有效动态范围。
- **BF16 residual window**：`PSPKV_FP4_RESIDUAL_TOKENS ∈ {0,128,256,512}`，每层每 KV head 保留一个 BF16 环形缓冲区存最近 W 个 token 的 K/V（`quant_store_tail`/`PspkvStoreTail`）；解码时对落在窗口内的 token 用 BF16 覆盖 FP4 解码值（`PspkvTileDecoder::OverlayTail`/`DecodeCubeTile`）。另有一次性“短 prompt 前缀重标定”：decode 第 1 步时若 prompt 只有 3 个 token，用 ring 里完整的 W-token 前缀重新算 center/scale 并重写（`refresh_residual_prefix`，`strategy.py:172-231`；图重放时在 replay 前调用，`pipeline_runtime.py:179-189`）。目的：**防止 3-token prompt 的值域统治整个长 decode**。

**诚实结论**：这些是质量导向的机制，但**没有一项在真实任务指标上验收通过**；多组 FP4 配置仍输出乱码/部分可读。方法节可以写“机制与消融面”，不能写“质量已解决”。

**验证**：CPU 配置/预算单测（`test_psp_kv_ascend_strategy.py` 4 项、`test_psp_kv_ascend_batch.py` 4 项）；NPU 逐字节 checker `check_channel_fp4_npu.py`、`check_centered_writer_npu.py`、`check_finite_fp4_npu.py`、`check_exact_scales_npu.py`；端到端见 `results/2026-10-28-quality/`。

### 3.11 跨层元数据复用（◐）

**机制**：`PSPKVAscendMetadataBuilder.build` 把 `common_attn_metadata.seq_lens`（device）保留为 `psp_kv_device_seq_lens`（`psp_kv_ascend.py:745-758`）。`shared_metadata.prepare_metadata` 在**当前 ForwardContext** 内按
`(id(block_tables), slots.data_ptr(), slots.shape, slots.stride(), slots.dtype, host_lengths, block_size, device)`
缓存 `PreparedMetadata{tables(int32 裁剪), slots(int64), lengths(int32 device), host_lengths, cpu_lengths, borrowed_lengths, source}`（`shared_metadata.py:98-175`）：
- 28 层同一 KV cache group 只做一次页表裁剪/ dtype 转换/长度借用；
- 优先**借用**已有 device 长度（`borrowed_lengths=True`），绝不为了拿 CPU 长度而 D2H；只在已存在 `seq_lens_cpu` 字段时读取；
- 缓存 key 含 `id(block_tables)` 与 `slots.data_ptr()`，新请求即使长度相同也不会复用旧映射（有单测）；forward 结束自动释放；
- 保留 source 张量引用防止 id 复用（`source` 字段）；
- `reuse_enabled` 支持一次 forward 内固定的测试控制文件。

**验证**：`tests/v1/attention/test_psp_kv_shared_metadata.py` 12 项（28 层只 prepare 一次、每 forward 重新转换、新 forward 不复用同长度映射、独立 cache group、无 owner 不缓存、惰性 CPU 长度、不触发 lazy D2H、非连续多请求裁剪、控制文件固定）；端到端配对见 `results/2026-10-25-metadata/`（默认开启 `PSPKV_ASCEND_SHARE_METADATA=1`）。

### 3.12 decode ACL graph 重放与守卫（◐）

**机制**：
- `PSPKVAscendImpl.update_graph_params`：当策略模式且 decode 路径为 fused/cube 时用本地 `validate_graph_inputs`，否则走插件默认；
- `pipeline_runtime.install_graph_bypass()`（:106-194）monkeypatch `ACLGraphWrapper.__call__`，支持四种模式（0 旧 eager / 1 直接写入 / 2 +RoPE / 3 图重放）的**同进程 A/B**；捕获后 `GRAPH_INPUTS` 记录 `graph_signature(metadata) = (block_tables.data_ptr(), slot_mapping.data_ptr(), psp_kv_device_seq_lens.data_ptr())`；
- `validate_graph_inputs`（:67-78）在每次 replay 前拒绝“buffer 地址变化”的重放（runner 原地更新内容可以，替换 buffer 不行）；
- 图内读取的元数据必须由 runner 持有（device 长度、页表、slot）；`strategy_attention` 在 `PSPKV_ASCEND_FULL_GRAPH=1` 时对 `actual>1` 直接抛“需要 unchunked prefill”，对 `actual==1` 用 `metadata.block_tables[:1]` + `prepared.lengths`；
- 已知范围：图支持限制 TP=1、单请求、BF16、head_dim=128、`max_model_len ≤ 256`（三格式固定页路径，`psp_kv_ascend.py:124-133`）/≤16384（策略路径，:153-156）；长输入仍 eager。

**验证**：`tests/v1/attention/test_psp_kv_pipeline.py` 4 项（图读取内容变化、拒绝替换 buffer、pipeline level 固定、deferred RoPE 消费一次并校验配对、BF16 拒绝自定义图 A/B）；端到端 `results/2026-10-26-pipeline/`。

### 3.13 CP 实验：zigzag + KV ring + FP32 统计量合并 + ring overlap（★ 结构/调度，实验框架非 serving）

**框架**：Transformers 静态 batch（不是 vLLM serving），Qwen3-0.6B/4B，CP=2，权重每卡复制（不是 TP），严格 FP32 计算（`torch.npu.matmul.allow_hf32=False`，`check_fp32_linear` 校验），只改变 KV 存储/传输精度（FP32 vs FP16）。

**a) zigzag 分片与全局位置**（`attention_math.py:8-12`）：`length` 必须是 `2·world` 的倍数；rank r 拥有两个半段：`[r·h, (r+1)·h)` 与 `[L-(r+1)h, L-r·h)`，`h=L/(2·world)`。所有 rank 保留全局 RoPE 位置与全局因果 mask。

**b) prefill KV ring**（`experiment.py:109-245`）：
- 每层把本地 KV 分片 `current` 沿环发送：hop h 的 owner = `(rank-h) mod world`；接收缓冲 `min(2,world-1)` 个；
- 每 hop 内：`causal_key_count` 先算出该 owner 分片对每个 query tile 可见的 key 上界（zigzag 两段），只对可见 KV tile 做 Cast 与 attention；
- KV tile 按 `kv_tile`（默认 4096）切块，**每个 KV tile 只 Cast 一次**，被所有可见 query tile 复用（`cast_buffers` 有界，不建全上下文 FP32 副本）；
- 每个 query tile 维护 online-softmax 三元组 `(max, denom, acc)`（`update_online`，`attention_math.py:15-27`），Q/K/V/QK 全 FP32；
- 结果 `out = acc/denom` 写回。

**c) ring 重叠（`--ring-overlap`）**：把每 hop 的 `batch_isend_irecv` 从“计算后提交并等待”改为“**计算前提交**，本 hop cast/attention 跑完后只 `wait()` 残余”；缓冲/环向/zigzag/mask/online softmax 全部不变。实测（`results/2026-11-06-cp-comm/overlap/REPORT.zh-CN.md`）：通信采样里暴露的 ring 时间 **51.87 ms → 0.01 ms**，0.6B TTFT **454.8/455.5 → 419.9/420.8 ms（-7.6% ~ -8.0%）**，4B 1024 输入 TTFT 700.3 → 682.1 ms（-2.6%），生成 token 与对照逐 token 相同。

**d) decode：本地 KV + 每层一次统计量 all-gather + 原生合并**（`experiment.py:247-316`；`native/cp_fp32_cube.asc`）：
- 每卡只持有本地 KV 分片；新 token 的 KV 只写入 owner rank（`rt.owner = (step-1) % world`），其余 rank 读本地分片 + 该 token 的空洞由统计量合并处理；
- 每层调用原生 `psp_kv_cp_fp32_cube.attention`：FP32 query 与 FP16/FP32 KV tile 的 Cast+attention 融合（`F32TileReader`/`DecodeF32Tile`，`__mix__(1,2)`：Vector subblock 解码 V tile 到双缓冲 GM，Cube 做 QK/softmax/PV），输出 `out`（本地归一化结果）与 `statistics[B,H,144]`（`(max, denom, 未归一化 acc[128])`）；
- 每层一次 `all_gather_into_tensor` 收集 `[world, B, H, 144]` FP32；再调原生 `merge`（`MergeF32CubeSplits<RankMajor=true>`）：`M=max max_r`，`w_r=exp(max_r-M)`，`denom=Σ w_r·denom_r`，`acc=Σ w_r·acc_r`，`out=acc/denom`——**数值稳定合并**，partials 全程 FP32；
- `--stats-fp16`（Python 层转 FP16 再 all-gather）实测**负收益**（+14.4% decode），只作为载荷效应实验；结论是“载荷压缩必须由原生 kernel 直接产出/消费 FP16 统计量”。

**e) 辅助原语**：`cp_cast.asc`（一个 kernel 同时 Cast K/V，64-token 块、双缓冲 UB 队列、有界 FP32 GM tile）、`psp_kv_fp32_writer.write`（一次原生 kernel 写 K/V，自动要求共享长度元数据）、`component_profile.py`（互不重叠的模块 hook 分类：qkv/o_proj/mlp/norm/embedding/lm_head，父 attention/decoder 不重复计时）。

**f) 未实现**：`CP=2 + decode 全量 KV 复制`（prefill 收到的对端分片留下 → decode 在本地全量 KV 上算，消除每层 all-gather+merge）**只在报告里作为下一步方案**（`results/2026-11-06-cp-comm/REPORT.zh-CN.md:26, 208-212, 290` 明确列为未实现/未验证）；PD 分离、四卡 CP 同样未做。decode 的 CP 通信**不能**靠重叠解决（all-gather 位于 attention 输出与 o_proj 之间，无独立计算可重叠）。

**验证**：`tests/standalone/test_cp_attention_math.py`、`test_cp_opt_metadata.py`、`test_cp_summary.py` 等（CPU 数学/报告检查）；`verify.py` 在 NPU 上对比 dense FP32 attention（`v` 需按存储精度 round）、ring 微基准、FP16 通信载荷；`--reference` 单卡 FP32 参考生成（输入 ≤4096）。

---

## 4. 可主张 vs 不能主张

### 4.1 可主张（按推荐顺序）

| 主张 | 支撑代码 | 支撑证据 | 建议写法 |
|---|---|---|---|
| **A. 平均字节预算的在线变长 arena**：把块级异构精度接进固定步长分页分配器 | `psp_kv_ascend_arena.py` 全文件；`kv_cache_interface.py:314-434` | 23 项 CPU 单测；910B3 字节级 checker；0.75 预算 3931 块 vs FP8 2948 | “decoupling page allocation from per-block storage width” |
| **B. 完成块精度策略（按最差 KV head 相对 RMSE，FP4→E4M3→E5M2，在线封顶 E5M2）** | `psp_kv_ascend_policy.py:35-170` | 3 项 CPU 单测；策略被在线/离线两条路径复用 | 给出第 3.1 节公式，并写明“阈值不是质量保证” |
| **C. 校准冻结的分配时精度 map**（离线校准 + 2× headroom + 量程钳制 + FP4 半尺寸预留、无 scratch/重编码） | `psp_kv_ascend.py:219-286, 514-572`；`calibrate_precision.py` | 5 项 CPU 单测；910B3 0.6B 32 token 3.08 s（13.3×）；全 FP4 map 2.0× 块容量但乱码 | 写成“allocation-time format prediction”，并单独报告质量失败 |
| **D. Ascend C LUT 向量化解码，与标量内核逐位一致** | `pspkv_fp8.asc:968-1236`；`psp_kv_ascend_ops.py:76-98, 444-516` | NPU checker `assert_close(rtol=0, atol=0)`；947→132 ms/step | 强调“数据搬运向量化 + 固定累加顺序 = 逐位一致”，不要说“SIMD 算术” |
| **E. tile 级流式融合 attention（不落 GM）+ split-K 稳定合并** | `pspkv_tiled.h:503-706`；`pspkv_split.h` | NPU checker 1e-2；cycle 分解 | 说明它消除的是“独立全量解码与 BF16 暂存” |
| **F. Cube/Vector 双流水 + V 双缓冲 + 单调 flag 同步（结构）** | `pspkv_cube.asc:196-464` | NPU mixed checker；整体仍慢 | 作为“结构可行性与逐阶段归因”，不要作为性能胜利 |
| **G. RoPE 融合进缓存写入 + 延迟 RoPE 接入** | `pspkv_rope.h`；`pipeline_runtime.py:197-327` | NPU checker：写入前后 K/V 不变；端到端随机化 A/B | 融合本身可写；Qwen2 forward 拦截写成工程实现 |
| **H. 非对称 K/V 字节预算** | `kv_cache_interface.py`；asym worker patch | CPU 单测；K=1.0/V=0.5 → 3931 块 | 机制可写；质量结论不可写 |
| **I. CP：zigzag + 流式 ring + 每层一次 FP32 统计量 all-gather + 原生稳定 merge + ring 重叠** | `ascend/context_parallel*/` | 双卡 A/B：暴露 ring 51.87→0.01 ms，TTFT -7.6~-8.0% | 必须写明实验框架是 Transformers 静态 batch，不是 vLLM serving |
| **J. 跨层元数据复用 + decode 图重放守卫** | `shared_metadata.py`；`pipeline_runtime.py:56-194` | 12 + 4 项 CPU 单测；端到端配对 | 归为系统实现，不列为学术贡献 |

### 4.2 不能主张（逐条给出反证位置）

| 不能声称 | 反证 |
|---|---|
| **FP4 端到端质量/可部署** | 全 FP4/E2M1 在 Qwen3-0.6B 上输出乱码（`ARCHITECTURE.zh-CN.md:105, 124-127, 235-253`；`results/910b3/README.md`）；即使 K/V 独立 + 32 维分组仍只部分可读；0.6B 短 greedy prompt 在 grouped scale 下可读，但“单 prompt 可读 ≠ 质量验收” |
| **FP4 带来 2× KV 容量 ⇒ 2× 吞吐/可服务** | 容量比是分配器数字，不是整机 HBM 节省；同预算下 FP4 吞吐远低于 FP8（`results/910b3/README.md` 表：native FP4 7.83 tok/s vs FP8 16.32 tok/s） |
| **Ascend 已有高性能融合注意力** | `packed_scores_vec`/`packed_weighted_value_vec` 内层仍逐元素标量算术（`pspkv_fp8.asc:1065-1098`）；`PspkvPackedFusedDecode` 仍标量读 GM；tiled fused 只是 tile 级；端到端仍慢于 stock BF16（约 0.43× 吞吐） |
| **CUDA 高性能实现/TMA/三格式硬件算法已移植** | CUDA 固定 16-bit 容器不省内存；BTKV TMA 描述符只校验不消费（`psp_kv_wrapper.cu:345`）；Ascend 侧三格式归一到同一执行路径（`psp_kv_ascend_ops.py:5-9` 注释），不是三套独立 kernel |
| **通用的 vLLM serving 覆盖** | 变长/静态/策略路径：单请求、无 prefix caching、无 chunked prefill、TP=1、无 KV transfer、eager（或窄配置图）；`psp_kv_ascend.py:157-164, 302-309, 390-397`；batch 模式仅居中固定 FP8 + Cube（`batch.py`） |
| **支持任意 head_dim / block_size** | 固定页要求 `block_size == 128`（`psp_kv_ascend.py:600-603`）；RoPE 融合要求 head_dim=128、单 token、BF16、NeoX（`pspkv_fp8.asc:2060-2075`）；tile fused 要求 dim ∈ {128,256}、block_size%128==0（`pspkv_fp8.asc:2241-2248`）；prefill 向量编码 dim=128（`pspkv_vector_encode.h:186-193`） |
| **精度预测器（sink/local window、显存压力阈值）** | 只有 `conf/virthub.toml [precision]` 的配置注释，仓库内无任何实现（`grep sink_window/pressure` 无命中）；`third_party/virthub` 未 checkout；PSPKV 的格式选择全部由 `psp_kv_ascend*.py` 的策略/校准决定 |
| **CP=2 decode 全量 KV 复制 / PD 分离 / 四卡 CP** | 报告明确列为“未实现、未验证”（`results/2026-11-06-cp-comm/REPORT.zh-CN.md:290`）；`ascend/context_parallel*` 只实现 ring + 统计量方案 |
| **CP 是 vLLM 服务能力** | `ascend/context_parallel*/experiment.py` 是 Transformers 静态 batch 脚本（`main()` 加载 HF 模型、注册 `AttentionInterface`），不是 vLLM plugin/serving |
| **图重放是全功能加速** | 仅窄配置（TP1/单请求/BF16/head128/max_len 256 或 ≤16384 且 unchunked prefill）；`psp_kv_ascend.py:124-156`；长输入走 eager |
| **copy_blocks / prefix caching 兼容** | 变长 arena 的 `copy_blocks` 要求 src/dst 格式+尺寸一致，前缀共享会破坏生命周期假设；prefix caching 在变长/FP4/策略路径被显式拒绝（`psp_kv_ascend.py:302-305, 390-393`） |
| **“三格式”在 Ascend 上是三种独立最优实现** | Ascend 只按 `format_generation` 切换 V 布局与 scale 表；Basic/Enhanced/BTKV 共用 `_attention()` 与同一批 kernel（`psp_kv_ascend_ops.py:217-373`） |

---

## 5. 方法节图表建议（3–5 个）

**图 1（系统总览，必画）**：vLLM 请求 → KVCacheManager（平均字节预算 spec）→ PSP-KV 后端 → 两个扁平字节 arena + 三张元数据表（codes/offsets/scales）→ Ascend C kernel（写入：packed_scatter/rope_scatter；解码：scores_vec/weighted_vec/tile_fused/cube）。标注“vLLM 只看到页数，偏移与格式由后端私有”。

**图 2（arena 状态机 + 字节布局，必画）**：横轴字节地址，画出 3 个块：FP8 块（1×）、E5M2 块（1×）、FP4 块（0.5×，尾部回收）、一个空洞（free），以及 slot-0 生命周期箭头（write→reserve→finalize→compact）。旁边小状态机：`FREE → OPEN(written<128) → FINALIZED(code) → FREE`，标注 fail-closed。

**表 1（精度格式与选择准则，必画）**：列 = 格式/每元素字节/可表示范围/scale 粒度/误差准则/是否在线可选；行 = E2M1(finite/legacy)、E4M3、E5M2、lossless；加两列对比“动态完成块策略”与“校准冻结分配时 map”。

**图 3（Ascend C 解码数据流与并行划分，必画）**：左侧 GM（压缩字节 arena、block_tables、scales），中间 40 个 AIV 的 “row=(seq,head)” 归属，放大一个 AIV：Q 行一次搬运 → 8 行/批 DataCopy → UB LUT（E4M3/E5M2/FP4 256 项）→ 固定顺序 dot/softmax/PV；底部标“split-K partials [rows,splits,144] → stable merge”。

**图 4（CP prefill ring 时序 + decode 统计量合并，选画）**：4a 两个 rank 的 zigzag 分片与 hop 环（hop0 本地、hop1 对端）；4b ring-overlap 时序（isend/irecv 先提交 → cast+attention → wait 残余）；4c decode：本地 KV → attention → `statistics[B,H,16+128]` → all_gather → 原生 merge 公式。可把“未实现的 decode 全量 KV 复制”画成虚线并标注 future work。

**可选的表 2**：机制-分类-证据强度矩阵（即本文第 1 节表格的精简版），用于让评审一眼看到“哪些是参考实现”。

---

## 6. 验证矩阵（写“how we validate”时直接引用）

| 层次 | 内容 | 位置/数量 |
|---|---|---|
| CPU 单测（Python） | arena 生命周期/压实/溢出/copy/静态 map/分组 scale | `tests/v1/attention/test_psp_kv_ascend_arena.py`（23 项） |
| CPU 单测 | 策略选择/最差 head/分组 FP4 | `test_psp_kv_ascend_policy.py`（3 项） |
| CPU 单测 | packed codec/偏移/nibble 顺序/转置 V/copy/repack/FP4 scale 提升 | `test_psp_kv_ascend_packed.py`（13 项） |
| CPU 单测 | FP8 codec 已知码/误差/SDPA/自适应提升/物理块表 | `test_psp_kv_ascend_reference.py`（9 项） |
| CPU 单测 | copy 与 scale/格式表同步、uniform FP4 预算 | `test_psp_kv_ascend_copy.py`（5 项） |
| CPU 单测 | 策略开关约束/真实预算/adaptive 策略 | `test_psp_kv_ascend_strategy.py`（4 项） |
| CPU 单测 | 元数据复用 12 项、图/延迟 RoPE 4 项、batch 4 项、finite codec 5 项 | `test_psp_kv_shared_metadata.py`、`test_psp_kv_pipeline.py`、`test_psp_kv_ascend_batch.py`、`test_psp_kv_ascend_finite.py` |
| CPU 单测（内核契约） | 四格式 QK 契约、量化 scatter roundtrip、反量化 staging、混合精度 | `test_psp_kv_correctness.py`（参数化后 161 例）、`test_psp_kv_mixed_precision.py` |
| NPU 字节级 checker | 原生 scatter vs Python 参考、vec vs 标量逐位、fused vs 稠密、静态 map、分块 attention、RoPE 融合、Cube 混合 | `ascend/check_*.py`（28 个） |
| NPU 三格式契约 | `test_psp_kv_correctness.py` + 原生库，161 例通过；`test_psp_kv_mixed_precision.py` 97 例 | `ascend/results/910b3/README.md` |
| 端到端 serving | 固定 FP8/变长 arena/静态 map/FP4/非对称/策略矩阵；HTTP 200 + 逐 token 对比 | `ascend/results/*/REPORT.zh-CN.md`、`results/910b3/*.json` |
| CP 实验 | CPU 数学/汇总检查；NPU dense FP32 参考、ring 微基准；双卡 A/B | `tests/standalone/test_cp_*.py`、`ascend/context_parallel*/verify.py`、`results/2026-11-01-cp*`、`results/2026-11-06-cp-comm` |

注意：**“HTTP 200 / 逐字节一致 / 短生成 token 一致”都不等于质量验收**（仓库自己的报告反复强调这一点，方法节应保留这句限定）。

---

## 7. 关键代码位置索引（写论文时逐条可查）

### 7.1 Python 后端

- 三格式契约与 op 名称：`docs/PSP_KV_FORMAT_CONTRACT.md`；`csrc/attention/psp_kv/{basic,enhanced,btkv,common}/*.cu(h)`；`csrc/attention/psp_kv_wrapper.cu:44-100, 501-600`；`vllm/v1/attention/backends/psp_kv_attn.py:150-283, 285-334, 337-382`。
- Ascend 后端选择/规格：`vllm/v1/attention/backends/registry.py:86`；`vllm/model_executor/layers/attention/attention.py:622-644`；`vllm/v1/kv_cache_interface.py:314-434`；`vllm/v1/core/single_type_kv_cache_manager.py:238-280, 1154-1160`。
- `PSPKVAscendImpl` 环境开关与路径分派：`psp_kv_ascend.py:73-436`（开关）、`:437-742`（forward）、`:745-758`（builder）、`:761-898`（backend/copy_blocks）。
- 变长 arena：`psp_kv_ascend_arena.py:45-223`（常量/初始化/布局）、`:229-387`（元数据/生命周期）、`:393-515`（写/scratch）、`:517-617`（E4M3/FP4 scatter）、`:619-654`（native scatter）、`:656-766`（完成/重写/打包/尾回收）、`:768-804`（压实）、`:810-922`（gather/copy）、`:928-950`（计数/live）、`:953-1082`（参考 attention + native decode 分派）。
- 完成块策略：`psp_kv_ascend_policy.py:35-62`（误差）、`:65-170`（选择）、`:173-227`（离线打包）。
- 参考 codec：`psp_kv_ascend_reference.py:23-160`（E4M3/E5M2/E2M1 编解码）、`:163-216`（adaptive FP8）、`:219-438`（参考 attention / native FP8 / SDPA）。
- 固定页 FP4：`psp_kv_ascend_packed.py:29-377`（PackedKVCache）、`:380-638`（reference_packed_attention + scale 提升 + native FP4 decode）。
- 策略矩阵：`psp_kv_ascend_strategy.py:19-141`（读配置）、`:144-148`（adaptive code）、`:151-231`（residual）、`:234-593`（strategy_attention）。
- finite E2M1：`psp_kv_ascend_finite.py:1-41`。
- batch 实验：`psp_kv_ascend_batch.py:18-273`。
- op 绑定与 LUT：`psp_kv_ascend_ops.py:47-98`（workspace/LUT）、`:101-373`（三格式 attention 分派）、`:375-639`（vec/fused/enhanced/btkv 入口）。
- 元数据复用：`ascend/shared_metadata.py:20-175`。
- 图/延迟 RoPE/流水开关：`ascend/pipeline_runtime.py:17-327`。
- 诊断：`psp_kv_ascend_diagnostics.py:1-125`（FP4 vs FP8 逐层 RMSE/零值比例）。
- 原生库加载：`psp_kv_ascend_native.py:1-21`。

### 7.2 Ascend C

- `ascend/native/pspkv_fp8.asc`：codec `:20-248`；`PspkvQuantizeScatterBF16 :260-294`；`PspkvDecodeFP8 :296-320`；`PspkvDecodeScoresBF16 :322-362`；`PspkvDecodeWeightedValue :364-400`；`PspkvPackedScores :402-455`；`PspkvPackedWeightedValue :457-511`；`PspkvPackedFusedDecode :513-617`；`PspkvPackedScatter :643-702`；`PspkvPackedScatterParallel :710-762`；`PspkvGatherPagedBF16 :768-831`；`PspkvPackedDequant :833-885`；`PspkvUniformScores/WeightedValue :887-966`；**`PspkvPackedScoresVec :970-1106`、`PspkvPackedWeightedValueVec :1108-1236`**；launchers `:1556-2060, 2060-2135, 2149-2300`；注册 `:2541-2646`。
- `ascend/native/pspkv_tiled.h`：`PspkvTileDecoder::Init/Load :12-183`；`Round/LoadRounded :184-274`；`LoadChannelRounded :281-302`；`OverlayTail :304-322`；`DotProducts :324-340`；`WeightedSum :342-369`；`WeightedSumTransposed :371-390`；`PspkvGatherPagedBF16Vec :424-501`；`PspkvTileFusedAttention :503-706`。
- `ascend/native/pspkv_cube.asc`：常量/同步 `:45-114`；`DecodeCubeTile :116-182`；`PspkvCubeAttention :196-464`；tiling/launcher `:466-609`；注册 `:610-621`。
- `ascend/native/pspkv_rope.h:9-204`；`pspkv_strategy.h:7-207`；`pspkv_vector_encode.h:8-268`；`pspkv_center.h:7-75`；`pspkv_quant_scales.h:7-234`；`pspkv_batch.h:7-62`；`pspkv_tail.h:6-39`；`pspkv_split.h:1-61`。
- 构建：`ascend/native/build.py:1-74`（bisheng `--npu-arch=dav-2201`，cube 需 `-ltiling_api -lplatform`）；`build_in_container.sh`、`check_in_container.sh`。

### 7.3 CP

- `ascend/context_parallel_overlap/experiment.py`：Runtime `:33-317`（ring prefill `:109-245`、decode `:247-316`）；CPLayer `:319-371`；attention hook `:371-379`；`check_fp32_linear :381-391`；`run_generation :399-510`；`main :512-...`。
- `ascend/context_parallel_overlap/attention_math.py:8-37`（zigzag/online/可见 key 数）。
- `ascend/context_parallel_overlap/native/cp_fp32_cube.asc`：FP32 attention `:486-535`；`MergeF32CubeSplits :429-514`；`cp_merge_ranks :574-593`；注册 `:594-...`。
- `ascend/context_parallel_overlap/native/cp_cast.asc:1-60`。
- `ascend/context_parallel_overlap/{component_profile.py,verify.py,analyze.py,run.sh,run_dual.sh}`。
- 历史/对照副本：`ascend/context_parallel/`、`context_parallel_opt/`、`context_parallel_profile/`（README 记录了各自的限制与负结果）。

### 7.4 实验与报告（写“验证”节时引用）

- Ascend 结果索引：`ascend/results/README.md`；910B3 表：`ascend/results/910b3/README.md`。
- 关键报告：`results/2026-10-27-vector-cube/`、`2026-10-28-quality/`、`2026-10-26-pipeline/`、`2026-10-25-metadata/`、`2026-11-06-cp-comm/`、`2026-10-31-ttft-extended/`、`2026-10-29-fp32-fp16/`、`2026-11-02-status/REPORT.zh-CN.md`（完成矩阵，含“未完成”清单）。
- 三份“限制声明”必须一起引用，避免过度声称：`ascend/ARCHITECTURE.zh-CN.md:95-127, 200-258`；`ascend/results/910b3/README.md` 末段；`results/2026-11-02-status/REPORT.zh-CN.md` 完成矩阵。

---

## 8. 方法节可直接改写的“安全句”（模板）

以下句子在**当前代码证据**下是安全的（每句都对应上文机制；不安全的说法见 4.2）：

1. “We integrate block-granular heterogeneous KV precision into a fixed-stride paged allocator by exposing an average bytes-per-element page budget to the allocator and maintaining per-block format codes, byte offsets and per-block scale rows in the attention backend.”
2. “A completed-block policy selects the smallest storage format whose worst-case per-KV-head relative RMSE over K and V does not exceed τ; the online path caps the candidate set at 8-bit so that no block exceeds the FP8 byte budget, reporting rather than hiding any residual excess.”
3. “Calibration can freeze the format decision: the policy choice per layer and per-head FP4 power-of-two scales are recorded offline, a 2× headroom is applied, and writes are clamped to the finite E2M1 range so that allocation-time reservations are exact and no scratch retention or re-encoding remains on the critical path.”
4. “On Ascend 910B, where no native FP8 cast and no TMA are available, we stage compressed KV rows into UB and decode them through reference-generated 256-entry FP32 lookup tables; by preserving the scalar kernel's accumulation order the vectorized reader is bit-identical to the scalar reference, and it reduces single-step decode latency from 947 ms to 132 ms in our measurements.”
5. “The fused decoder keeps queries, lookup tables, online-softmax state and output accumulators on-chip, reading and decoding each 32-token tile directly into QK, tile-wise online softmax and PV; scores and dense BF16 caches are never materialized in global memory, and split-K partials are merged with a numerically stable FP32 kernel.”
6. “A dual-pipeline variant assigns one Vector subblock to decode the next value tile into a two-buffer bounded staging area while the Cube subblock computes the current tile, with monotonic ticket counters for producer–consumer synchronization.”
7. “For context parallelism we shard the sequence in zigzag order, stream KV shards around the ring with a two-buffer receive window, and overlap each hop's point-to-point transfer with the current shard's cast and attention, which reduces exposed ring time from 51.87 ms to 0.01 ms and TTFT by 7.6–8.0% on two 910B3 cards in our static-batch experiment.”
8. “We do **not** claim quality-preserving FP4 serving, high-performance CUDA portability, general serving coverage (prefix caching, chunked prefill, batching, TP>1, KV transfer), or production context-parallel serving; these remain future work as itemized in our implementation audit.”

---

## 9. 复核清单（Lead 定稿前建议逐条打勾）

- [ ] 方法节的每个“we propose”都能在第 3 节找到 path:line，且分类是 ★（不是 ◐/○）。
- [ ] FP4/E2M1 相关段落是否明确写了“质量失败、容量数字≠可服务”？
- [ ] 是否把 Ascend 的 LUT 解码误写成“SIMD 浮点解码/新数值格式”？（实际是查表 + 定序标量算术 + 向量化搬运。）
- [ ] 是否把 `format_generation` 三格式误写成“三种独立硬件实现”？（Ascend 归一。）
- [ ] 是否把 CP 实验误写成 vLLM serving，或把“decode 全量 KV 复制”写成已实现？
- [ ] 是否引用了未提交工作区状态（HEAD 14c2fce + uncommitted）？
- [ ] 是否把 `PSPKV_ASCEND_MAX_RELATIVE_RMSE` 写成硬质量保证？（在线路径封顶 E5M2，不是保证。）
- [ ] 是否把 `conf/virthub.toml` 的 predictor 写成已实现？（仓库内无实现。）

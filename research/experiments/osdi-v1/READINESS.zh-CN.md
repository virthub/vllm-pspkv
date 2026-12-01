# READINESS — PSP-KV OSDI 实验第一阶段（G0/G1）

生成时间：2026-11-14 15:55（Asia/Shanghai）
对应请求：m00418 §C（第一阶段只做环境与正确性，交付 READINESS + G0/G1）

**一句话结论**：G0 通过、G1 通过（算子级与端到端 smoke 均跑通），但这条路径是在**打过 4 个接线补丁的隔离副本**上跑通的；仓库原样 checkout 的 CUDA 端到端路径**不可用**（见 §4）。性能数字目前一个都不能用——CUDA attention kernel 是**单线程参考实现**（见 §3.4）。

---

## 1. 硬件 / 软件 / 源码状态

| 项 | 值 |
|---|---|
| 主机 | `bupt-gpu2`（gpu-2.bupt-hpc.cn），hostname `bupt-hpc-gpu-2` |
| GPU | NVIDIA GeForce RTX 5090 D v2，24 455 MiB（实测 `torch.cuda.get_device_properties(0)` = 23.41 GiB），driver 595.91.07，compute capability [12, 0] |
| CPU/RAM | 24 核，62 GB（共享，另有用户作业占用；构建期曾因邻居占 60 GB 触发 OOM） |
| CUDA 工具链 | 用户态安装 `~/pspkv-osdi/cuda-12.8`（cuda_12.8.1_570.124.06，nvcc 12.8.93，无需 root） |
| Python | uv 托管 CPython 3.12.16（`~/.local/share/uv/python/`），venv 在 `~/pspkv-osdi/env/venv` |
| torch | 2.11.0+cu128（`requirements/cuda.txt` 钉版） |
| vLLM | 源码构建 `v0.15.0.dev0`，`MAX_JOBS=6`，约 55 min；`~/pspkv-osdi/src/vllm/_C.abi3.so` 含 47 个 psp 符号 |
| 编译 arch | 12.0（`torch.cuda.get_arch_list()` 含 sm_120） |
| 模型 | Qwen/Qwen3-1.7B（3.8 GB，hf-mirror 下载），`models/Qwen3-1.7B` |
| 源码 | 分支 `ascend`，commit `14c2fce04375fa18ed1ca4fdf5b2c460ed2324a6`，dirty patch `d3ad13a7ec4b87d2570e03f88294d9951f7ee71f076e429b20e79ccbddc64d5d`（15 modified / 1200+ / 152-，87 untracked） |
| 隔离方式 | 远端独立副本 `~/pspkv-osdi/src`（rsync，5076 文件，排除 `.venv/.git/ascend/results`），**不改本地仓库、不 pull 新 develop、不装默认插件** |
| 权限 | 无 sudo、无 docker、无 Slurm 命令；不触碰其他用户进程 |

**环境证据**：`results/osdi-v1/E00/rtx5090d_v2/Qwen3-1.7B/cfg-base-v1/20261114T154353/environment.json`

---

## 2. 各 codec / reader 状态（算子级，E02–E04）

仓库自带测试：`tests/v1/attention/test_psp_kv_correctness.py` → **128 passed, 33 skipped, 0 failed**（21 s）。
自制 harness `pspkv_correctness.py` → **total 11 / pass 9 / fail 0 / error 0 / unsupported 2**。

| 检查 | 状态 | 证据 |
|---|---|---|
| E02.dequant_basic（fp16/bf16, fmt∈{0,1,3}） | **PASS** | rel_err_k = rel_err_v = 0.0 |
| E02.dequant_enhanced（转置 V） | **UNSUPPORTED** | `psp_dequantize_kv` 无布局参数、只按 token-major 解释 → 见 G-08 |
| E02.scatter_basic（写回+偏移） | **PASS** | byte_rel_err_k/v = 0.0，offset_rel_err = 0.0 |
| E03.attn_basic（fp16） | **PASS** | rel_err = 5.22e-05 |
| E03.attn_enhanced（fp16） | **PASS** | rel_err = 4.13e-04 |
| E03.attn_enhanced（bf16，fmt 0/1/3 混合） | **PASS** | rel_err = 0.0 |
| E03.mutation（篡改压缩字节必须改变输出） | **PASS** | max_abs_delta = 7.02e-03，finite |
| E04.boundaries（ctx 1…257，16 个点） | **PASS** | rel_err = 1.42e-04 |
| E04.recycle（释放/复用后重写） | **PASS** | rel_err_vs_ref = 1.22e-04，rel_change_vs_previous = 0.889 |

要点：**reader 确实读压缩字节**（mutation 检查）；**边界（非 16 的倍数、跨 block）数值正确**；**增强格式的读出正确，但写入侧只产 basic 布局**（G-08）。

---

## 3. 端到端 smoke（E05）与内核基准（E09-lite）

### 3.1 原样 checkout：不可用（G0 的诚实结论）
仓库原样状态下 `attention_backend=PSP_KV` 无法跑通任何请求，四个阻断点（详见 `IMPLEMENTATION_GAPS.zh-CN.md` G-01–G-04）：
1. `CommonAttentionMetadata` 无 `block_offsets`，backend `psp_kv_attn.py:210` 直接抛 `RuntimeError`；
2. runner `gpu_model_runner.py:4245` 以 8 参调用 9 参算子、且用 `_C.quantize_and_scatter_kv`（实际注册在 `torch.ops.psp_kv`）；
3. `prefill_kv_scratch` 从无写入、decode 步完全不做 KV 写回；
4. cache 无 `uint8` 视图，且 `--kv-cache-dtype fp8` 会被后端校验拒绝（PSP 支持 `auto/float16/bfloat16`）。

### 3.2 打好 4 个补丁后的端到端结果（当前状态）
补丁（`research/experiments/osdi-v1/patches/`，均可 `--revert`，备份 `.orig*`）：
- `apply_e2e_minimal.py`：metadata 加 `block_offsets`；runner 生成固定跨度偏移；backend 统一 `_store_current_kv()` 写回；format_gen=0 直读 `psp_attention_basic`；
- `apply_store_fix.py`：禁用 runner 侧残留的错误 scatter 块；
- `apply_prefill_scale_fix.py` / `apply_forward_scale_fix.py`：`layer.scale` → `self.scale`（本版本 `Attention` 模块无 `scale` 属性）。

E05 结果（`PSPKV_FORMAT=0`，`--gpu-mem 0.40`，greedy 8 token，prompt `"The capital of France is"`）：

| 阶段 | 状态 | 证据 |
|---|---|---|
| S1 环境 | PASS | torch 2.11.0+cu128，capability [12,0]，23976 MiB |
| S4 原生 FLASH_ATTN 参照 | PASS | `" Paris. The capital of the United States"` |
| S2 PSP_KV 引擎初始化 | PASS | — |
| S3 首次请求 | PASS | `" Paris. The capital of the United Kingdom"`（0.42 s） |
| S5 第二次请求（复用压缩历史） | PASS | 与 S3 逐字相同 |

同时刻对照（`PSPKV_FORMAT=1`，增强格式）：五个阶段都"PASS"但输出是乱码 `" Paris怎么回事/misc(letuent附近اعến"` —— 因为写入器只产 token-major（basic）布局，增强 reader 按转置 V 读取（G-08）。**这条必须写进论文的"未实现"，不能当作可用路径。**

### 3.3 端到端行为的边界（非常重要的负面证据）
- 输出与原生路径**不一致**（United Kingdom vs United States）。prefill 走 SDPA 直算、decode 走压缩 cache，差异只可能来自 decode 阶段的 e4m3 量化误差；8 token 内就发生分叉 → 质量实验必须先做，不能默认"误差可忽略"。
- 目前**没有**任何证据表明压缩后更快：E05 单请求 0.42 s 里绝对大头是 §3.4 的参考 kernel。

### 3.4 内核基准（E09-lite）：只能证明"读得对"，不能证明性能
`psp_attention_enhanced` 直读 e4m3：rel_err = 2.0e-04（ctx512/B1）、4.1e-04（ctx2048/B4），数值 PASS。
但**所有 CUDA attention kernel 都是单线程参考实现**：`paged_attention_basic.cu:183`、`uniform_attention_kernel.cu:109`、`paged_attention_enhanced.cu:179` 全部 `<<<grid, 1, 0, stream>>>`（1 thread/CTA）。因此 ctx512/B1 的 50.5 ms 是"每线程串行做 512×128 次点积 + 128 个寄存器累加器"的结果，**不是 PSP-KV 的性能**，不能进论文、也不能用来比较 direct vs staging。
staged/fp16_uniform 两行的 rel_err≈1.25 是**布局不匹配**（enhanced 打包的转置 V 送进 token-major 的 dequant），不是 kernel 错误，已在 JSON 里标 `LAYOUT_MISMATCH`。

### 3.5 输出一致性（E11-lite，16 条固定 prompt，greedy）

| 配置 | 首 token 一致 | 24 token 全文逐字一致 | 前缀字符一致率 |
|---|---|---|---|
| native vs PSP（lossless fp16 KV） | 15/16 | **6/16** | 0.365 |
| native vs PSP（e4m3, unit scale） | 15/16 | **3/16** | 0.258 |

- 首 token 几乎全对 → **prefill 路径（SDPA 直算）没问题**，差异来自 decode 阶段的压缩读取路径。
- 24 token 下差很多，但两边输出都还是通顺英文，不是 §3.2 那种乱码 → 目前判断是"微小数值差 + greedy 放大"，**不是硬 bug**。要证实这一点必须做 teacher-forced NLL（E11 正式版），自由生成的一致率不能当质量指标。
- 耗时为 0.36–0.46 s（native）vs 1.21–2.17 s（PSP），同样受 §3.4 参考 kernel 支配，**不可用**。
- 证据：`results/osdi-v1/E11/rtx5090d_v2/Qwen3-1.7B/cfg-base-v1/20261114T160000/`

---

## 4. Baseline 兼容性矩阵（详见 `baseline_compatibility.csv` 与 `BASELINE_NOTES.zh-CN.md`）

**没有任何一个 baseline 原生支持 Qwen3-1.7B**，所以论文里每个 baseline 数字都必须是 adapted，并附 patch/commit。

| Baseline | 能否本机跑 | 结论 |
|---|---|---|
| B06 KIVI | 需适配（HF 栈） | 仅 Llama/Mistral；硬依赖 FA2；质量+显存+吞吐 24–40 h；进同后端还需 2-bit codec 80–120 h |
| B07 KVTuner | 需适配（仅质量） | 无 LICENSE；transformers 5.x 已移除 `CacheConfig`；40–64 h |
| B08 Kitty | 需适配（最划算） | 唯一自带 Qwen3 移植（4B–32B，**无 1.7B**）；纯 Triton；16–32 h；license 冲突 |
| B09 Minima-KV | **放弃** | 无公开代码（arXiv 附录自述 proprietary） |
| B10 QAQ | 仅质量 | 需完整 attention 的 oracle；抽 quantizer 12–20 h |
| B13 QServe | **放弃** | arch 白名单拒绝 sm_120，且非 KV-only |
| B00/B01 原生 | 可 | FLASH_ATTN（eager/graph 两种） |
| B02/B03/B04 | 可（打补丁后） | 同 reader FP16 / 完整页 INT8+尾页 FP16 / 自适应 e4m3 |

---

## 5. 可以开始的实验 / 需要先实现的机制

**现在就能做（不依赖新代码）**
- E11-lite 已完成（见 §3.5）；正式质量实验要换成 **teacher-forced NLL / PPL**，自由生成一致率不能当指标。
- E02–E04 已通过，可作为 G1 证据归档。
- E00 已冻结；E09 的"读得对"部分可用（仅正确性）。

**必须先实现（按优先级）**
1. **真实 CUDA attention kernel**（当前全是 1 thread/CTA 参考实现）→ 否则任何延迟/吞吐/带宽结论都不成立。工时 3–5 天。
2. **增强格式的写入器**（转置 V）或把 reader 收到 basic 布局（G-08）。0.5–1 天。
3. **变长存储 / 真实容量回收**（G-05：fixed 16-bit 容器目前不减内存）。4–6 天。
4. **策略层接线**（G-06：`precision_table` 全表默认、`update_block_metadata` 无调用者）。2–3 天。
5. baseline：KIVI 1–1.5 天（HF 栈），Kitty 2–3 天。

---

## 6. 设备时间

| 项 | 用时 |
|---|---|
| CUDA 工具链下载+安装 | ~10 min |
| 依赖安装（183 包） | ~5 min |
| vLLM 构建（含 2 次失败重试、1 次 OOM） | ~55 min（成功那次）+ 2×15 min |
| 模型下载 | ~5 min |
| E00+E02+E03+E09+E05 一轮 | ~2 min（其中 E05 两遍约 100 s） |
| **合计 GPU 侧墙钟** | **约 2 h（含构建）**，实际占用 GPU 约 5 min |

下一阶段预计：真实 kernel 3–5 天工程（CPU 为主）；KIVI/Kitty 各 1.5/3 天；质量实验每 50 请求约 3 min（受参考 kernel 限制）。

---

## 7. 原始文件路径（远端 `bupt-gpu2:~/pspkv-osdi/`）

```
src/                         打的补丁在此副本；原样 checkout 未动
env/venv/                    python 3.12.16 + torch 2.11.0+cu128
cuda-12.8/                   nvcc 12.8.93
models/Qwen3-1.7B/           模型权重
tools/harness/               pspkv_correctness.py / kernel_bench / e05_engine_smoke / run_g0g1.sh
tools/apply_*.py             4 个接线补丁（可 --revert）
results/osdi-v1/E00|E02|E03|E09|E05/rtx5090d_v2/Qwen3-1.7B/cfg-base-v1/20261114T154353/
results/osdi-v1/run_index.csv
logs/build-vllm.log, logs/g0g1_1543.log
```

本地对应：`research/experiments/osdi-v1/{harness,patches,baseline_compatibility.csv,BASELINE_NOTES.zh-CN.md,IMPLEMENTATION_GAPS.zh-CN.md}`。

---

# 追加：develop 分支复测（2026-11-14 18:45）

> 上面 §1–§8 是 `ascend/14c2fce` 旧 checkout 的历史记录（需要 4 个接线补丁、kernel 是单线程
> 参考实现），按用户 m01549 的要求已作废。以下是 `origin/develop` `c2fb80a8`、无补丁的复测。

## D1. 源码与环境

| 项 | 值 |
|---|---|
| 源码 | `origin/develop` `c2fb80a8bad2b68781ad974d54c27ef7d0ce9128`，快照 `~/pspkv-osdi/src-dev`，`dirty_patch_hash=clean` |
| 构建 | `tools/build_vllm_dev.sh`（MAX_JOBS=6），16:38 启动 → 17:24 完成，46 min，`src-dev/vllm/_C.abi3.so` |
| 版本 | vllm 0.15.0.dev0 / torch 2.11.0+cu128 / CUDA 12.8 / capability (12,0) / arch_list 含 sm_120 |
| 模型 | Qwen3-1.7B（同前，3.8 GB） |

## D2. 状态矩阵

| 项 | 状态 | 备注 |
|---|---|---|
| 仓库算子测试 | **PASS** | `test_psp_kv_correctness.py` 128 passed / 0 skipped（22.9 s） |
| 端到端 smoke（E05） | **PASS** | S1/S4/S2/S3/S5 全 PASS（fmt0 与 fmt1 各一轮） |
| 引擎可启动（PSP_KV 后端） | **PASS（有条件）** | 必须 `PSP_KV_BLOCK_SIZE=16`（G-09）；必须 `--enforce-eager`（G-11） |
| fmt0 + fp8 | **FAIL** | basic reader 不用 per-group scale（G-10）→ 全用 fmt1 |
| 自适应精度（derive_precision_kv） | **可用但昂贵** | TTFT 6–13×（见 RESULTS §1） |
| 跨后端（NPU） | **BLOCKED** | develop 删除 Ascend 后端，无主机连接 |
| 容量（字节预算 → token 数） | **PASS** | lossless 71 472 / e4m3 142 944 / fp4 285 888 token，1×/2×/4× |
| 延迟收益 | **NO** | 见 RESULTS §1：TTFT 全面变差，decode 只在 ≤2k 上下文略好 |
| 质量（行为一致率） | **部分** | fmt1 lossless 11/16、fmt1 e4m3 9/16；低精度有局部退化 |
| teacher-forced NLL | **BLOCKED** | `SamplingParams` 无 `logits_processors`（G-12） |

## D3. 可以开始的实验

- E16 容量与并发（同一字节预算下用 fp8/fp4 装更多请求，验证"容量而非延迟"这条主线）。
- E15 扩展：把 B05（fmt0）长上下文跑完、加 `PSPKV_ADAPTIVE_PRECISION` 的关闭对照。
- E11 行为一致率扩展（更多 prompt、更长输出），作为质量 smoke 的替代。

## D4. 需要先实现的机制

- G-12 的强制解码 hook（才能有 NLL）。
- K/V 独立位宽写入器（RQ4）。
- 低精度局部退化（e5m2/fp4 的 `Paris Paris Paris`、`The The The`）需要先定位是
  per-group scale 还是末组处理问题，否则质量结论不可信。

## D5. 设备时间

- 11:45–12:20 PDF 收尾（本地，无 GPU）。
- 13:11–15:30 旧 checkout：环境搭建 + 3 次构建（约 3 h，其中 2 次失败）。
- 16:36–17:24 develop 构建（48 min，1 次成功）。
- 17:40–18:45 复测与小矩阵（约 1 h GPU：E11×4、E15×5 方法×8 形状×5 轮、容量与质量 smoke）。
- 下一阶段预计：E16 容量/并发 1.5 h；E11 扩展 1 h；质量修正后复测 1 h。

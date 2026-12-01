# 前人方法 baseline 可复现性核查（KIVI / KVTuner / Kitty / Minima-KV / QAQ / QServe）

核查日期：2026-11-14。核查人：baselines（teammate）。
配套数据表：`research/experiments/osdi-v1/baseline_compatibility.csv`（17 列，6 行）。

**方法与边界**：本机无 GPU（`.venv` 只有 CPU torch），因此全部结论来自①源码/依赖/构建脚本静态核查，②浅克隆到 `/tmp/baselines/`（`git clone --depth 1`），③`git ls-remote` 与 GitHub API 元数据，④arXiv abs/HTML 原文。**没有在 5090 上实测任何 baseline**；所有 `UNKNOWN` 字段都标了原因，未使用任何未核实的 commit、日期或性能数字。仓库内除本文件与 CSV 外没有改动。

---

## 0. 结论速览

| id | 方法 | 能否在本环境跑 | 产出 | 工作量（人时） | 结论 |
|---|---|---|---|---|---|
| B06 | KIVI | 需适配（HF，非 vLLM） | 质量 + HF 吞吐/显存 | 24–40 | **先做**（E21 强制要求）；E2E 需另加 2-bit codec ≈80–120h |
| B07 | KVTuner | 需适配（HF + 离线搜索） | 仅质量（+自写延迟） | 40–64 | 仅在论文点名层间混合精度时做；无 license |
| B08 | Kitty | 需适配（HF，Qwen3 已有） | 质量 + HF 延迟 | 16–32 | **第二个做**；六者中唯一原生 Qwen3 |
| B09 | Minima-KV | 不能（无代码） | 无 | 0 | 放弃；论文明确 proprietary |
| B10 | QAQ | 需适配（HF eval） | 仅质量 | 12–20 | 可选；attention-aware 参照物 |
| B13 | QServe | 不能（sm_120 被拒 + 无 Qwen3 权重） | 无 | 0 | 放弃；且改权重/激活精度，非 KV-only |

**最关键的一条事实**：六个 baseline 没有一个可以"原样"在 Qwen3-1.7B 上跑。KIVI 只有 Llama/Mistral；KVTuner 预设只有 Llama-3.1-8B/Mistral-7B（搜索配置到 Qwen2.5）；Kitty 列出 Qwen3 4B–32B 但无 1.7B；QAQ 只有 Llama-2/OPT；QServe 只有 Qwen1.5-72B；Minima-KV 是 proprietary 27B。**所以论文里每个 baseline 数字都是 adapted 结果，必须带 patch/adaptation 说明，不能写成"原方法在 5090 上的数字"。**

---

## 1. 逐方法事实

### B06 KIVI — arXiv:2402.02750，`jy-yuan/KIVI`，commit `876b4d2`（2025-11-20），MIT

- 仓库 HEAD `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`（"update readme"，2025-11-20T12:34:32-08:00）；分支 main/develop/lmeval 都在，默认 main（GitHub API `pushed_at=2025-11-20T20:34:33Z`）。
- 支持面：README 明写 "We currently support Llama and Mistral family"；`models/` 下只有 `llama_kivi.py`、`mistral_kivi.py`，**没有 Qwen/Qwen3 模型文件**。
- 硬依赖 flash-attn：`models/llama_kivi.py:38` 在 `LlamaAttention.__init__` 里 `assert getattr(config, "use_flash", False)`，报错文本 "currently KIVI is only available for flash-attn"；decode 走 `_flash_attention_forward`（`flash_attn_func`/`flash_attn_varlen_func`）。要换 SDPA 必须改这段。
- 量化实现：`quant/new_pack.py` 的 `triton_quantize_and_pack_along_last_dim`（K 沿 token 轴分组=per-channel，V 沿最后一维=per-token）；`quant/matmul.py:6` 直接 `import kivi_gemv`，而这个扩展由 `quant/setup.py` 用 `CUDAExtension` 编 `csrc/gemv_cuda.cu`，**nvcc flags 没有 `-gencode`**（靠 `TORCH_CUDA_ARCH_LIST`），模块 import 即硬依赖编译产物。
- 依赖钉死：`requirements.txt` 里 `torch==2.1.2`、`transformers==4.36.2`、`flash-attn==2.5.6`、`triton==2.1.0`，而且是整份 pip freeze（含 cu121 的 nvidia-* wheels、torchvision 0.16.2、deepspeed 0.12.6 等）。**torch 2.1.2/cu121 早于 Blackwell，flash-attn 2.5.6 也没有 sm_120 kernel**——按原 pin 装必然跑不起来，必须换栈。
- 它自带的吞吐测试是 `mem_spd_test.py`（Llama-2-7B、K/V 2-bit、group 32、residual 128、batch 96），走 HF generate，不是 vLLM/paged serving。
- **为什么不能产出端到端（vLLM）数字**：仓库没有 vLLM 集成、没有 paged KV、没有 continuous batching；而且我们 PSP-KV 的 CUDA kernel 只支持 per-block `fp16/fp8-e4m3/fp8-e5m2/fp4-e2m1` 四种精度（`docs/PSP_KV_FORMAT_CONTRACT.md:32-56`），**没有 2-bit / group-wise int2 编解码**，KIVI 的 codec 无法在我们的 kernel 里"同 kernel"复跑。用 Python 逐步 dequant 再调 SDPA 可以拿到质量/显存/吞吐，但会损失 KIVI 自定义 kernel 的速度，得到的是 **下界**，不能当作 KIVI 论文性能复现。
- 推荐路线（adapted）：独立 venv（torch 2.11+cu128、transformers 4.5x、triton，不装 flash-attn），把 KIVI 的 Triton pack 逻辑接到 Qwen3-1.7B 的 attention（dequant 后 SDPA），跑 ①困惑度/LongBench 子集 ②峰值显存 ③batch×seq 的 decode tok/s；与 FP16 同脚本对比。工作量 24–40h（含调试）。若还要"同后端 codec control"，在 `csrc/attention/psp_kv/` 加 2-bit per-channel-K/per-token-V 编解码+metadata，约 80–120h，不在当前预算内。

### B07 KVTuner — arXiv:2502.04420，`cmd2001/KVTuner`，commit `96dd05e`（2026-01-27），**无 license**

- HEAD `96dd05eb2fe350c72c1a3dfdca04e878506f7c17`（default branch `master`，`pushed_at=2026-01-27T10:24:10Z`）。**仓库里没有任何 LICENSE 文件，GitHub API `license=null`** → 不能把代码打进 artifact/再分发，论文只能引用。
- 安装：`cd flexible_quant && pip install -e .`，`setup.py` 的 `install_requires` 只有 `transformers`；但 `flexible_quant/flexible_quant/flexible_quantized_cache.py:3` 从 `transformers.cache_utils` import `DynamicCache, CacheConfig, QuantizedCacheConfig, is_optimum_quanto_available`。本机实测（transformers 5.20.1）：`ImportError: cannot import name 'CacheConfig' from 'transformers.cache_utils'` → **必须用 transformers 4.4x 时代的独立 venv**，不能塞进 vLLM 环境。
- 支持面：`calibration_presets/` 只有 Meta-Llama-3.1-8B-Instruct 和 Mistral-7B-Instruct-v0.3；`search_optuna_adaptive.py:20` 的 `LAYER_GROUPING_CONFIG` 覆盖 Llama-3.1-8B、Mistral-7B、Qwen2.5-3B/7B/14B/32B（**Qwen2.5，不是 Qwen3**）。要做 Qwen3 必须自己加 layer grouping + 候选精度表，并重新跑搜索。
- 评估链：`lm-evaluation-harness-X/` fork + `benckmarks/`（lm_eval 驱动）；`.gitmodules` 用 `git@github.com:` SSH URL（lm-evaluation-harness-X、GAOKAO-Bench），**递归 clone 无 SSH key 会失败**，需要改 https 或单独 vendor。
- **为什么不能产出端到端数字**：仓库没有 serving/吞吐 benchmark，方法本体是"离线逐层搜索 K/V 精度对"，搜完才用 HF cache 跑质量。搜索成本就是方法的一部分，不能跳过。
- 推荐路线：只在论文明确需要"层间混合精度"对照时做；工作量 40–64h（Qwen3 config + 修复 submodule + 安装 fork 的 lm-eval + 在 1.7B 上跑 optuna 搜索 + 评估）。公平性上必须报告搜索用的校准集、GPU 小时数和候选精度表。

### B08 Kitty — arXiv:2511.18643，`Summer-Summer/Kitty`，commit `dfd2c07`（2026-05-20），MIT（但 pyproject 声明 Apache）

- HEAD `dfd2c07b407d6b407179359207c612ab631f3ed1`（"Add files via upload"，2026-05-20T12:13:08-07:00，`pushed_at=2026-05-20T19:13:10Z`）。
- **license 冲突**：`LICENSE` 是 MIT（"MIT License Copyright (c) 2025 Haojun Xia"），但 `pyproject.toml:16` 写 `License :: OSI Approved :: Apache Software License`。再分发前需向作者确认；论文引用不受影响。
- 依赖形态：`third_party/transformers`（`https://github.com/Summer-Summer/transformers.git`，branch `hf-4.53.2`）和 `third_party/lm-evaluation-harness`（branch `kitty`）都是 submodule（https，可 clone）；`kitty_cuda121.def` apptainer 固定 `pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel` + `flash-attn==2.7.4.post1`。但 `src/kitty/models/qwen3/modeling_qwen3.py:319-320` 同时声明 `_supports_flash_attn_2/3`，走 HF attention 接口，**理论上可不用 flash-attn 以 SDPA/eager 加载**（未实测）。
- 为什么它最适合我们：源码里**已经有 Qwen3 的 modeling 移植**；`latency_benchmarking/benchmark_kitty.py:117-123` 默认 `--model Qwen/Qwen3-8B --max_seq_len 2048 --batch_size 32 --warmup_runs 2 --repeat_runs 3`，cache 实现 0=Kitty/1=FP16 static/2=FP16 dynamic/3=quanto INT4；`accuracy_simulation/` 列出 Qwen3-4B/8B/14B/32B + Llama-3.1-8B/3.3-70B，任务 gsm8k_cot_llama、minerva_math_algebra、humaneval_instruct、gpqa_diamond_cot_n_shot、aime24、aime25。**Qwen3-1.7B 不在其测试矩阵内**，需要我们自己跑一遍验证。
- 算法关键常数（`src/kitty/kvcache/kitty.py:43-47`）：`page_size=128`、`d_boosted=head_dim//4`（25% 通道升到 4-bit）、`sink_length=32`、`low_bit=2`、`high_bit=4`；`utils_kv_per_layer.py` 用 `torch.uint8` CUDA 张量存混合页；kernel 是纯 Triton（`kitty_quant_pack.py`、`kitty_attention.py`），不编译 CUDA 扩展，**sm_120 上大概率能跑但未验证**。
- **为什么不能产出端到端数字**：benchmark 是 HF `model.generate`，固定 batch×max_len，没有 continuous batching / paged attention；它自己的 page-centric cache 与 vLLM 的 paged KV 是两套系统。能产出的是"同 HF 框架下 Kitty vs FP16 vs KIVI-2 的延迟/质量"。
- 推荐路线（adapted，16–32h）：独立 venv（torch 2.11 + transformers 4.53.2 + triton，按需装 flash-attn 或走 SDPA），`git submodule update --init --recursive`，先跑 `accuracy_simulation` 的 Qwen3-1.7B 子集（gsm8k + 一个 math 任务），再跑 `benchmark_kitty.py --model Qwen/Qwen3-1.7B`（Kitty vs FP16 static）。注意其静态 `MAX_BS/MAX_LEN` 预分配在 1.7B/24GB 上应无压力。

### B09 Minima-KV — arXiv:2608.23834（2026-08-24），**无公开代码**

- `https://github.com/MinimaAI/minima-kv`：GitHub API 404 "Not Found"；`git clone` 报 "could not read Username"（私有/不存在）；GitHub 搜索 `MinimaKV` 命中 0 个仓库。
- arXiv HTML 附录 A 原文：**"No public artifact URL is assigned yet; the paper should not be submitted until the bundle below is published."** 以及 **"The implementation is proprietary and is not released with this paper."**（见 evidence_url 的 HTML 链接）。
- 论文方法（仅作为 related work 事实）：Recent/Anchor 页 FP8 + Stale 页 packed TQ3，mixed-format paged attention + 全局归一化 online-softmax 合并；Qwen3.6-27B、96GB RTX PRO 6000 Blackwell；18.3 KiB/token；LongBench v2 在 16K/32K/64K 的 Δ 分别为 −0.80/−0.60/−0.40 pp。
- 其附录 B Claim Ledger 自己写明：direct canary 3.625× 压缩、0.9821× TPS 比；prefix run 1.021× dense-FP8 TPS、4.342× 物理压缩；但 **"the direct speed and broad quality claims cannot be combined"**，且 "tier attribution and context distribution are unproven"。即论文内部证据链就不完整。
- 结论：`algorithm_only`。不能产出任何本地质量/吞吐数字；也不建议按论文重实现（>200h，且 TQ3 细节、tier 调度、kernel 布局不足以复现）。
- 公平性：如果只在 related work 引用，没问题；**不要把它的 18.3 KiB/token 或 3.50× 写进我们表里当 baseline 数字**（EVIDENCE_POLICY 禁止）。

### B10 QAQ — arXiv:2403.04643，`ClubieDong/KVCacheQuantization`，commit `f8d47e0`（2024-03-27），Apache-2.0

- GitHub API 对 `repos/ClubieDong/KVCacheQuantization` 返回 301 "Moved Permanently"（重定向到 `repositories/731645310`），但 `https://github.com/ClubieDong/KVCacheQuantization` 可 clone，LICENSE = Apache-2.0；HEAD `f8d47e0967c5c5f67f156c1f391a02b5cbd8183f`（2024-03-27T05:05:42Z，"Support different models (e.g., OPT)"）。
- 支持面：`src/models.py:2-4` 只有 `LlamaForCausalLM`/`OPTForCausalLM`；`src/main.py:8` 硬编码 `meta-llama/Llama-2-7b-hf`（Meta gated 权重）。
- 代码是**离线评测框架**：`src/evaluator.py` 先 prefill 并 `output_attentions=True` 拿到完整 attention，把逐层 K/V 量化后再用 `past_key_values` 续算；记录 accuracy、key/value quantization_error、attention_error、logit_error、average_n_bits、average_size。`src/quantizer.py` 支持 level=token/layer/head、uniform/normal、`outliers_ratio`、`use_attentions`、`target_quantization_error`、`n_bits_min/max`，attention-aware 分配直接吃 `[n_layer,n_batch,n_head,seq,seq]` 的 ground-truth attention。
- 依赖：`torch==2.2.1`、`transformers==4.38.1`、`accelerate==0.27.2`、`datasets==2.17.1`；用 legacy `past_key_values` tuple API，跑在新 transformers 上大概率要改。
- **为什么不能产出端到端数字**：没有 serving 路径；attention-aware 分配需要完整 attention 矩阵（O(S²) 显存、且是"看过答案"的 oracle），只能离线做质量对照。
- 推荐路线（adapted，12–20h）：不需要装它整套旧环境——`src/quantizer.py` 是自包含 torch 逻辑，可以抽出来接到我们自己的 Qwen3-1.7B eval 脚本（eager attention + 量化后重算 logits），跑 hellaswag/piqa 各 ~200 题即可。价值：给"attention-aware 分配"一个质量参照，并说明它是 oracle 而非在线预测器。

### B13 QServe — arXiv:2405.04532（MLSys 2025），`mit-han-lab/omniserve`，commit `02b2925`（2025-02-21），Apache-2.0

- 仓库已合并为 OmniServe（QServe + LServe），HEAD `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`（"Merge pull request #58 from mit-han-lab/readme"，`pushed_at=2025-03-06T03:22:14Z`）。
- 安装需要编译 CUDA kernel：`pip install -e .` → `pip install flash-attn --no-build-isolation` → `cd kernels && python setup.py install`；`kernels/setup.py:16` **`SUPPORTED_ARCHS = {"8.0","8.6","8.7","8.9","9.0"}`**，sm_120（12.0）不在集合里，`get_torch_arch_list` 直接 raise。
- 依赖：`pyproject.toml:17` `torch==2.2.0`，另 `transformers==4.37.2`、`lm_eval==0.3.0`、`xformers`；**Conda 3.10 流程**，与本机 uv/3.12 不符。
- 权重：预量化 W4A8KV4 checkpoint 的 model zoo 只有 Llama-3 8B/70B、Llama-2 7B/13B/70B、Mistral 7B、Qwen1.5-72B；**没有 Qwen3、没有 1.7B**，且必须用它的预量化权重（不能拿 FP16 Qwen3 现量化）。
- 方法本身 W4A8 + KV4 + SmoothAttention：**同时改权重/激活精度**，和我们的 KV-only 方法不是同一比较维度（实验计划也把 B13 列为"条件性额外项，单独列"）。
- 结论：`original` 存在但 blocked。放弃；如要在 related work 提，只引用其 W4A8KV4 思想与 sm_90 上的结果。重做到 sm_120 + Qwen3 预量化 ≈ >300h，不做。

---

## 2. 推荐路线（先做哪个、放弃哪个）

1. **先做 KIVI（B06）**。理由：实验计划 E21 硬性要求"KIVI + 至少一个可跑邻居"；它是 2-bit KV 的 canonical baseline，审稿人必看；适配面清楚（只有 Llama/Mistral 模型文件 + flash-attn 硬断言），核心 Triton pack 可以复用。**但先和 Lead 对齐一件事**：KIVI 在我们环境里只能给"HF 级质量 + HF 级吞吐/显存"，给不了 vLLM E2E；E21 里"同后端 codec control"要么接受 80–120h 的 2-bit kernel 工作，要么明确写成"不同 kernel 的系统对比"。
2. **第二个做 Kitty（B08）**。理由：六个里唯一自带 Qwen3 移植、纯 Triton 不编 CUDA、质量仿真（`accuracy_simulation`）现成、且它是最近邻系统（page-centric + 通道混合精度），最符合"runnable neighbor"的定位；工作量比 KVTuner 低一半。风险是 TRITON 在 sm_120/torch 2.11 上未验证，以及 license 声明冲突。
3. **可选做 QAQ（B10）**，只做质量：12–20h，给 attention-aware 分配一个参照，并可在论文里说明它的"oracle attention"性质（我们是在线/块级预测，公平性上对我们有利但必须讲清楚）。
4. **KVTuner（B07）只在论文明确需要"层间混合精度"对照时做**：40–64h + 无 license + 需要独立旧 transformers 环境 + 搜索 GPU 预算；收益/成本比最差。
5. **QServe（B13）、Minima-KV（B09）放弃经验对比**，只在 related work 引用；Minima-KV 连代码都没有，QServe 的 sm_120 编译被硬拒绝且会改权重精度。

建议的最终对比结构（供 Lead 排表）：
- 同后端（我们的 vLLM/PSP-KV，CUDA）：FP16、FP8 per-block、FP4 per-block（我们已有），以及我们方法的自适应策略 → 这些才是 E2E/TTFT/TPOT/goodput 的来源；
- 不同系统（HF 测量，标注 "HF reference, not vLLM E2E"）：KIVI 2-bit、Kitty 2-bit+boost、FP16 HF；
- 只质量（同一 Qwen3-1.7B、同一 prompt 集）：KIVI、Kitty、QAQ、（可选 KVTuner）；
- 不出现数字：Minima-KV、QServe（正文/related work 引用即可）。

---

## 3. 公平性检查清单（写表/写文时必须逐条回答）

1. **每 token / 每 bit 预算**：必须区分"有效 KV 精度位"和"实际分配字节"。
   - KIVI：K 2-bit per-channel + V 2-bit per-token，另有 **residual window=128 token 的 fp16 尾部**（`mem_spd_test.py`），有效 bits 明显 >2；scale/zero 另算。
   - Kitty：2-bit 主体 + **25% 通道 4-bit** + **sink 32 / 当前 buffer fp16**（`kitty.py:43-47`），有效 bits ≈2.5 左右（需按代码精确计一遍，目前是估算）。
   - Minima-KV：18.3 KiB/token（其自报，不可复核）。
   - **我们**：`docs/PSP_KV_FORMAT_CONTRACT.md:66-67` 明确写 "Fixed 16-bit container (no memory savings). The cache is a fixed 16-bit container, so fp8 blocks waste the unused high byte and fp4 blocks waste the high 12 bits." → 在 CUDA 路径上，per-block 精度**目前不减少占用字节**。若 T17 的"实际内存"用容器字节，KIVI/Kitty 的 2-bit footprint 与我们的 fp4-in-16bit 不可比；必须同时报"有效精度 bits"和"实际分配 bytes"，并说明我们的收益当前来自带宽/质量而非 footprint。**这一点需要 Lead 决策**（是否在本轮做 variable-width/pooled storage）。
2. **是否含 eviction**：KIVI 的 residual window、Kitty 的 sink 都不是 eviction（token 还在）；Minima-KV 的 Recent/Anchor/Stale 是"换格式"不是"丢 token"；QAQ 不丢。若我们的方法会丢/合并 block，表里必须单列"是否 eviction"，不能和全保留方法比同质量下的吞吐而不说明。
3. **是否离线校准**：KVTuner = 是（搜索集+GPU 小时数是方法的一部分，必须报）；QAQ = 用了当前输入的 ground-truth attention（oracle，不可部署，比离线校准更强）；KIVI/Kitty = 无校准；我们的阈值/估计器若在离线集上调过，同样要报。
4. **是否同 kernel**：KIVI 用自写 CUDA gemv + FlashAttention；Kitty 用 Triton；我们用 `csrc/attention/psp_kv/` 的 CUDA/CUTLASS 路径。**跨 kernel 的延迟差 = 系统差，不是 codec 差**。论文里要么给"同后端 codec control"（目前 KIVI 的 2-bit 在我们的 kernel 里不存在，做不了），要么明说"这是系统对比（as-published style），不是同 kernel 的算法对比"。
5. **计时边界**：HF generate（Kitty 是 warmup 2 + repeat 3、batch 32、seq 2048）与 vLLM continuous batching 的 TTFT/TPOT/goodput 不是同一口径。凡 HF 数字，表头必须写 "HF reference (no continuous batching)"，且不能与 vLLM 数字混排成一张 E2E 表。
6. **模型/数据/精度一致**：所有质量对照用 Qwen3-1.7B（remote `~/pspkv-osdi/models/Qwen3-1.7B`）、同一 prompt 集、同一 few-shot、同一 seed、同一 `max_model_len`；KIVI/Kitty/QAQ 的原始任务（LongBench、gsm8k、hellaswag/piqa）不同，需要各自跑"同任务子集"再比，不能拿论文数字对拼。
7. **统计**：Qwen3-1.7B 很小，质量差可能落在噪声内（DRAFT_REVIEW 提醒 p>0.05 不等于等价）。每个质量点至少 3 个 seed/多次采样，报均值±CI；不要用单次 1000 题结果下结论。
8. **数字来源**：EVIDENCE_POLICY 禁止把论文里的 A100/L40/4090 数字当本地结果。KIVI/Kitty/Minima 的论文数字只能写在"原文报告"列，并标硬件。

---

## 4. 风险与需要 Lead 决策的点

- **P1（最高）16-bit 容器 vs 2-bit baseline 的口径冲突**：见上面第 1 条。建议二选一：①本轮明确只报"有效精度 bits + 质量/带宽"，内存列标注"container bytes（非 footprint）"；②立项做 variable-width/pooled storage（>100h 量级），否则与 KIVI/Kitty 的"实际内存"对比不成立。
- **P2 E21 的"KIVI 同后端 control"**：2-bit codec 进 `csrc/attention/psp_kv/` 约 80–120h（新增 metadata 布局 + `quantize_and_scatter`/`dequant`/attention 三个 kernel 的 2-bit 分支 + 单测）。若预算不够，E21 只能写"不同系统的 Pareto 对比"，并在 limitation 里说明。
- **P3 许可证**：KVTuner 无 license（不可再分发代码）；Kitty LICENSE(MIT) 与 pyproject(Apache) 冲突。论文 artifact 里不要打包这两份代码，只给引用/脚本。
- **P4 所有 baseline 都要 adaptation**：表里需要 `implementation_kind=adapted` + 实际改动/patch hash（EVIDENCE_POLICY 要求 patch hash）。不要写成 "KIVI on 5090" 而不说明改了模型文件/去掉了 flash-attn。
- **P5 flash-attn on sm_120 未验证**：KIVI 原路径强依赖；Kitty 的 apptainer 也 pin 了 FA 2.7.4。建议一律走 SDPA/eager 路径做 baseline（性能数字标为下界），不要赌 FA 能编过 sm_120。
- **P6 远端环境隔离**：以上 baseline 依赖与 vLLM 冲突（transformers 4.36/4.38/4.53、torch 2.2/2.4/2.11），**必须各自独立 venv**，绝不要 `pip install` 进 vLLM 的 `.venv`；数据集走 `HF_ENDPOINT=https://hf-mirror.com`。

---

## 5. UNKNOWN / 未核实项（不要当成结论）

| 字段/问题 | 状态 | 原因 |
|---|---|---|
| 任何 baseline 在 sm_120 上是否真能跑 | UNKNOWN | 本机无 GPU，远端未执行；结论是源码/构建脚本推断 |
| KIVI 换 torch 2.11 + 去 flash-attn 后能否正确复现论文质量 | UNKNOWN | 未跑；2-bit pack kernel 理论无关 arch，但未验证 head_dim 128/8 KV heads/GQA 行为 |
| KVTuner 在哪个 transformers 版本能 import | 部分已知 | 5.20.1 下 `CacheConfig` import 失败；需要 4.4x，但具体版本未测（其 README 未 pin） |
| Kitty Triton kernel 在 torch 2.11/triton 3.x + sm_120 的正确性/性能 | UNKNOWN | 只做了静态阅读，未编译未运行 |
| Kitty 的精确有效 bits（含 scale/zero/sink/buffer） | 估算 ≈2.5 | 未按代码逐项统计；写论文前必须用 harness 精确算 |
| 各方法在 Qwen3-1.7B 上的质量数字 | 未产出 | 无 GPU，全部待 Lead 在远端跑 |
| KIVI 的 2-bit codec 进 PSP-KV kernel 的确切工时 | 估算 80–120h | 按 `psp_kv` 现有 4 种 precision 的代码规模外推，未做原型 |
| GitHub `ClubieDong/KVCacheQuantization` 的 301 重定向原因 | 未查明 | API 返回 Moved Permanently（新 id 731645310），网页与 clone 正常，不影响本结论 |

---

## 6. 远端复现步骤草案（给 Lead 执行，按 EVIDENCE_POLICY 留日志）

统一约定：每个 baseline 一个独立 venv（`~/pspkv-osdi/venvs/<name>`），Python 3.12 + torch 2.11.0+cu128（已有）+ CUDA 12.8 工具链；`HF_ENDPOINT=https://hf-mirror.com`；模型只读 `~/pspkv-osdi/models/Qwen3-1.7B`；每个实验记录 `git rev-parse HEAD` + 补丁 diff hash + 启动命令。

1. **KIVI（24–40h）**：venv 装 torch 2.11+cu128、transformers 4.53.x、triton、datasets、lm-eval（可选）；不装 flash-attn。移植：copy `quant/new_pack.py` 的 `triton_quantize_and_pack_along_last_dim` + `quant/qmodule.py` 的 dequant；在 Qwen3Attention 里把 past K/V 换成 KIVI cache（K per-channel 2-bit、V per-token 2-bit、residual 128 fp16），decode 时 dequant 后调 `F.scaled_dot_product_attention`。先做正确性（与 FP16 logits 对齐、困惑度），再测 batch∈{1,8,32} × seq∈{2K,8K} 的 decode tok/s 与 `torch.cuda.max_memory_allocated`。
2. **Kitty（16–32h）**：venv 装 torch 2.11+cu128、transformers 4.53.2、triton、lm-eval；`git submodule update --init --recursive`；`pip install -e .`（若其 setup 要求旧 torch 则只装依赖、PYTHONPATH 指向 src）。先 `accuracy_simulation` 跑 Qwen3-1.7B 的 gsm8k_cot_llama 子集（Kitty-Pro vs FP16），再 `benchmark_kitty.py --model Qwen/Qwen3-1.7B --max_seq_len 2048 --batch_size 32 --cache_implementation 0` 与 `1` 对比。
3. **QAQ（12–20h）**：不装它的旧栈；把 `src/quantizer.py` 抽成独立模块，接 Qwen3-1.7B eager attention，跑 hellaswag/piqa 各 200 题（attention-aware vs uniform 2-bit/4-bit 对照）。
4. **KVTuner（可选，40–64h）**：独立 venv 装 transformers 4.4x + optuna + forked lm-eval（先把 `.gitmodules` 的 SSH URL 改 https）；给 Qwen3-1.7B 写 layer grouping（可先单组/按层分 4 组）+ 候选 `['KV8','K4V8','KV4','K4V2','KV2']`，跑搜索后在同一 eval 集上比 KIVI/pertoken/KVTuner4。
5. **不要做**：QServe（sm_120 编译被拒）、Minima-KV（无代码）。若审稿人要求，用 related work 引用 + 说明不可复现原因。

---

## 7. 证据链接汇总

- KIVI：<https://github.com/jy-yuan/KIVI/tree/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6>；requirements <https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/requirements.txt>；论文 <https://arxiv.org/abs/2402.02750>
- KVTuner：<https://github.com/cmd2001/KVTuner/tree/96dd05eb2fe350c72c1a3dfdca04e878506f7c17>；搜索配置 <https://github.com/cmd2001/KVTuner/blob/96dd05eb2fe350c72c1a3dfdca04e878506f7c17/search_optuna_adaptive.py>；论文 <https://arxiv.org/abs/2502.04420>
- Kitty：<https://github.com/Summer-Summer/Kitty/tree/dfd2c07b407d6b407179359207c612ab631f3ed1>；benchmark 参数 <https://github.com/Summer-Summer/Kitty/blob/dfd2c07b407d6b407179359207c612ab631f3ed1/latency_benchmarking/benchmark_kitty.py>；论文 <https://arxiv.org/abs/2511.18643>
- Minima-KV：<https://arxiv.org/abs/2608.23834>；附录 A/B（proprietary 声明与 claim ledger）<https://arxiv.org/html/2608.23834v1>
- QAQ：<https://github.com/ClubieDong/KVCacheQuantization/tree/f8d47e0967c5c5f67f156c1f391a02b5cbd8183f>；quantizer <https://github.com/ClubieDong/KVCacheQuantization/blob/f8d47e0967c5c5f67f156c1f391a02b5cbd8183f/src/quantizer.py>；论文 <https://arxiv.org/abs/2403.04643>
- QServe：<https://github.com/mit-han-lab/omniserve/tree/02b2925aa6fa3b92b06316a1524b7f38922cd9c8>；arch 白名单 <https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/setup.py>；论文 <https://arxiv.org/abs/2405.04532>
- 本仓库格式约束：`docs/PSP_KV_FORMAT_CONTRACT.md:32-56`（per-block precision 只有 fp16/fp8-e4m3/fp8-e5m2/fp4-e2m1）、`:66-67`（fixed 16-bit container，无内存收益）。
- 用于核查的克隆与命令：`git clone --depth 1 <repo> /tmp/baselines/<name>`；`git ls-remote https://github.com/jy-yuan/KIVI`；`curl https://api.github.com/repos/<owner>/<repo>`；KVTuner import 测试用本机 `.venv`（transformers 5.20.1）验证 `CacheConfig` ImportError。

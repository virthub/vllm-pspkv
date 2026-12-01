# PSP-KV 实验实现缺口清单（CUDA 路径）

状态：2026-11-14 静态勘察 + 隔离副本最小修复；动态验证随 G0/G1 一同交付。
适用范围：`vllm/v1/{attention,worker}` 的 CUDA 执行路径；Ascend 路径未纳入（本机无 NPU 连接）。

## 0. 一句话结论

op 级 kernel（quantize/scatter、dequant、basic/enhanced/btkv attention）在仓库中**存在且被测试覆盖**，
但**引擎级接线缺失**：metadata 没有 `block_offsets`、prefill 写回调用签名错误、decode 步完全不写 KV、
cache 未按 uint8 字节缓冲视图传入。因此本 checkout 的 CUDA 路径**无法发出一个真实请求**；
论文中"直接消费压缩页"与"容量收益"两条主张目前都只有设计论证，没有本机证据。

## 0.1 develop 分支状态更新（2026-11-14 16:40，重要）

上表描述的是 `ascend/14c2fce` 旧 checkout。用户确认最新代码在 `origin/develop`
（`c2fb80a8bad2b68781ad974d54c27ef7d0ce9128`，提交信息 "Add int8/int4
tensor-core decode with per-group scales and first-class precision config"），
旧 checkout 下的结果按用户要求全部作废并已删除。develop 上的状态：

| ID | develop 状态 | 证据 |
| --- | --- | --- |
| G-01 | **已修** | `vllm/v1/attention/backend.py:431` 有 `block_offsets`；`gpu_model_runner.py:2396` 传入 |
| G-02 | **已修** | `gpu_model_runner.py:4383` 走 `torch.ops.psp_kv.quantize_and_scatter_kv`，签名含 `block_offsets` 与 `format_generation` |
| G-03 | **已修** | 同上调用点在 prefill 与 decode 统一入口；另有 `quantize_scatter_multi`（`:4396`） |
| G-04 | **已修** | runner 记录 `k_cache_bytes`/`v_cache_bytes`（`:915-916`），backend 按字节切分（`psp_kv_attn.py:371-390`） |
| G-06 | **部分修** | `derive_precision_kv`（`gpu_model_runner.py:6740-6772`）按 `log2(block_max_abs/(E*fp_max))` 做幅值判据，仅产出 fp8/fp4；仍是"量化鲁棒性代理"，不是重建误差判据 |
| G-08 | **已修** | `quantize_and_scatter_kernel` 新增 `format_generation` 参数（`:321,:422,:499`），可写 enhanced 布局 |
| G-05 | **仍未修（Phase 2）** | `gpu_model_runner.py:6768-6773` 注释："lossless (2 B/elem) is intentionally NOT produced here — the cache is still allocated at a fixed fp8 stride ... until a variable-size byte-buffer allocator lands (Phase 2)" |

另：develop 删除了全部 Ascend 后端文件（`psp_kv_ascend*.py`，约 1754 行），NPU 路径不在该分支。
因此本轮证据仍只能覆盖 CUDA（RTX 5090 D v2）一侧；跨后端主张继续 BLOCKED。

## 1. 缺口明细

| ID | 位置 | 现象 | 影响 | 最小修复 |
| --- | --- | --- | --- | --- |
| G-01 | `vllm/v1/attention/backend.py:424-431`；`vllm/v1/attention/backends/psp_kv_attn.py:210-215` | `CommonAttentionMetadata` 没有 `block_offsets` 字段；backend 在 decode 分支无条件读取它，缺失即 `RuntimeError("PSP-KV variable-stride kernels require meta.block_offsets (per-block byte offsets); the model runner must provide it.")` | 所有 decode 请求在首个 forward 失败 | 增加字段；runner 生成整张表（见图 1 下注释） |
| G-02 | `vllm/v1/worker/gpu_model_runner.py:4208-4250` | prefill 写回调用 `_C.quantize_and_scatter_kv(scratch,k,v,blk_table,slot_map,pt,st,n)`：**8 参**，而 schema 是 **9 参**（缺 `block_offsets`）；且算子注册在 `torch.ops.psp_kv`，`_C` 上不存在 | prefill 写回抛参数错误/属性错误 | 改走 `torch.ops.psp_kv.quantize_and_scatter_kv` 并补 offsets |
| G-03 | `gpu_model_runner.py:6485`（分配 scratch）、`:4245`（读取）、全文件无写入；decode 分支（`has_prefill == False`）无任何写回 | decode 每步的新 token K/V **从未进入 cache**；`_prefill_forward` docstring 声称 "model runner quantizes them into the byte cache after the forward pass"，该逻辑不存在 | 即使 kernel 跑通，读到的是未初始化或旧数据，输出无意义 | 在 attention backend 的 forward 里对当前步 K/V 调 scatter（prefill 与 decode 统一入口） |
| G-04 | `vllm/v1/attention/backends/psp_kv_attn.py:170-171` 直接传 `kv_cache[0]/[1]`；`csrc/attention/psp_kv_wrapper.cu:154-155,238-239` 要求 `at::kByte` | 模型 dtype 为 fp16/bf16 时传参必抛 `key_cache must be uint8 (byte buffer)`；若用 `--kv-cache-dtype fp8` 绕过，则 arena 只有 8 bit/elem，16-bit 无损块放不下 | 前者不可用，后者牺牲容量语义 | `kv_cache[0].view(torch.uint8)` 后传入（容器=16-bit，偏移按 2 B/elem 计） |
| G-05 | `docs/PSP_KV_FORMAT_CONTRACT.md:66-67`："**Fixed 16-bit container (no memory savings).** fp8 blocks waste the unused high byte and fp4 blocks waste the unused high 12 bits. Variable-stride/pooled storage is Virthub's storage-management role." | 容器是定宽 16-bit；fp4/fp8 只省 payload，不省占用 | 论文的"容量/并发"主张在 CUDA 路径上**不可兑现**，除非接入变长跨度或分格式 pool；与 KIVI/Kitty 的 2-bit footprint 不可直接比 | 变量跨度 = 先按策略宽度做累积和生成 offsets + 分配器侧真实归还；属 Virthub 范围，本 checkout 未包含 |
| G-06 | `gpu_model_runner.py:6451` 全表默认 `precision_default`；`update_block_metadata()` 定义于 `:6491` 无调用者；`conf/virthub.toml` 的 `sink_window/local_window/critical_layer_count/pressure 阈值` 无任何代码读取 | 逐块精度、K/V 独立位宽、页回收、失败回退均未接线 | 只能测 uniform 精度；B04（自适应）与容量类实验 BLOCKED | 需要策略层（Virthub 策略 crate）或本地最小实现 |
| G-08 | `csrc/attention/psp_kv/common/quantize_and_scatter_kernel.cu:44-66` | 写路径只产出 token-major V（basic 布局）；enhanced/btkv 读者的 V 是转置布局 | `PSPKV_FORMAT=1` 端到端会读到错位的 V | 补一个转置写变体；本轮只用 format 0 |
| G-07 | `baseline_compatibility.csv` / `BASELINE_NOTES.zh-CN.md` | 6 个候选 baseline 无一原生支持 Qwen3-1.7B（KIVI 仅 Llama/Mistral；Kitty 从 Qwen3-4B 起；QAQ 仅 Llama-2/OPT；KVTuner 预设 Llama-3.1/Mistral；QServe 拒绝 sm_120；Minima-KV 无公开代码） | 所有对照数字都属 adapted，须标 `implementation_kind` 与 patch hash | 优先 KIVI（E21 强制）→ Kitty（唯一 Qwen3-ready、成本最低） |

## 2. 已实施的最小修复（隔离副本）

脚本：`research/experiments/osdi-v1/patches/apply_e2e_minimal.py`（可 `--revert` 还原）。
只动四处，不碰 kernel、不碰策略、不碰 Ascend：

1. `CommonAttentionMetadata` 增加 `block_offsets: torch.Tensor | None`。
2. runner 生成整张表：`arange(total_blocks) * (num_kv_heads * 16 * head_size * 2)` 字节；
   若 `block_size != 16` 直接报错（kernel 的 BLOCK_SIZE 是编译期常量）。
3. `psp_kv_attn.py`：`kv_cache[0].view(torch.uint8)`；新增 `_store_current_kv()`，在 prefill 与 decode
   的统一入口里用 `meta.slot_mapping` 调 `quantize_and_scatter_kv`。
4. `format_generation == 0` 改变分派：直接调 `psp_attention_basic`，而不是每步把**整个 arena**
   反量化到 dense staging（旧写法的时间与上下文长度无关，测出来的 decode 时间没有意义）。

判定标准（写进 READINESS）：E05 能出 token 且与原生后端输出一致/接近；E03.mutation 显示篡改压缩字节
会改变输出（证明真的读了压缩页，而不是静默回退）。

## 3. 未纳入本轮的机制

- 策略层（逐块 f 判据、尾页保护、K/V 独立位宽、误差回退）：BLOCKED_IMPLEMENTATION。
- 容量回收（页关闭后真实归还 arena）：BLOCKED_IMPLEMENTATION；且受 G-05 容器约束。
- continuous batching / prefix sharing / CUDA graph 下的写路径：未验证（本轮 `enforce_eager=True`）。
- Ascend 路径：无连接，本轮不测。

## 4. 工时估计（不含等待资源）

| 项 | 估计 |
| --- | --- |
| 最小接线（本 patch）+ 调通 E05 | 0.5–1 天（已做一半） |
| 策略层最小实现（f 判据 + 尾页保护 + 回退） | 2–3 天 |
| 变量跨度存储 + 分配器回收 | 4–6 天（依赖 Virthub 或等价实现） |
| KIVI 适配到 HF 质量/显存对比 | 1–1.5 天 |
| Kitty 适配（Qwen3 4B/8B） | 2–3 天 |

## 1b. G-08：写路径只生产 basic 布局，enhanced/btkv 读者无对应写入器

`csrc/attention/psp_kv/common/quantize_and_scatter_kernel.cu:44-66` 把 K 与 V 都按 token-major
`[head][block_offset][d]` 写入；而 enhanced/btkv 的 V 布局是转置 `[head][d][block_offset]`
（`quantize_and_scatter_kernel.cu:5` 自述 "V 按 token-major 写（只匹配 basic 格式）"）。
因此 `PSPKV_FORMAT=1`（enhanced 直读）在没有新写入器之前会**读到错位的 V**。
本轮 E05/小矩阵一律 `PSPKV_FORMAT=0`（basic 直读），enhanced 只做离线 kernel 基准（E09），
其延迟数字来自 reference 布局的合成张量，不经过写路径。
要端到端跑 enhanced，需补一个把 V 写成转置的 scatter 变体（约 1 天，含正确性测试）。

---

# develop（`c2fb80a`）复测后新增的缺口

develop 分支重写了 attention 路径（split-K basic kernel、tensor-core enhanced kernel、
带 per-group scale 的 `quantize_and_scatter_kv`），本节记录 2026-11-14 17:24 构建后
实测到的三个新缺口。三条都**不是**架构主张的否定，而是"当前 checkout 的默认配置不可用"。

## G-09：block size 在 C++ 与 Python 两侧默认值不一致（已找到运行时修复）

- C++ `csrc/attention/psp_kv/common/psp_kv_config.cuh` 默认 `#define PSP_KV_BLOCK_SIZE 16`；
  `CMakeLists.txt:723-726` 只在构建时**环境变量存在**的情况下把值镜像进编译定义，默认不镜像。
- Python 侧 `vllm/v1/attention/backends/psp_kv_attn.py:36` 与
  `vllm/v1/worker/gpu_model_runner.py:6612/6750/6840` 默认 **128**。
- 后果：引擎按 128 token/block 分配与寻址，kernel 按 16 token/block 读写 →
  decode 读到错位 KV。表现为首 token 正确（prefill 走 SDPA）、后续 token 乱码。
  实测：`' Paris in ....ose1ore'`、`' Paris Paris Paris ...'`。
- 修复（无需重编）：`export PSP_KV_BLOCK_SIZE=16`，Python 侧随之用 16，
  `get_supported_kernel_block_sizes()` 返回 `[16]`，引擎 block_size=16。
  修复后同一 prompt 与原生后端**逐字一致**。
- 建议上游：把 Python 默认值改成与 C++ 一致（或构建时强制导出宏），并在 engine 启动时校验。

## G-10：basic（format_generation=0）读者不支持 per-group fp8 scale

- `fmt0 + lossless` 正常（9/16 逐字一致，前缀一致率 0.59，剩余差异来自 greedy 数值漂移）。
- `fmt0 + e4m3` 完全错误（0/16，前缀一致率 0.05）：basic kernel 的 fp8 反量化没有
  使用 develop 新引入的 per-(block, head, scale-group) `scale_table`。
- `fmt1（enhanced）+ e4m3` 正常（9/16，前缀 0.61）。因此本轮 PSP 实验统一用 `PSPKV_FORMAT=1`。

## G-11：PSP-KV 后端在 `enforce_eager=False` 时非法访存

- 实测 `enforce_eager=False`（默认，触发 CUDA graph 捕获 + torch.compile）
  在 engine 初始化阶段抛 `torch.AcceleratorError: CUDA error: an illegal memory access`。
- `enforce_eager=True` 一切正常。→ 本轮所有 PSP 数字都是 eager 数字；
  性能主表必须配"原生 eager"（B01）作为同口径对照，不能拿原生 cudagraph 数字比。

## 复测口径

`PSP_KV_BLOCK_SIZE=16`、PSP 方法 `PSPKV_FORMAT=1`、`--enforce-eager`、
B01 = 原生 FLASH_ATTN + `--enforce-eager` 作为同口径基线。

## G-12：无法做 teacher-forced NLL

- 想用同一续写序列比较各方法的 decode 质量（这是唯一能区分"表示有损"与"greedy 漂移"的指标），
  需要把受约束 token 的 logprob 强制出来。
- 本版 vLLM 的 `SamplingParams` 没有 `logits_processors` 参数（`LLM.__init__` 有，
  但只能在构造时传入、无法按请求切换目标序列），offline 路径无法实现逐请求强制。
- 替代方案（未实现）：直接 hook `PSPKVAttentionImpl.forward` 记录 logits，或在 engine 内部
  起一个自定义 sampler；两者都超出"只做最小隔离实现"的范围。
- 影响：E11 只能用"逐字一致率/前缀一致率"报行为一致性，不能报 PPL/NLL。

## G-05 修正（2026-11-14 18:40 实测）

原判断"fixed 16-bit container 无内存节省"过严。`_compute_block_offsets` 实际按精度给每块
字节跨度（lossless 2 B、fp8 1 B、fp4 0.5 B），同一字节预算 146 374 656 B 下：
lossless 4 467 块 / e4m3 8 934 块 / fp4 17 868 块，即 **1× / 2× / 4× 的 token 容量**。
仍然是 fixed *byte budget*，不是"页关闭后把字节还给 allocator"；E16/E18 的在线回收
（页从 fp16 降到 fp8 后立即多接纳请求）仍需验证。

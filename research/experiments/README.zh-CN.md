# NVIDIA 侧 PSP-KV vs 正常推理 对比实验

## 目标

在可用 N 卡上，用 **develop 分支最新提交** 的 vLLM（`f2d13a0`，2026-10-31）对比：

1. **正常推理**：vLLM 默认注意力后端（FLASH_ATTN），BF16 KV；
2. **PSPKV**：`VLLM_ATTENTION_BACKEND=PSP_KV`（Enhanced / Basic 格式，e4m3 / adaptive FP4）。

模型（用户确认，Qwen3-8B 重复项为笔误）：

| 名称 | HF repo（hf-mirror） | 结构 | 备注 |
| --- | --- | --- | --- |
| Qwen3-8B | `Qwen/Qwen3-8B` | Qwen3ForCausalLM，bf16 | 单卡 80G 冒烟 |
| Qwen3-32B | `Qwen/Qwen3-32B` | Qwen3ForCausalLM，bf16 | TP=2 |
| Llama-3.1-8B | `NousResearch/Meta-Llama-3.1-8B`（官方 gated，镜像同权重） | Llama，bf16 | 单卡 |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B` | Qwen3_5ForConditionalGeneration（多模态） | 仅文本评测，TP=2 |
| Qwen3.6-35B-A3B | `Qwen/Qwen3.6-35B-A3B` | Qwen3_5MoeForConditionalGeneration（MoE+多模态） | 仅文本评测，TP=2 |

## 指标

- **容量**：启动日志 `GPU KV cache size: N tokens`（固定 `--gpu-memory-utilization 0.85`），以及可服务最大请求数/上下文。
- **性能**：`vllm bench serve`（random 1024 输入 / 128 输出，64 prompts，并发 1/8/32）：TTFT、TPOT、输出吞吐、请求吞吐。
- **质量**：WikiText-2 分段 PPL（`prompt_logprobs` 平均 NLL）+ 固定 prompt 集 greedy 输出与 baseline 的逐 token 一致率、logits 差异（若可取）。

## 配置矩阵（每个模型先跑前 3 行）

| 配置 | 后端 | KV 存储 | 关键 env | 预期 |
| --- | --- | --- | --- | --- |
| `base` | FLASH_ATTN | BF16 | — | 基线 |
| `pspkv_e4m3` | PSP_KV | FP8 E4M3，变长字节 arena（1 B/elem） | `PSPKV_PRECISION=e4m3`，`PSPKV_AVG_BYTES=1.0` | 容量约 2×（相对 BF16） |
| `pspkv_adaptive` | PSP_KV | 块级 e4m3/fp4（0.5–0.75 B/elem） | `PSPKV_ADAPTIVE_PRECISION=1`，`PSPKV_ADAPTIVE_E=0.5` | 容量 2.7–4×，质量待测 |
| `base_fp8`（可选） | FLASH_ATTN | vLLM 原生 FP8 KV | `--kv-cache-dtype fp8` | 对照 |
| `pspkv_basic`（可选） | PSP_KV | Basic 格式 | `PSPKV_FORMAT=0` | 格式对照 |

## 运行环境（计划）

- 首选 **Tiger8**（`192.168.20.8`）：Ubuntu 24.04，384 核，503G，4×A100 80G + 1×A100 40G，CUDA 12.9 / driver 575，NFS 家目录 16T 空闲。
- 远程工作目录：`~/pspkv-src`（develop f2d13a0 源码），`~/pspkv-env`（venv，torch 2.11.0+cu129），`~/models`（模型），`~/pspkv-logs`（日志）。
- 构建：`CC=gcc-13 CXX=g++-13 CUDA_HOME=/usr/local/cuda-12.9 MAX_JOBS=32 uv pip install -e . --no-build-isolation`。

## 状态

- [x] develop 最新提交确认：`f2d13a0`
- [x] 源码打包上传 Tiger8（87M → ~/pspkv-src）
- [x] 模型可用性与大小确认（hf-mirror，~19MB/s）
- [ ] Tiger8 venv + torch 2.11.0+cu129（下载中，因国内网络切 SJTU/TUNA 镜像重试）
- [ ] vLLM 编译
- [ ] 模型下载（Qwen3-8B 优先）
- [ ] Qwen3-8B 单卡冒烟（base vs pspkv_e4m3）
- [ ] 其他模型 TP=2 扩展

> 备注：2026-11-08 13:5x 起 Tiger 集群不可达 —— Windows 侧 **Sangfor aTrust VPN 断开**（`aTrustVNIC Disconnected`，`192.168.x` 路由消失），WSL 侧 `2.0.0.x` 隧道网卡也随之消失；需在 Windows 托盘重新连接 aTrust 后继续。BUPT GPU 节点（`bupt-gpu2` 5090D 24G）仍可访问，但其 CUDA toolkit 仅 12.0，不足以构建 torch 2.11/cu129 + sm_120，故研究环境仍以 Tiger8 为主。

## 脚本

- `run_case.sh`：启动 vLLM server（按配置注入 env）→ 记录 KV 容量 → 跑 `vllm bench serve` → 停止 server。
- `eval_quality.py`：离线加载模型，计算 WikiText-2 分段 PPL，并生成固定 prompt 的 greedy 输出（用于跨配置一致性对比）。
- 结果写入 `research/experiments/results/<model>/<config>/`（server.log、memory.txt、bench JSON、quality.json）。

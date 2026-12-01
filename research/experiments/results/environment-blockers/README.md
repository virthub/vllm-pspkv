# 环境阻塞记录（Tiger8 A100）

## 1. TP ≥ 2 无法启动（阻塞 32B/27B/35B）

现象：
- `vllm serve Qwen3-8B --tensor-parallel-size 2`（GPU3,4，util 0.45）在 worker 打印
  `vLLM is using nccl==2.28.9` 后**无任何后续日志、无进度**，健康检查 150s 超时；
  两个 worker 进程保持 ~90% CPU 忙等状态。
- 相同 TP=2 换 `--disable-custom-all-reduce`、`NCCL_P2P_DISABLE=1`、`NCCL_IB_DISABLE=1` 仍挂起。
- **裸 PyTorch NCCL 测试**：两个 rank `dist.all_reduce` 在 120s 内不返回（`torch.distributed.run` rc=124 超时）；
  在可见设备不一致的变体中 rank1 直接报 `NCCL error ... Cuda failure 101 'invalid device ordinal'`。
- 结论：**该节点上 NCCL 双卡集合通信不可用/不可靠**（节点 100% 被其他用户占满，5 卡中 4 卡 80G 都有他人进程），
  与 vLLM 模型大小无关（Qwen3-8B 同样复现）。

影响：
- Qwen3-32B（65G）、Qwen3.8-27B（56G）、Qwen3.6-35B-A3B（72G）在 Tiger8 上至少需要 2 卡；
  当前无任何一张 80G 卡空闲 ≥68G，且 TP 不可用 → **三模型在 Tiger8 上无法评测**。
- Qwen3-8B、Llama-3.1-8B 单卡数据已完成，不受影响。

## 2. 备选节点

- **Tiger12（192.168.20.12，L40 46G×4 全空闲 + 2×RTX PRO 6000 98G，driver 580.178，CUDA 12.8）**：
  已上传源码，正在构建 vLLM（torch 2.11.0+cu128，arch 8.9）：
  - 用于 **SM89 原生 FP8 MMA** 的 e4m3 速度验证（A100 无 FP8 MMA，这是 A100 上变慢的硬件原因）；
  - L40 46G×2 可 TP=2 跑 32B/27B，46G 可单卡跑 27B/35B（若显存够）。
- Tiger11（4090 SM89）：网络到 pytorch 镜像过慢/损坏，构建反复失败，已放弃，改用 Tiger12。

## 3. 其他已解决/待记录

- A100 编译需 sm80 FP8 MMA guard（已打补丁）。
- 系统 Python 缺头文件 → 用 uv 管理 CPython 3.12.16。
- torchvision 与 torch 2.11 不匹配 → 装 `torchvision==0.26.0+cu129`。
- `--disable-log-requests` 在 0.20 已移除。
- chunked prefill + e4m3 正确性 bug（单独文档）。


## 更新：Tiger8 恢复后 TP=2 仍然失败（2026-11-08 22:27 UTC）

Tiger8 在 NFS 卡死约 1 小时后恢复；恢复后重新测试 `vllm serve Qwen3-8B --tensor-parallel-size 2`（GPU3/4）：
健康检查 150s 仍超时（`TP2_TEST ok=0`），说明 **A100 上的 TP 失败不是节点临时状态，而是该构建/环境的稳定问题**（NCCL 初始化挂起）。
因此 32B/27B/35B 的 A100 TP 评测不可行；已改用 Tiger12 L40 TP=2。

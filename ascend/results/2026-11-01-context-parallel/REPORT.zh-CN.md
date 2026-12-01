# 上下文并行与 FP16 KV 通信：实现及现场验证

日期：2026-11-01；Ascend 910B3；实际 CP=2 使用物理卡 4、7。

已实现独立 CP 实验路径，验证 FP16 KV 通信载荷减半、通信阶段接近减半，
原来的双卡测试入口和历史结果没有覆盖。**未实现“4B 长上下文整轮 30 秒且量化必定更快”。**
新增 0.6B 快速入口完成整轮约 30 秒的模型测试，但完整形状预热后的端到端收益并不稳定。
所有正、负结果均保留，没有更改精度基线来放大收益。

## 1. 原测试保护

原目录 `/root/zhang/pspkv-fp32-run-20261029/ttft-dual-source-20261031` 不改动。
`run_fp32_ttft_dual_benchmark.sh`、`run_fp32_ttft_benchmark.sh`、
`benchmark_fp32_ttft_npu.py` 在本轮前后 SHA256 校验全部一致。
旧 `libfp32cube-v4.so`、`libfp32vector-v8.so`、`libfp32writer.so` 的 SHA256
也与之前冻结值一致。旧控制入口现场 `--phase smoke` 通过，汇总 complete、failures 为空，
两个输出计时点的 FP32/FP16 生成 token 一致。该检查不替代重新跑整条 128K/2048 长测。

原命令继续使用 `PSPKV_FP32_CARD`、`PSPKV_FP16_CARD`、`PSPKV_TTFT_OUTPUT_DIR`。
新入口使用 `PSPKV_CP_*` 变量，源码和结果均位于 `/root/zhang/pspkv-cp-20261101`。
共享 uv 环境、模型缓存、原实验资产只读挂载。没有改安装包、驱动或旧 kernel。

证据：`raw/legacy-entrypoints.before.sha256`、`raw/legacy-entrypoints.after-check.txt`、
`raw/legacy-binaries.after.sha256`、`raw/legacy-smoke-unchanged/`。

## 2. CP 实现与改动

源码在 `ascend/context_parallel/`，服务器部署到 `/root/zhang/pspkv-cp-20261101/source/`。

1. `experiment.py`：每卡复制模型权重；按 zigzag 分配两段上下文，并使用全局 RoPE 位置。
   Prefill 中每层环形交换 KV 分片；全局因果 mask 与 online softmax 保留完整历史语义。
2. FP32 对照保留 FP32 KV；压缩方案存储并发送 FP16 KV，参与 QK/PV 时转回 FP32。
   两种方案的模型矩阵、softmax、归约和输出均保持 FP32，禁用 HF32。
3. Prefill 改为 KV tile 外循环，转换后的 tile 复用于多个 Q tile，跳过完全在未来的块。
   不分配整个远端上下文的 FP32 影子；位置元数据和 ring 接收缓冲区跨层复用。
4. `native/cp_fp32_cube.asc`：基于原冻结 v4 的独立副本，注册 `psp_kv_cp_fp32_cube`。
   保留 UB FP16 Cast、FP32 Cube QK/PV 和有界 GM 桥接，导出每个 head 的 max、分母、未归一化输出。
5. Decode 本地 KV 分片计算后，执行一次 FP32 all-gather，再用原生 Vector kernel 合并全局 softmax。
   没有把局部注意力输出直接求和，也没有将统计量降到 FP16。新 token 的 KV 仅写入一个 owner rank。
6. `launch.py`：用标准库启动 rank，避免额外 torchrun 父进程重复加载 Torch；
   所有 rank 正常退出后在同一容器汇总，减少第二个汇总容器的启动开销。
7. `run.sh`：同一组 CP 卡依次比较两种精度；`run_dual.sh`：两组卡并发比较；
   `run_quick.sh`：明确指定 0.6B 的快速预设。三个入口均检查卡占用且不覆盖已有输出目录。

Prefill 的 Torch 实现仍产生有界 FP32 GM tile；Decode 仍有 Vector/Cube 间的 GM 桥接。
当前没有 ring 通信与计算重叠，不宣称完成了纯片上融合 prefill kernel。

**新 FP16 prefill 会使用已压缩 KV，而旧入口是在 FP32 prefill 后才整体转 FP16。**
因此新旧测试不能混作同一算法的纯 CP 加速对照；精度对照必须在新 CP 路径内部进行。

## 3. 正确性验证

- CPU 检查覆盖 zigzag 分区、因果 key 数量、全未来 mask、在线 softmax、缺失 rank/轮次、
  输入/配置变化、非有限计时、rank 输出不一致，以及独立组报告合并，共 10 项通过。
- 实际两卡验证了 256、8192、131072 长度的 KV 分片，含跨分片因果 mask 和全局 softmax 合并。
- 128K primitive 只有 4 个 query，不是完整 128K 模型 prefill，不能作为整模型耗时。
- FP16 primitive 参考使用“FP16 已存数值解码后的 FP32 计算”，不是宣称量化没有误差。
- 4B/256 输入/8 输出：CP FP32 和 FP16 的生成 token 均与单卡 FP32 参考一致。
  CP FP32 最后 logits 最大误差约 3.6e-5，FP16 约 5.9e-3；短 token 一致不代表所有任务无损。
- 两卡 CP=2 完整模型实际测至 8192 输入；131072 目前完成 primitive 验证，
  未在新 CP 路径完成完整 128K/2048 端到端测量。
- 双组调度在两张卡各 CP=1 下做了现场短测；四卡 CP=2×2 的完整长请求尚未现场验证。

128K primitive：FP32 ring 最大误差 1.21e-07，
FP32 decode 最大误差 1.21e-07；
FP16 ring 最大误差 1.15e-07，
FP16 decode 最大误差 8.75e-08。

## 4. FP16 通信的实测收益

在两个 rank 上各提交 512 MiB FP32 KV 或 256 MiB FP16 KV。
通信先预热两轮，再交替执行顺序共测六轮，取每轮较慢 rank 的同步耗时：

| 指标 | FP32 KV | FP16 KV |
| --- | ---: | ---: |
| 每卡发送的 KV 张量载荷 | 512 MiB | 256 MiB |
| 通信中位耗时 | 29.054 ms | 14.830 ms |

FP16 通信耗时降低 **48.96%**，约为 **1.96 倍**速度。
这是预热后的通信阶段结果，不包含模型，也不能推导整个请求加速两倍。
原始记录见 `raw/ring-128k-warm-benchmark/verify-rank-0.json`。
其 `cases` 中的首次 HCCL 调用含初始化，性能比较只使用 `ring_benchmark` 六轮数据。

## 5. 完整形状预热后的快速模型对照

模型 Qwen3-0.6B，FP32 权重和计算，CP=2，4096 输入、4 输出、batch=1；
两轮顺序为 FP32→FP16、FP16→FP32，预热输入也为 4096。

| 指标 | FP32 KV | FP16 KV | FP16 延迟降低 |
| --- | ---: | ---: | ---: |
| ttft_seconds | 0.316781 s | 0.327298 s | -3.32% |
| prefill_seconds | 0.314478 s | 0.325074 s | -3.37% |
| decode_seconds | 0.170607 s | 0.176920 s | -3.70% |
| total_seconds | 0.487388 s | 0.504219 s | -3.45% |

整轮从 shell 启动至表格准备完成为 **29.752 秒**，
包括 Docker/Python/HCCL、模型加载、预热、实测和进程退出。
这是新进程冷启动，操作系统文件缓存和镜像缓存没有清空。
该场景满足本次半分钟目标，但 **FP16 请求反而慢约 3.45%**。
两轮所有请求的生成 token 均相同。此处没有保证量化必定更快，也不能保证所有系统负载下低于 30 秒。

原始记录：`raw/quick-06b-4096-4-full-warm/`。

## 6. 开发过程测量与负结果

下表均是实际结果；除明确标记完整形状预热者，其余仅用 256 token 预热。
较短预热可能让首个大形状的初始化偏向先跑的 FP32，因此正收益不能视为稳态证明。

| 模型与输入/输出 | 实验 | FP32 total | FP16 total | FP16 延迟降低 | 整轮墙钟 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4B 256/8 | v1 两次归约 + Torch 统计量 | 1.008999 s | 1.076814 s | -6.72% | 44.526 s |
| 4B 256/8 | v2 一次交换 + 原生合并 | 0.726324 s | 0.691913 s | +4.74% | 30.245 s |
| 4B 4096/8 | v3 | 1.138009 s | 1.185951 s | -4.21% | 34.036 s |
| 4B 8192/4 | v4 | 2.071347 s | 1.986348 s | +4.10% | 35.370 s |
| 0.6B 4096/4 | 一轮 | 0.474702 s | 0.454202 s | +4.32% | 25.286 s |
| 0.6B 4096/4 | 两轮，256 预热 | 0.542590 s | 0.519230 s | +4.31% | 29.240 s |
| 0.6B 4096/4 | 四轮，256 预热 | 0.492577 s | 0.487881 s | +0.95% | 31.411 s |
| 0.6B 4096/4 | 两轮，完整形状预热 | 0.487388 s | 0.504219 s | -3.45% | 29.752 s |

v1→v2 的同形状开发测量中，decode 从 FP32 0.837 s / FP16 0.881 s，
降至约 0.582 s / 0.553 s。rank 0 的 FP32 统计量准备、两次归约和收尾 Event 区域合计
约 293 ms，v2 的一次 all-gather 加原生合并约 72 ms。
这支持优先减少统计量小算子和通信启动次数；但多处实现同时变化，不是严格单因素消融。
Event 时间包括依赖、CPU 发射间隙与等待，不能相加为跨卡纯网络时间。

0.6B 较早的两轮测量曾观察到 +4.31%，但其中一轮反而略慢；
完整形状预热后变成负收益。因此主结论使用完整形状预热结果，保留早期记录以供审计。

追加 batch=8 的测试因 NPU4 被外部新任务占用，在 preflight 阶段退出，没有生成性能数据。
见 `raw/quick-06b-b8-2048-2-full-warm.launch.log`，不能把它当成已测试的大 batch 结果。

## 7. 剩余瓶颈与边界

- 两个精度的 FP32 attention、模型 matmul 和权重读取仍然相同；通信降低并不保证端到端降低。
- 短上下文的网络节约较少，Cast、张量打包、HCCL 发射和等待可能抵消节约。
- Decode 已保留 KV 分片，只交换 FP32 统计量；这部分通信量不会因为 KV 存储改成 FP16 而减半。
- Prefill 还存在大量 Torch tiled BMM/online-softmax 小算子和有界 GM tile；尚未完成原生融合 prefill。
- 对完整 tile，当前 FP32 Cube 路径可直接读原 KV；FP16 路径仍有 UB Cast 后的 GM 桥接。
  逻辑上包含 2B 源读取、4B 临时写入和 4B Cube 读取，不能仅按源 KV 从 4B 到 2B 推断总访存减半。
  桥接的部分传输可能命中 L2，实际 HBM 流量还需要硬件 profiler 测量。
- 权重在 CP 各卡复制，模型加载和单 token 权重计算不会由 CP 自动按卡数分摊。
- 因果负载由 zigzag 改善，但 ring 尚未与计算重叠，跨卡归约也仍有每层一次的固定开销。
- 后续应在可用资源上补充完整形状预热的大 batch、长输入以及 CP=2×2 四卡测试，
  然后决定是否值得投入原生融合 prefill 和 ring 流水。不能预先承诺量化一定更快。

## 8. 复现入口

完整命令、计时定义和已知限制见 `ascend/context_parallel/README.zh-CN.md`。

```bash
# 独立 4B CP=2 精度对照，保留真实长请求；不能保证半分钟完成
PSPKV_CP_CARDS=4,7 \
PSPKV_CP_RESULTS=/root/zhang/pspkv-cp-20261101/你的新结果目录 \
bash /root/zhang/pspkv-cp-20261101/source/run.sh \
  --input 131072 --outputs 2048 --rounds 1

# 显式 0.6B 快测，两轮完整形状预热；性能可能为负
PSPKV_CP_CARDS=4,7 \
PSPKV_CP_RESULTS=/root/zhang/pspkv-cp-20261101/另一个新结果目录 \
bash /root/zhang/pspkv-cp-20261101/source/run_quick.sh
```

两组 CP 卡并发使用 `run_dual.sh`，设置 `PSPKV_CP_FP32_CARDS=1,4`、
`PSPKV_CP_FP16_CARDS=6,7`。全部指定卡必须空闲，源码不自动停止其他任务。
在 tmux 中运行或加 nohup，使协调进程与 SSH 会话分离；结果与表格均写入新目录。

## 9. 资源与数据保护记录

本轮只为新实验暂停过 NPU4 的独立测试服务，保留容器和启动信息；卡 7 当时空闲。
之后原服务容器被外部任务删除并重建，NPU4 再次被新任务占用。
已停止本轮过期的资源监督进程，没有把已删除旧容器的配置强行覆盖到新服务上。
后续 batch 测试遇到新占用后直接退出，没有中断该新任务。

本轮新 CP 容器和编译容器均已退出，NPU7 为空闲；NPU1、6 的已有实验未停止，
NPU2、3、5 的既有服务未停止。旧脚本校验与旧短测已通过。
详细原始状态见 `raw/resource-final.txt`。没有对共享 GPU 做复位或修改驱动设置。

本地最终检查：10 项 CP 数学/汇总检查、11 项旧 TTFT 计时/合并检查全部通过；
新增源码、脚本、说明和报告的 pre-commit 检查通过。

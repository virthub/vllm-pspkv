# FP32 计算、FP16 KV 存储与通信：优化实验

本目录独立于 `context_parallel/` 和旧 `ttft-dual-source-20261031`。
服务器源码为 `/root/zhang/pspkv-cp-opt-20261101/source`，扩展为同级 `assets/`。
旧脚本、扩展和结果不覆盖。本实验基于 Transformers，不是 vLLM 服务或 TP 张量并行。

## 实现与优化

权重、QK、softmax、PV 和跨卡统计量均使用 FP32，禁用 HF32。
每卡复制权重，上下文按 zigzag 分片，保留全局位置和因果 mask。
Prefill 环形交换 KV，FP16 KV 存储与交换载荷为 FP32 的一半。
Decode 每卡读本地 KV，每层交换 FP32 softmax 统计量，再原生合并。
Decode 的统计量通信没有减半，不能声称全部网络流量减半。

三个新开关可独立消融：

- `--fused-cast`：一个 Vector kernel 同时转换 K/V，批量 DMA、UB 队列、向量 Cast，
  复用有界 FP32 tile，减少两次 Torch Cast 启动和临时分配。
- `--cache-lengths`：循环 owner 的长度元数据每个 decode step 更新一次，跨层复用。
- `--fused-writer`：一次原生 kernel 写 K/V，自动启用共享长度元数据。
  FP32 基线与 FP16 路径都使用这项公共优化。

Prefill 仍是 Torch FP32 tiled BMM，Cast 后的有界 tile 位于 GM，跨 query tile 复用。
Decode 复用冻结 Cube 实现的有界 GM 桥接。没有实现 UB 到 Cube 的直接传输，
也没有消除所有中间 GM 流量；ring 通信与计算尚未重叠。

## 快速复现

服务器上使用两张空闲卡，依次对比两种精度并输出表格：

```bash
ROOT=/root/zhang/pspkv-cp-opt-20261101
RUN_DIR="$ROOT/quick-$(date +%Y%m%d-%H%M%S)"
PSPKV_CP_CARDS=1,4 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run_quick.sh" \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

预设 Qwen3-0.6B、每条输入 2048、输出 2、batch=8、CP=2、两轮反转精度顺序，
完整形状预热，启用融合 Cast 和 writer。保留全部轮次，不挑选最好一轮。
小模型、短输出用于快速验证，不代表原来 4B/128K/2048 的结果。
模型加载、HCCL 初始化、预热及汇总均计入整轮墙钟；不能保证整轮小于 30 秒。
镜像、模型和扩展需事先准备，操作系统文件缓存没有清空。

原来 4B 模型的对照，默认 Qwen3-4B-Instruct-2507：

```bash
RUN_DIR="$ROOT/4b-$(date +%Y%m%d-%H%M%S)"
PSPKV_CP_CARDS=1,4 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run.sh" \
  --input 1024 --outputs 2 --batch 8 --rounds 2 --warmup-input 1024 \
  --fused-cast --fused-writer \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
```

修改 `--input/--outputs/--batch` 调整请求；`--warmup-input` 应等于正式输入，
避免首次大形状初始化偏向先执行的一方。输入必须为 `2 × CP 卡数` 的倍数。
固定输出长度，不因 EOS 提前结束。`run.sh` 默认不启用新优化，快速预设默认启用。
卡被占用时入口退出，不自动停止其他任务。

## 两组卡同时测量

```bash
RUN_DIR="$ROOT/dual-$(date +%Y%m%d-%H%M%S)"
PSPKV_CP_FP32_CARDS=1,4 PSPKV_CP_FP16_CARDS=6,7 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run_dual.sh" \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 2048 --outputs 2 --batch 8 --rounds 2 --warmup-input 2048 \
  --fused-cast --fused-writer \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
```

两组必须大小相同、卡号不重叠、全部空闲，结束自动合并表格。
正式复测交换卡组，使用新结果目录。这里每个版本用两张卡，共四张卡；
旧双卡脚本是一张卡一个版本，保持不变。

## 指标与限制

- TTFT：输入开始处理至首 token 返回 CPU 并同步。
- Prefill：含 KV Cast、ring 和 attention，通常略小于 TTFT。
- Decode：首 token 就绪至剩余固定输出返回 CPU 并同步；输出 2 时只有一个 decode step。
- Total：TTFT + Decode；每轮取完整请求最慢的 rank，再对全部轮次求平均。
- Cold wall：shell 启动至汇总生成，含 Docker/Python/HCCL/加载与预热。
  最后的容器退出清理可能另有少量时间。
- Ring 字节数为 KV 张量载荷，不是网络硬件计数器，不含协议开销。

保存 `summary.json`、`comparison.csv`、`terminal.log`、`rank-*.json`、`launch.json`
和源码/扩展哈希。汇总拒绝缺失 rank/轮次、输入不同、阶段不自洽、rank 输出不同、
优化开关或扩展哈希不一致的对照。负结果同样保留。
短生成 token 一致不能代替任务质量与长生成评测。
`--reference` 可额外测单卡 FP32 参考（输入最多 4096），计入整轮墙钟。
`--profile` 增加 Event 开销，应与正式无 profiler 测量分开。

## 验证与构建

```bash
PSPKV_CP_CARDS=1,4 PSPKV_CP_VERIFY=1 \
PSPKV_CP_RESULTS="$ROOT/verify-$(date +%Y%m%d-%H%M%S)" \
bash "$ROOT/source/run.sh" --input 8192 --fused-cast --fused-writer

.venv/bin/python -m unittest discover -s tests/standalone -p 'test_cp_*.py' -v
```

验证包括 causal ring/全局合并、FP16 载荷减半、Cast 尾块与 FP16 边界逐位一致、
FP32/FP16 writer 逐位一致。追加 `--benchmark-cast` 可测预热转换微基准，不是端到端耗时。
在已有镜像的 uv 环境中构建 Cast 扩展：

```bash
/workspace/pspkv-native-build/.venv/bin/python /cp/native/build.py \
  /cpassets/libcp-cast.so --source cp_cast.asc
```

`libcp-writer.so` 是复制到独立 assets 的冻结 writer，原扩展不修改。
新结果只使用 `PSPKV_CP_RESULTS`，不用旧 `PSPKV_TTFT_OUTPUT_DIR`。

# Ascend 上下文并行：FP32 计算、FP16 KV 存储与通信

本目录为独立实验，不修改原来的 `ttft-dual-source-20261031`、原生扩展或历史结果。
默认仍为 Qwen3-4B-Instruct-2507，权重、QK、softmax、PV 和跨卡统计量均为 FP32，禁用 HF32。
这是 Transformers 模型实验，不是 vLLM 服务、动态批处理或 TP 张量并行。

## 实现

- 权重在每张卡复制；输入按 zigzag 分为两段分配给每个 rank，保留全局 RoPE 位置。
- Prefill 交换各 rank 的 KV 分片，使用全局因果 mask 和 online softmax。
- FP32 对照存储/发送 FP32 KV；FP16 方案存储/发送 FP16 KV，KV 载荷字节数减半。
- Prefill 按 KV tile 转为 FP32，并在多个 query tile 间复用；不建立整个上下文的 FP32 解码副本。
- Decode 每个新 token 的 KV 只写入一个 owner rank；各卡读取本地 KV 分片。
- 独立原生 Cube 扩展融合 FP16 Cast 与本地 attention，导出 FP32 的 max、denominator、未归一化输出。
- 每层只做一次 FP32 统计量 all-gather，然后由原生 Vector kernel 合并全局 softmax。
- Decode 无需交换完整 KV；FP16 通信的直接收益主要发生在 prefill 的 KV 环形传输。
- 跨层复用位置元数据和 ring 接收缓冲区。当前 ring 传输与计算未重叠。

注意：prefill 的 FP16 KV 也参与当层注意力。原测试入口是 FP32 prefill 后再转换整个 KV；
二者的算法及计时口径不同，不能将新旧结果的全部差异都归因为上下文并行。
新方案必须用相同 CP 卡数、分片、调度和预热流程比较 FP32 KV 与 FP16 KV。

Prefill 目前由 Torch FP32 tiled BMM 实现，Cast 输出仍会形成有界 GM tile。
Decode 复用冻结 Cube 路径的 UB Cast 和有界 GM 桥接，不宣称实现了 UB 到 Cube 的直接连接。
基础源码来自 `cube-v4-2048-frozen.asc`，SHA256 为
`f1e6215ca05ebb6ef38d5177f35d7ba36b9dd1bfd3a426351b44e4fe64ac1bb8`。
新扩展注册到 `psp_kv_cp_fp32_cube`，不会覆盖旧扩展命名空间。

## 运行：同一组卡依次测两种精度

服务器已部署源码和预编译扩展至 `/root/zhang/pspkv-cp-20261101`。
新入口默认不终止已有任务；需要先腾出指定卡。两种方案在同一组硬件上对照：

```bash
RUN_DIR=/root/zhang/pspkv-cp-20261101/cp2-$(date +%Y%m%d-%H%M%S)
PSPKV_CP_CARDS=4,7 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash /root/zhang/pspkv-cp-20261101/source/run.sh \
  --input 8192 --outputs 8 --rounds 1 \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

修改 `--input`、`--outputs`、`--batch`、`--rounds` 即可调整请求。
输入长度必须是 `2 × CP 卡数` 的倍数。新入口保留内部预热，并将其计入整轮墙钟时间。
`--profile` 记录 KV store/pack/Cast、ring、attention、统计量交换和原生合并事件；
建议仅对短输入和短输出来开启，避免大量逐算子 Event 增加测量开销。
`--reference` 在 rank 0 上额外跑单卡 FP32 参考生成，限定输入不超过 4096，属于正确性检查。
固定输出长度，不因 EOS 提前结束。
它也计入整轮墙钟时间，不应与未启用该项的冷启动时间混用。

## 运行：两组 CP 卡同时测两个版本

例如一组卡 1、4 共同跑 FP32 KV，另一组卡 6、7 共同跑 FP16 KV：

```bash
RUN_DIR=/root/zhang/pspkv-cp-20261101/dual-cp2-$(date +%Y%m%d-%H%M%S)
PSPKV_CP_FP32_CARDS=1,4 PSPKV_CP_FP16_CARDS=6,7 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash /root/zhang/pspkv-cp-20261101/source/run_dual.sh \
  --input 131072 --outputs 2048 --rounds 1 \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

两组必须同样大小、卡号不重叠，并且全部空闲。结束后自动合并表格。
正式对比需交换卡组复测；单次固定分组不能排除卡间差异。
此命令保留完整长请求，不能保证 30 秒结束，也不保证 FP16 KV 一定更快。

## 指标与原始记录

- TTFT：开始模型处理至首 token 返回 CPU 并完成阶段同步。
- Prefill：模型 prefill，包括 KV Cast、ring 通信和当前分片的 attention。
- Decode：首 token 就绪后至固定输出全部返回 CPU，并完成同步。
- Total：TTFT + Decode。每轮选择整条请求耗时最长的 rank，保持阶段相加关系。
- Cold wall：从 shell 入口开始，经过 Docker、Python、HCCL、模型加载、预热和实际测量，
  直到汇总表准备完成。不会排除准备时间后将其冒充整轮 30 秒。
- KV bytes：实际提交给 ring 的 KV 张量载荷字节数，不包括 HCCL 协议额外开销。
- collective tensor bytes：提交的 FP32 统计量大小，不是网卡实测字节数。
- Event 分段耗时包括依赖与等待，不能视为纯网络传输时间或独占算力时间。

根目录保留 `summary.json`、`comparison.csv`、`terminal.log`、`worker-console.log`、
`rank-*.json`、`launch.json`、`source-assets.sha256`。
双组入口在 `fp32/`、`fp16/` 保留各组原始记录，根目录保留最终合并结果。
汇总会拒绝不完整 rank、不同输入/配置、缺失轮次、阶段时间不一致或 rank 输出不一致。
负性能结果照常保留。短生成一致并不证明所有任务无损。

## 原生扩展重新构建

使用 uv 管理的 `.venv/bin/python`，在原有 Ascend 镜像中执行，输出写入本实验独立 assets：

```bash
/workspace/pspkv-native-build/.venv/bin/python /cp/native/build.py \
  /cpassets/libcp-fp32-cube-v2.so --link-tiling
```

低层 NPU 验证不加载模型，检查 causal ring、FP32 全局合并与 FP16 通信载荷：

```bash
PSPKV_CP_CARDS=4,7 PSPKV_CP_VERIFY=1 \
PSPKV_CP_RESULTS=/root/zhang/pspkv-cp-20261101/verify-new \
bash /root/zhang/pspkv-cp-20261101/source/run.sh --input 8192
```

本地 CPU 数学与报告检查：

```bash
.venv/bin/python -m unittest discover -s tests/standalone -p 'test_cp_*.py' -v
```

## 半分钟快速入口：显式使用 0.6B 模型

`run_quick.sh` 是独立的小模型预设，不改变 `run.sh` 的 4B 默认值，也不改变旧测试。
使用 Qwen3-0.6B、严格 FP32 计算、CP=2、4096 输入、4 token 输出、两轮反转顺序。
它用于快速观察通信与实现是否跑通，不等价于 4B、128K 输入的性能结论。
首次镜像/扩展准备不包含在已准备好的测试入口内；每次模型加载和预热都计入墙钟时间。
操作系统文件缓存未清空，不能保证任意系统负载下都在 30 秒内完成。

```bash
RUN_DIR=/root/zhang/pspkv-cp-20261101/quick-$(date +%Y%m%d-%H%M%S)
PSPKV_CP_CARDS=4,7 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash /root/zhang/pspkv-cp-20261101/source/run_quick.sh \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

如果比较固定 4B 模型，请使用 `run.sh`，不要将小模型的墙钟时间当成 4B 的结果。

快速入口用完整请求形状预热（`--warmup-input 4096`），以免首次大形状初始化偏向先跑的版本。
预热同样计入整轮时间。较早仅预热 256 token 的记录属于开发测量，应与完整形状预热结果分开。

可单独测量预热后的实际 KV 通信，避免用首次 HCCL 通道初始化时间冒充 FP32 通信成本：

```bash
PSPKV_CP_CARDS=4,7 PSPKV_CP_VERIFY=1 \
PSPKV_CP_RESULTS=/root/zhang/pspkv-cp-20261101/ring-new \
bash /root/zhang/pspkv-cp-20261101/source/run.sh \
  --input 131072 --benchmark-ring
```

这是通信与 attention primitive 的验证，不是 128K 模型端到端请求。
默认两轮通信预热、六轮正反顺序测量，保存每轮两卡中的较慢时间。

新入口只使用 `PSPKV_CP_RESULTS` 写结果，不使用旧入口的 `PSPKV_TTFT_OUTPUT_DIR`。
旧脚本、旧扩展、旧结果目录均不覆盖；共享的模型缓存与 uv 环境只读挂载。

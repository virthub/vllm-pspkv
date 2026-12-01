# 复现与验证

服务器实验目录：`/root/zhang/pspkv-softmax-20261028`，只用物理 NPU4。
原项目目录未覆盖，实验使用只读源码基底与冻结 overlay。

环境沿用上一轮：镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，CANN 9.0.0，910B3，
uv 管理的 `/workspace/pspkv-native-build/.venv/bin/python`。构建容器不挂设备。

## 构建

```bash
R=/root/zhang/pspkv-softmax-20261028
docker run --rm --volumes-from pspkv-cube-dev-20261027 \
  -v "$R:/softmax" \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  /workspace/pspkv-native-build/.venv/bin/python \
    /softmax/native-cast/build.py --source pspkv_cube.asc \
    /softmax/libpspkv_cube_cast-rebuilt.so'
```

`native-baseline` 为修改前，`native-vector` 仅改 softmax，`native-cast` 为最终 softmax + Cast。
`native-reader` 是失败的同步 + Cast 实验，`native-sync` 为单独同步实验，均未保留。
原 Native writer 继续使用上一轮 `pspkv-load-20261028/libpspkv_native_v3.so`。

## NPU 检查与单层测试

实际完整命令冻结在 `raw/in-npu.sh`、`raw/operator.sh`、`raw/vector-regression.sh`、`raw/isolate-reader.sh`、`raw/final.sh`。
`in-npu.sh` 挂载 stopped 开发容器的 volumes，显式选择 `/dev/davinci4`，不会启动该开发容器。
同一卡上的整模型进程全部退出后才运行 checker；不能在服务空隙另起占卡容器。

最终检查包括原始 develop 四精度参考、非相邻页、跨页长度、split 1/4/8/16、
动态图长度交换、有限 FP4 / channel scale / BF16 tail，以及完整 batch adapter 的重排、填充、混合 prefill/decode 与页面复用。
`final.sh` 必须达到 `cast_validation_complete` 及 `final_model_pipeline_complete` 成功标记。

典型单层测试：

```bash
# 在实验容器中；每个库用独立 Python 进程。
/workspace/pspkv-native-build/.venv/bin/python \
  /softmax/benchmark_cube_ablation_npu.py \
  --cube-library /softmax/libpspkv_cube_cast.so \
  --cases 8192:1,8192:32,32768:32,131072:1,131072:2 \
  --splits 4 --iterations 10 --output /softmax/cast.json
```

计时为每个 case 的 5 轮中位数，每轮 10 次 graph replay；正常计时不开阶段统计。
阶段区间单独采集，PV 区间包含下一 K tile 的预取，存在重叠，不能相加视为硬件利用率。
数据为合成单层 cache，不等于同等 batch 的整模型能装入一张卡，也不代表持续冷 HBM 流量。

最后的 `raw/trials/split-scan.sh` 等待所有模型退出及成功标记后，另测
`--splits 4,5,10,20 --cases 8192:32,32768:32,131072:1,131072:2`。
结果为 `raw/trials/split-scan.json`；它是调参补测，不改变主整模型统一的 split4。

## 整模型

完整启动参数和挂载见 `raw/model-before.sh`、`raw/model-after.sh` 及每个服务的 inspect JSON。
比较顺序为旧 FP8 → checker / 消融 → 新 FP8 → 原生 BF16，独立进程、同一模型、同一卡。

共同配置：Qwen2.5-7B base，BF16 权重，TP1；AOT mode3，FULL_DECODE_ONLY，
graph batch `[1,2,4,8,16,32]`，max model 131072，max seq32，显存比例0.85，
关闭 prefix caching / chunked prefill；FP8 使用 KEY_CENTER=1、BATCH_MODE=1、split4。

负载为 8192 输入并发1/32，130944 输入并发1/2，均输出64；额外 8192 并发32输出512。
同一组 prompt IDs 和 access codes，SSE 返回 token IDs 验证长度。
整波耗时包括 prefill、排队和 decode；decode 尾段从最后一个请求首 token 到达到最后一个请求结束。
同时列出尾段活跃请求数，不能把提交并发直接当成 GPU 每步 batch。

质量先于计时，WikiText 相同文本 hash、135/8192 输入各3窗口，每窗口128步。
只统计127个 decode 分数，排除首个 prefill 预测，共762个分数；hook 在计时前恢复。
这是固定窗口的诊断 PPL，不是完整 WikiText PPL 或综合任务准确率。

## 本地与结果复算

CPU 72 项回归与源码 pre-commit 使用同上一轮命令。对 `.asc` 另外显式执行 clang-format。
冻结原始 JSON 后：

```bash
.venv/bin/python ascend/results/2026-10-28-softmax/summarize.py
# 绘图依赖见 plot-requirements.txt，使用单独 uv venv，避免改项目环境。
/tmp/pspkv-load-plot/.venv/bin/python ascend/results/2026-10-28-softmax/plot.py
```

动态库、大型 profiler 数据不入 Git；源码、输出、日志、库 hash 和复现脚本保存在报告目录。

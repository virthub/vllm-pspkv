# 四模型首版 kernel 对照（2026-11-13）

这是 Huawei 910B3 的现场测试，不是图片中的 NVIDIA 结果。
列分别为原生 FP16 KV、原 C8 INT8/FIA、自制 INT8 decode。
本表使用融合写入优化前的首版；1.7B 后续优化见
[OPTIMIZATION.zh-CN.md](OPTIMIZATION.zh-CN.md)。

## 条件与计时口径

- 所有模式均为 FP16 模型计算、block=128、B=1、512 输入、64 输出。
- 同一物理卡 4 上顺序测试，TP=1，2 次预热、4 轮实测取均值。
- 各模式统一 eager，关闭 prefix caching / chunked prefill，KV pool 均为 512 MiB。
- 贪心采样、ignore_eos，预先生成 token ID；同模型不同模式校验 prompt hash 一致。
- 使用正常 engine 流式 API，计时包括请求提交、调度、模型执行和 token 返回；
  不包括加载模型、下载、预热、HTTP、分词和文本反编码。
- prefill/TTFT 截止首个 CPU 可见 token，包含 frontend/sampling 开销，
  不是单个 prefill GPU kernel 的纯执行时间。64 个输出包含首 token 和 63 次 decode。
- C8 使用已有未校准静态 scale=0.0625；新 kernel 不改变它的量化参数。

原生 FP16 源码未修改，但本轮统一 eager 不代表其默认 ACL graph 的最快配置。
与 NVIDIA 图片的绝对时间不能直接横比；这里只比较同一华为环境内各列。

## 结果

单位 ms，正百分比表示自制 INT8 耗时降低。

| 模型 | 阶段 | 原生 FP16 | INT8/FIA | 自制 INT8 | 相对 FP16 | 相对 INT8/FIA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | prefill/TTFT | 109.21 | 107.00 | 105.92 | +3.01% | +1.01% |
| Qwen3-0.6B | decode | 3267.52 | 3291.97 | 3009.59 | +7.89% | +8.58% |
| Qwen3-0.6B | total | 3376.73 | 3398.97 | 3115.51 | +7.74% | +8.34% |
| Qwen3-1.7B | prefill/TTFT | 98.75 | 120.16 | 112.32 | -13.74% | +6.52% |
| Qwen3-1.7B | decode | 2970.70 | 3391.10 | 3279.32 | -10.39% | +3.30% |
| Qwen3-1.7B | total | 3069.45 | 3511.26 | 3391.64 | -10.50% | +3.41% |
| Qwen2.5-1.5B | prefill/TTFT | 88.72 | 96.32 | 94.87 | -6.93% | +1.50% |
| Qwen2.5-1.5B | decode | 2686.38 | 2953.66 | 2823.18 | -5.09% | +4.42% |
| Qwen2.5-1.5B | total | 2775.10 | 3049.98 | 2918.05 | -5.15% | +4.33% |
| Qwen3-4B | prefill/TTFT | 122.30 | 140.95 | 134.31 | -9.82% | +4.71% |
| Qwen3-4B | decode | 3670.17 | 4254.63 | 3852.87 | -4.98% | +9.44% |
| Qwen3-4B | total | 3792.47 | 4395.58 | 3987.18 | -5.13% | +9.29% |

首版在四个模型中都快于 C8/FIA，但只有 0.6B 快于本轮 eager 原生 FP16。
新 kernel 只替换 decode，表中 prefill 差异不能当作其 prefill 优化收益。
原始每轮样本和标准差保留在
[comparison.json](results/models-20261113/comparison.json)。

## 输出检查

| 模型 | 自制 vs C8/FIA token 一致 | 自制 vs FP16 token 完全一致 | 样本观察 |
| --- | --- | --- | --- |
| Qwen3-0.6B | 4/4 | 0/4 | 均能续写短句，有大小写 token 差异 |
| Qwen3-1.7B | 4/4 | 0/4 | INT8 两路径均退化为 `0.0.0...` |
| Qwen2.5-1.5B | 4/4 | 4/4 | 本样本正常续写 |
| Qwen3-4B | 4/4 | 4/4 | 本样本正常续写 |

新 kernel 与 C8/FIA 一致，只能验证实现对齐，不代表 INT8 对原模型无损。
1.7B 当前量化配置不具备可部署质量；另外三个模型的单个固定样本也不足以
替代 NLL/任务集/自由生成质量评估。完整文本见
[generation_samples.json](results/models-20261113/generation_samples.json)。

## 复现与文件

服务器执行：

```bash
RUN_DIR=/root/zhang/pspkv-decode-models-$(date +%Y%m%d-%H%M%S)
nohup bash /root/zhang/vllm-ascend-pspkv-decode/benchmarks/run_pspkv_model_matrix.sh \
  4 "$RUN_DIR" > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
```

脚本会在最后输出上述表格，生成 `comparison.md/csv/json` 和
`generation_samples.json`，各模型各精度的 `models.json` 包含每轮时间与 token。
传入已有结果目录会跳过已经完成的模型/精度，适合断线后继续。
查看日志：`tail -f "$RUN_DIR.launch.log"`。

本轮结果目录为 `/root/zhang/pspkv-decode-models-20261113`。
缺少的 Qwen2.5-1.5B 从官方 ModelScope 模型仓库下载到
`/root/zhang/models/Qwen2.5-1.5B`，1.7B 使用已有 `/root/zhang/models/Qwen3-1.7B`。
另外两个使用原有 ModelScope cache 中的基础版 checkpoint。

经用户授权，停止了会反复重建占卡容器的 phase3 控制/守护进程及相关容器；
测试脚本本身遇到占用仍然退出，不自动终止其他任务。
未修改旧 TTFT/CP 入口，也未修改模型权重或默认安装的插件。

新增测量脚本是 `bench_pspkv_models.py`，汇总脚本是
`summarize_pspkv_models.py`。5 个 CPU 测试验证汇总会拒绝 prompt 不匹配、
输出工作量不一致、阶段时间无法加总、没有自制 kernel 调用证据等情况。

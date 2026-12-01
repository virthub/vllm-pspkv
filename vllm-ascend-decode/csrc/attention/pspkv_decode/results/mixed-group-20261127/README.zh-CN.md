# 两页成组完整 attention 的实验数据

- `main/`：NPU3主验证、两页定向验证、算子矩阵、四类场景的五路完整模型、成组消融、逆序复测和设备profiling。
- `quality/`：NPU4独立进行的4K输入、192输出的原生/旧INT8/新INT8算术与检索回归；不与NPU3拼接性能。
- `experiment.json`：模型、固定参数、库哈希、卡号、计时范围和局限。
- `cpu-checks.json`：48项CPU检查记录。
- `before.tar.gz`：本轮开始时被修改文件的版本。
- `r1-error-headers.tar.gz`：早期L0B冲突版本的三个新header；结合R3其余文件可恢复当时C++源码。
- `r3-source.tar.gz`：通过验证和主性能测量的修改源码快照。
- `changes.patch`：本轮代码变化，不包含更早的未提交改动。
- `reproduce.sh`：在空闲卡、新结果目录重新编译、验证和输出四类场景的模型对照表。
- `analyze.py`：核验源码、库哈希、真实并发、精度门限与INT8实际执行，重建CSV/Markdown。

最终数据已同步并复算。`main/model-summary.csv`包含20个主对照与4个成组串行消融；
`main/COMPARISON.md`只显示五路主对照，避免将串行消融误配到旧版FP16。
另有4路逆序结果、6路质量回归及12组设备采样。
结论见[完整报告](../../MIXED_GROUP_REPORT_20261127.zh-CN.md)。

在仓库根目录复算：

```bash
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/mixed-group-20261127/analyze.py
```

profiler完整trace留在服务器隔离目录；这里只同步可复算的`kernel_details.csv`。
计时包含本kernel内的Q/P编码、softmax、UB打包、GM传输和同步；完整请求计时不含模型加载、tokenize或HTTP。
128K仅为attention-only，完整模型长输入本轮为32K、输出32token。
原生FP16对照使用原生ACL Graph。短场景和负结果一并保留，不跨卡、跨配置取最好值。
M行打包没有减少物理MAC；新增workspace每层多4MiB。未声称分配器容量翻倍或达到原生长输入速度。

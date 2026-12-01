# V scale 传输消融原始数据

- `experiment.json`：模型、卡号、库哈希、门限、split 与计时范围。
- `validation/`：NPU3 冷直读版本的主验证、48 项定向验证、算子矩阵及阶段计时。
- `model/`：NPU3 五路完整模型四类场景、4K/192 回归检查及无阶段插桩 profiling。
- `warm-validation/results/`：NPU4 预取版本的主验证、96 项定向验证、三路算子消融。
- `warm-model/`：NPU4 两种长输入场景，含逆序复测；不与 NPU3 拼接取最好值。
- `snapshots/`：修改前、冷直读及预取版源码快照与 SHA256。冷直读实测不能用后来预取版源码哈希替代。
- `scripts/`：本轮原始控制脚本，含隔离目录和设备号；复现请用下面的通用入口。
- `changes.patch`：相对本轮开始时源码的代码变更；不包含更早的未提交改动。
- `cpu-checks.json`：47 项 CPU 检查及静态检查记录。
- `reproduce.sh`：在空闲卡、新结果目录重新编译、验证和运行五路模型对照。
- `analyze.py`：校验两个源码版本和库哈希、固定参数、真实并发、实际 INT8 路径，重建 CSV/Markdown。

在仓库根目录执行：

```bash
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/mixed-vscale-20261127/analyze.py
```

完整 profiler 原始 trace 保留在服务器本轮隔离目录；这里只同步用于复算的
`kernel_details.csv`。阶段诊断另有额外 barrier，不能作为正式性能计时，
也不能将三个并行 actor 的百分比相加。

性能 JSON 保留每轮数据和 token；负结果未丢弃。算子数据的 128K 是
attention-only，完整模型本轮的长输入为 32K，输出为 32 token。
prefill/TTFT 的小幅波动不是本轮 decode 改动的性能收益。

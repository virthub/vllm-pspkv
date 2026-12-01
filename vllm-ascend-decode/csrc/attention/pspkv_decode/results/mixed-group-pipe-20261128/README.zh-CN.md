# 两页 attention 控制传输和批量编码的数据

本轮旧基线为归档`group2`库`d88f1e5b…`，最终候选为`group2_direct_batch`。
模型权重、原生prefill、direct writer及精度门限保持原配置。

全部验证和模型对照已完成。主矩阵的小幅total改善未稳定复现，建议维持原有`group2`；
`group2_direct_batch`保留为实验选项。完整结论见[实测报告](../../MIXED_GROUP_PIPE_REPORT_20261128.zh-CN.md)。

- `main/`保存NPU3算子筛选、正确性验证、五路完整模型、逆序复测及设备采样。
- `quality/`保存NPU4的4K算术、32K检索提示回归，输出192token，各2轮。
- `experiment.json`记录固定参数、库哈希、所选版本与计时范围。
- `source-final.tar.gz`和`source-sha256.json`保存最终受测源码及完整依赖闭包。
- `baseline-source-d88f.tar.gz`保存旧库源码闭包。
- `scripts/`保存实际控制器；失败尝试、库哈希及原始输出按版本保留。
- `reproduce.sh`在空闲卡、新目录重编译并重复验证与20个主模型配置。
- `analyze.py`核验源码、库、并发、实际INT8执行及输出，重算CSV和汇总JSON。
- `HANDOFF_STATUS.json`记录完成状态、验证数量及最终结论；`DELIVERY_SHA256SUMS.txt`校验最终交付文件。

在仓库根目录、已有uv环境中复算：

```bash
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/mixed-group-pipe-20261128/analyze.py
```

主模型性能同卡串行比较，质量卡不参与性能拼接。128K仅为attention-only。
阶段中位数独立计算，不能精确相加。算子收益不直接外推为完整请求收益。
固定提示回归与设备误差检查不代替完整语料PPL或通用任务评估。

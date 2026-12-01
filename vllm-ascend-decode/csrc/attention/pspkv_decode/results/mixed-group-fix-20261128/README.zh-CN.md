# 合并写回实验的数据与复现

以归档group2动态库`d88f1e5b…`为旧基线，最终算子候选为`group2_direct_exchange`。
模型权重、native prefill、direct writer、KV表示和误差门限保持原配置。
完整结论见[实测报告](../../MIXED_GROUP_FIX_REPORT_20261128.zh-CN.md)。

全部实验已完成。32K完整模型的decode改善约5%–8%，total改善约1%–2%，
主矩阵与逆序均复现；长输入仍慢于原生FP16。建议已测长输入使用新preset，
短输入保留group2；全局默认不变。三类回归中新旧INT8的token及所记录NLL完全相同，
自然文本与原生仍有既有续写差异。

- `main/`保存NPU3的算子筛选、最终验证、20个模型配置、4个逆序配置及设备采样。
- `quality/`保存NPU4自然文本4K、算术4K、检索32K，每路2轮、192输出及生成token NLL。
- `experiment.json`记录固定条件、真实库哈希、所选版本和准入门限。
- `source-final.tar.gz`、`source-sha256.json`保存37个最终受测文件及依赖闭包。
- `before-source.tar.gz`保存修改前源码；`baseline-source-d88f.tar.gz`保存旧库源码。
- `attempts/`保留各版源码，失败库保留在服务器的独立assets目录。
- `scripts/`保存实际控制器；`reproduce.sh`要求空闲卡、新目录和匹配SHA的旧库。
- `analyze.py`核验来源、实际INT8执行、同卡控制、输出与概率回归，重算CSV和汇总。
- `render_report.py`从汇总与CSV生成报告，不混用不同测量组。
- `short-audit/`保存B1/512异常后的独立5轮逆序，原主矩阵样本全部保留。
- `HANDOFF_STATUS.json`、`final-resource-receipt.txt`记录最终状态和资源释放；`DELIVERY_SHA256SUMS.txt`校验交付文件。

在仓库根目录、已有uv环境下复算：

```bash
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/mixed-group-fix-20261128/analyze.py
.venv/bin/python vllm-ascend-decode/csrc/attention/pspkv_decode/results/mixed-group-fix-20261128/render_report.py
```

算子收益不直接外推到完整模型。质量任务结束后才启动正式性能矩阵；
性能请求不启用logprobs。生成概率回归基于相同生成token的191个后续位置，
不能代替完整语料PPL或通用任务评估。全局默认配置未切换。

# 本轮可复核结果

本轮从 `group4_command` 对照独立 INT8 缓冲、V loader 与 QK exchange，
固定 B1/32K split=5、B8/32K split=8，没有扫描 split 或放宽精度预算。
实测结论见 [完整报告](../../MIXED_RING_REPORT_20261129.zh-CN.md)。

- `main/summary.json`：完整模型主矩阵、逆序、生成回归及 eager profiler。
- `diagnostics/selection.json`：筛选、正序和逆序算子审计及选择依据。
- `diagnostics/ablations.json`：各轮结果分开保存，包含未胜出的组合。
- `diagnostics/validation-summary.json`：数值、Graph 重放、边界与 CPU INT32 primitive 对照。
- `quality/`：三类任务、三个版本各两轮、192 输出与逐 token NLL；仅证明本轮保持旧版行为。
- `source-final.tar.gz`、`source-sha256.json`：44 文件最终源码及哈希。
- `changes.patch`、`changed-sources.json`：相对本轮开始前源码的完整差异。
- `source-archives/`：旧版 42 文件、各轮及 primitive 诊断快照，含失败的 GQA=1 exchange 实验。
- `diagnostics/source-archive-verification.json`：七份快照与各自 manifest 的校验结果。
- `scripts/`：运行控制与独立证据分析脚本；`inputs/sonnet.txt` 保存自然文本输入。

新 QK strided export 仅用于 GQA=2；GQA=1 使用原写回方式。
没有将失败的实验计为验证通过。所有交付文件由 `SHA256SUMS` 校验。

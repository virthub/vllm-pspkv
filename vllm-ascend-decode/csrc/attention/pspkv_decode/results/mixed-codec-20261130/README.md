# 2026-11-30 mixed decode 结果

最终选项：`group4_fixed2_vscale_batch_unity=61619549433759`。
旧基线：`group4_exchange_banks_events_value=46898278303`，独立旧库 `c34a57b4…`。
新库：`assets/libpspkv-mixed-cube.so`，SHA256 `dac4dda1e7e14f099cde355a43e5a12ac37376a0586f00f7f54482a3e14f1746`。

完整模型 decode 耗时减少约 1.1%–3.0%，total 减少约 0.08%–0.62%；
仍慢于原生 FP16。所有百分比为耗时减少，完整请求数据不包含跨机器 KV 迁移。
本轮 worker 已退出。全局默认未改。

- `final2-model-6/results/`：最终完整模型主顺序及逆序，三轮、32 输出，无 logprobs。
- `final2-quality-4/results/`：最终 greedy 与固定上下文 NLL。每个提示两轮、192 输出。
- `analysis/summary-final.json`：上述数据与 chunk 实验的可审计汇总。
- `analysis/selection-r4.json`：仅从保持运算顺序的选项中选择两种形状均正收益的配置。
- `analysis/profile-summary.json`：设备 profile；不同流水计数重叠，不能相加。
- `results/`：原始内核数据、NPU 验证、profile、状态、源码及二进制哈希检查。
- `sources/source-r4c-final.tar.gz`：最终 47 文件运行源码。R4c 仅补 CLI 与入口回归测试；C++ 与 R4 一致。
- `sources/source-r4-final.tar.gz`：最终二进制对应的 R4 源码；更早快照用于复现消融和失败。
- `sources/overlay-equalized-r1.tar.gz`：隔离的共享 Q reader 原型。初始化器不计时，没有 serving writer。
- `controllers/`：本轮执行、分析和采集脚本，保留原始运行路径。
- `feasibility/`：全 28 层真实 KV 的原始 per-token 与 equalization 可行性审计。
- `chunk-model-6/results/`、`chunk-quality-4/results/`：chunk 实测及未通过质量门限的记录。
- `final-model-6/results/`、`final-quality-4/results/`：首次最终任务的 CLI 拒绝记录，exit=2，优化模型未运行。
- `chunk-model/results/`：NPU3 被占用的预检失败，没有停止其他任务。
- `assets/libpspkv-codec-r2.so` 是未修复 Vector 对齐问题的失败原型，不能作为当前库使用。

最终 9,280 项矩阵检查、720 项精确旧版对照、48 组重放变更与 336 项前缀检查通过。
CPU 19 项测试、117 个 subtests 及改动 Python 文件 Ruff/格式检查通过。
新旧 greedy 输出的 1,152 token 和固定上下文的 1,152 target NLL 均相同。
固定上下文的计时禁止用于加速结论。两个已完成自然文本 teacher 控制复用原 JSON，
哈希保存在 `reused-quality-controls.sha256`；性能配置全部重新执行。

较快的 chunk 原型仍未通过预设的 0.02 最差单 token NLL 增量门限。
运行 exit=0 不等同于质量准入通过，应查看分析中的门限结果。
完整报告及实现说明副本在 `docs/`，原始源码目录中亦有对应文档。
`delivery-sha256.json` 校验本目录所有其他文件。

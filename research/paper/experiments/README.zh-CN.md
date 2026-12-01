# PSP-KV 论文实验交接包

本轮完成的是初稿审阅、概念图和实验方案，未启动模型或前人baseline的推理实验。
两端只做了只读资源/目录查询；查询时空闲不代表后续运行时空闲。

| 入口 | 用途 |
| --- | --- |
| [完整实验清单](EXPERIMENT_PLAN.zh-CN.md) | 25组E00–E24、baseline、指标、图表和交付文件 |
| [dsh提示词](DSH_PROMPT.zh-CN.md) | 直接交给执行实验的agent；先G0/G1，不自动铺开全矩阵 |
| [初稿审阅](DRAFT_REVIEW.zh-CN.md) | 机制缺口、逻辑错误、统计与新颖性风险 |
| [任务矩阵](experiment_matrix.csv) | 机器可读优先级、依赖、产物索引，所有任务仍为PLANNED |
| [manifest模板](manifest.template.json) | 每次新运行的源码/设备/模型/策略/输入及artifact记录 |

已有概念图：[系统架构](../latex/figures/system_architecture.svg)、
[页生命周期](../latex/figures/page_lifecycle.svg)；同名PDF供论文排版，PNG供预览。
已更新的论文：[main.pdf](../latex/main.pdf)。

重要前置条件：GPU实际是bupt-gpu2上的RTX 5090 D v2、约24GiB；
Ascend可用卡需重新确认。新混合reader的online reclaim与continuous batching不能凭文稿当作已实现。
旧A100/L40/4090数据不进入新实验或论文。

# PSP-KV LaTeX 初稿说明

版本：2026-11-14。这是排版稿，不是投稿稿。英文骨架见 [../draft.md](../draft.md)，
中文框架见 [../OSDI_OUTLINE.zh-CN.md](../OSDI_OUTLINE.zh-CN.md)，
证据规则见 [../EVIDENCE_POLICY.zh-CN.md](../EVIDENCE_POLICY.zh-CN.md)。

## 文件

| 文件 | 作用 |
| --- | --- |
| `main.tex` | 全文单文件：摘要、9 节正文、内联参考文献（21 条）、内部附录 A |
| `Makefile` | `make` 两遍 pdflatex；参考文献内联，不需要 bibtex |
| `README.zh-CN.md` | 本文件 |

## 编译

```bash
cd research/paper/latex
./build.sh      # 生成 main.pdf（两遍 pdflatex；本机没有 make）
make            # 等价，装了 make 的机器可用
```

- 官方模板：把 USENIX 的 `usenix-2020-09.sty` 放到本目录，模板自动启用
  （`main.tex` 里用 `\IfFileExists` 判断）；没有该文件时退回
  `geometry + times` 近似版式，能编译、能估字数，但**页数与正式模板不完全一致**。
- Overleaf：上传 `main.tex`，编译器选 pdfLaTeX；若要正式版式，再上传
  `usenix-2020-09.sty`。
- 本机已装 TinyTeX（`~/TinyTeX`，TeX Live 2026），`make` 可直接出 PDF；
  Makefile 里已经把它的 bin 目录前置到 PATH，不需要改 shell 配置。
  若换机器重装：`curl -sL https://yihui.org/tinytex/install-bin-unix.sh | sh`，
  再 `tlmgr install courier`（Courier 度缺失会导致 `\texttt` 报 `pcrr7t` 找不到）。
- 当前加入两张概念图后的编译结果：11 页（含内部附录 1 页、参考文献 2 页），无 overfull box 警告。

## 标记约定（不要随手删）

| 标记 | 含义 | 规则 |
| --- | --- | --- |
| `\tbd{...}`（红） | 数字或事实待补 | 只能替换为证据台账里的实测值，且必须带源码 commit、配置、设备、模型、数据集、计时边界 |
| `\pending{...}`（红） | 设计已写、实现未完成 | 在实现并端到端验证前，不许改写成陈述句 |
| `\needev{...}`（蓝） | 该句需要实验支撑 | 对应第 6 节的 RQ；删除前必须在 Table 2 指明是哪一行实验settle了它 |
| `\phbox{...}`（灰框） | 图占位 | 图上不要先画预测值；caption 已写明该图要回答什么 |

当前标记计数（不含注释）：`\tbd` 15 处、`\pending` 5 处、`\needev` 13 处；
两张概念图已替换，另有 2 处占位（动机图和选择算法）。
这些标记就是待办清单，清零之前不应视为可投稿状态。

## 章节与依据

| 章节 | 写作时依据 |
| --- | --- |
| 1 Introduction | 三条贡献改为**可证伪断言**，每条配 RQ；"What we do not claim" 明确让出已有工作 |
| 2 Background | 四个量（payload / allocated span / metadata / workspace）区分；三个交互（统计未定、字节≠容量、格式与执行不对齐） |
| 3 Overview | 组件职责与所有权；action 元组不含格式名；I1–I6 不变量 |
| 4 Policy | Eq.(1)–(3) 的 f；候选梯形与选择规则；K/V 三个层次；生命周期；容量回收；失败语义 |
| 5 Attention | 统一 tile 语义；Ascend Vector；CUDA 整数/FP8 分支；vLLM 集成现状；四项目标代价模型 |
| 6 Evaluation | 平台表（全 TBD）、预注册断言表、RQ1–RQ7、有效性威胁 |
| 7 Related Work | PagedAttention / KIVI / KVQuant / QAQ / MiKV / ZipCache / VATP / KVTuner / Kitty / Minima-KV / QServe / InnerQ / SageAttention / HqeKV / MixKVQ / RateQuant / KVarN / HiFloat / TurboQuant |
| 8 Discussion | 明确写出"什么情况我们就是错的" |
| 附录 A | 内部实现状态表；**投稿前删除**（`\onecolumn` 之后整段） |

## 下一步优先级

1. **P0 在线容量回收**（§4.5）。这是全文的承重墙：当前 Ascend 新混合路径仍按
   FP16 跨度预留，实测 payload 降 43.28% 但 arena 仍预留 528,482,304 B。
   这条不通，第 1 条贡献与摘要里的 "more requests" 都不成立。
2. **P0 同 kernel 对照**。已有实测：完整页 INT8 相对同 kernel FP16 是 −0.42%，
   自适应是 −4.55%，也就是**量化本身目前没有正收益**。必须先在某个区间找到
   正的净收益（固定显存预算下的并发、8K/32K 长上下文、真实回收后的容量），
   否则论文会被判为"工程量拼接、收益未证"。
3. **P0 f 的消融**（RQ2）。固定 INT8 / 同压缩率随机回退 / K-only / V-only /
   mean / max 至少六个对照，证明 f 值得算。
4. **P0 GPU 实测**。5090 上重跑，并核实实际 dispatch：卡支持 ≠ codec 存在 ≠
   kernel 用到 ≠ 端到端有收益。
5. **P1 质量协议**。先定可接受损失，再跑；报告配对差值区间；非显著不等于等价。

## 提交前 checklist

- [ ] 删除附录 A 与 `\onecolumn` 及其后的状态表
- [ ] 所有 `\tbd` / `\pending` / `\needev` 清零（或改写成限制说明）
- [ ] 图 1–8 换成真实图，caption 与正文数字一致
- [ ] 参考文献：当前有 12 条作者记为 `TBD authors`，必须补全并核对 arXiv 编号
- [ ] 作者块：现在写的是 `Anonymous Submission`，按当届双盲要求确认
- [ ] 页数：正文 ≤ 12 页（OSDI '27 按当前公开格式，投稿前再核对官方规则）
- [ ] 每张结果表都能追溯到证据台账（commit + 配置 + 原始日志）

## 已知的写作风险

1. **标题的 "across GPUs and NPUs" 容易被读成工程量**。备选强化版：
   `Every Byte Accounted: Page-Level Precision Management for KV Caches`
   或保留现标题但把跨平台降级为第 5–6 节的论点，不放进贡献主句。
2. **f 是重建误差，不是语义重要性**。正文已写成 proxy constraint 并给出失败
   判据（§8 "What would make us wrong"），不要在别处写成"重要度"。
3. **Minima-KV 与 Kitty 最危险**。混合格式页 + 直接异构 decode 已有先例，正文
   已明确不宣称首创直接读取混合页；审稿人若拿这两篇压，回应只能落在
   "决策时机 + 发布协议 + 容量回收"这条线上。

## 本轮新增：概念图与实验任务包

- 图2：`figures/system_architecture.pdf`，系统接口、两端reader和待完成的serving扩展。
- 图4：`figures/page_lifecycle.pdf`，Ascend尾页、完整页决策与FP16回退。
- 同名SVG可编辑，PNG用于预览，论文直接包含矢量PDF。
- 生成脚本：`figures/draw_concepts.py`，使用ReportLab和PyMuPDF，无需TikZ或AI绘图服务。
  从仓库根目录运行 `.venv/bin/python research/paper/latex/figures/draw_concepts.py`，
  然后 `bash research/paper/latex/build.sh`。
- 实线表示已有原型，虚线表示待实现设计或目标设备验证；图不宣称在线reclaim、epoch/COW已完成。
- 完整实验清单：[EXPERIMENT_PLAN.zh-CN.md](../experiments/EXPERIMENT_PLAN.zh-CN.md)。
- 可交给执行agent的提示词：[DSH_PROMPT.zh-CN.md](../experiments/DSH_PROMPT.zh-CN.md)。
- 初稿逻辑与证据问题：[DRAFT_REVIEW.zh-CN.md](../experiments/DRAFT_REVIEW.zh-CN.md)。
- 机器可读任务索引：[experiment_matrix.csv](../experiments/experiment_matrix.csv)。
- 原始TeX/PDF保留为 `main.before-figures.tex` / `main.before-figures.pdf`，未改模型算子或旧测试。

GPU预检发现bupt-gpu2实际为RTX 5090 D v2、24455 MiB；
后续正式实验须据实填写平台表，不按32GB普通5090估算容量。

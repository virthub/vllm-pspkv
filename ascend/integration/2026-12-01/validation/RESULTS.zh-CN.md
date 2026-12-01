# 合并验证结果

## 通过

| 范围 | 结果 |
| --- | --- |
| `tests/standalone`，计时、CP、批量汇总和 INT8 协议 | 45 项通过 |
| 自制 decode/混合精度/Graph 生命周期 CPU 检查 | 33 项通过 |
| benchmark 有效性、质量门限与报告回归 | 28 项通过 |
| Ascend 编解码、arena、策略、页预算和 Virthub 映射 | 92 项通过，1 项外部绑定测试未运行 |
| 总计 | **198 项通过** |
| 合并核心文件与新 legacy oracle 的 Ruff | 通过 |
| 根 README、Ascend 入口与合并说明的 Markdown 检查 | 通过 |
| 当前源码 Python AST 与 shell 语法 | 通过；上游有少量无效转义 SyntaxWarning |
| 原工作目录来源哈希核对 | 复制的文件均未在原目录被改写 |
| develop KV spec 定义保留 | 原有定义全部保留，Ascend 使用独立命名 |

可用父目录的 `validate_cpu.sh` 重跑上述 198 项测试。需要 uv 管理的 Python
环境以及 torch、pytest、vLLM 配置模块所需的 CPU 依赖。此脚本不运行 NPU。
`--noconftest` 用于隔离整仓硬件 fixture，不替换被测的生产代码。

## 不能宣称全量 CI 或硬件验收已通过

实际运行了根目录 pre-commit 和两套插件的 `bash format.sh ci`。全量检查未通过，
日志随本目录保存；不能将上述 198 项解释为完整 vLLM/插件 CI 通过。

- develop 的 NVIDIA `test_psp_kv_correctness.py` 和
  `test_psp_kv_mixed_precision.py` 仍从新版 `psp_kv_reference.py` 导入
  `pack_kv_cache` / `dequantize_kv`，但该新版参考模块已经没有这两个函数。
  本次保留上游文件，未用 Ascend 旧布局的 packer 冒充新版 CUDA packer。
- 新 NVIDIA 后端 CPU 测试的收集还需要当前环境缺少的 `xgrammar` 等完整框架
  依赖。Virthub connector contract 测试依赖未随仓库提供的
  `tools/virthub/bindings/python`，因此在 198 项集合中显式排除该 1 项。
- 根目录完整检查报告既有的类型检查、拼写/布局缩写、上游测试格式和
  `torch.cuda` 检查失败。旧 Ascend adapter 的类型检查也暴露了 0.34.0 接口差异；
  这不是已完成的 Ascend 运行时升级。
- 插件完整检查报告历史脚本风格、标准布局缩写、源码检查规则等失败。
  格式化产生的 6 个自定义 Python 文件改动已检查后保留；历史结果快照不改写。
  临时检查副本固定 Node 24.22.1，避免 nodeenv 解析最新 alpha 版本失败。
- 根目录依赖重新锁定 hook `pip-compile` 被显式跳过：本次保留 develop 的
  依赖文件，不进行 CUDA/ROCm/XPU/CPU 六套依赖升级或重新解析。

完整检查失败项已实际运行并保留日志。为保存上游原文及旧 ABI，合并提交时显式
跳过 `ruff-check`、`ruff-format`、`typos`、`mypy`、`check-torch-cuda-call` 和
`pip-compile`；这不代表它们已通过。合并新增/修改的核心文件另行通过定向 Ruff。
`git diff --cached --check` 也报告合入文件中的既有 whitespace 问题；本次不批量
清理上游及历史来源文件。

合并提交保留这些已知限制，不把完整检查标为通过，也不修改远程 develop。
未在 GPU/NPU 编译算子或进行模型测试。11 月 30 日 wait trace 的 NPU 验证仍待完成。

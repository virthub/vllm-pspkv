# develop → ascend 合并记录（2026-12-01）

本次将 GitHub `virthub/vllm-pspkv` 的最新 `develop` 合入 `ascend`，并保存本地
尚未提交的 Ascend 开发成果。只向远程 `ascend` 推送，不修改远程 `develop`。

## 来源与版本边界

| 来源 | 固定提交 | 用途 |
| --- | --- | --- |
| 合并前远程 ascend | `14c2fce04375fa18ed1ca4fdf5b2c460ed2324a6` | 保留原有 Ascend 提交历史 |
| 本地 Ascend 完整检查点 | `8301233` | 保存截至 11 月 30 日的源码、脚本、报告与关键数据 |
| 合入的远程 develop | `c121aa0cdf4d84383ba29336bc9a9fcdc953fd77` | 最新 NVIDIA PSP-KV 与 vLLM 0.34.0 |
| 两套 Ascend 插件的共同上游基础 | `e8ae04b5c29f0d69b9dd729cbe838215e451045e` | 插件来源；不代表本地自制算子已在该上游版本验收 |

**源码合并与运行环境升级是两件事。** develop 已从 vLLM 0.20.2 升级到
0.34.0，并引入 MRV2、按层/组精度表、INT8/INT4 Tensor Core 和缓存传输接口。
已有 Ascend 模型测试仍使用报告固定的 `vllm-ascend:v0.20.2rc1` 镜像及覆盖文件。
本次没有把已有 NPU 性能结论标记为 vLLM 0.34.0 的运行结果。

若要复现旧版 Ascend 实验，在独立工作目录使用上述检查点，保留各报告中的镜像、
模型和自制动态库构建参数。不要将合并后的整个根目录直接覆盖到旧镜像中：

```bash
git fetch origin ascend
git worktree add --detach ../vllm-pspkv-ascend-v020 8301233
```

`ascend/compat/vllm-0.20.2/` 另外保存了合并前的三个核心文件，便于核对旧版
接口。这些文件是兼容性参考资料，不能单独替换 0.34.0 的核心模块。

## 冲突如何处理

1. 保留 develop 的 NVIDIA 后端、CUDA 算子、按层/组精度表和新版框架接口。
2. develop 的 `PSPKVAttentionSpec`、`PSPKVSlidingWindowSpec` 及
   `_psp_kv_avg_bytes(dtype)` 保持原有含义。Ascend 旧的独立 K/V 字节预算使用
   `PSPKVAscendAttentionSpec`、`_psp_kv_ascend_avg_bytes(stream)`，避免同名覆盖。
   Ascend FP4 spec 同样保留，通过新版 registry 注册，不恢复旧的 manager 字典。
   两种 Ascend spec 补齐新版 `unpadded_page_size_bytes` 入口，并验证 padding/merge。
3. NVIDIA 的 `psp_kv_reference.py`、`test_psp_kv_correctness.py` 和
   `test_psp_kv_mixed_precision.py` 与 develop 一致。旧 Ascend oracle 与测试另存为
   `psp_kv_ascend_legacy_reference.py`、`test_psp_kv_ascend_legacy_*.py`。
   旧 ABI 的算子测试需要显式设置 `PSPKV_TEST_DEVICE=npu`；不调用新版 CUDA ABI。
4. Ascend 当前分析脚本引用独立的 legacy oracle；历史结果中的源码快照保持原样。
5. 保留最新 develop 的文档与检查工具版本。两套插件使用各自的检查配置，结果目录
   内的历史来源文件不会被根目录格式化工具改写。

## 本地最新 Ascend 成果的状态

- `vllm-ascend-decode/`：自制 Vector/Cube decode、混合 FP16/INT8、Graph
  workspace 和重放、prefill writer、多页成组与 M 行打包、各轮测试与质量门限。
- `vllm-ascend-pspkv/`：此前的 INT8 KV 接线与插件试验。
- `ascend/`：FP32/FP16 KV、长输出、多 batch、CP 与通信分析、INT8 和 PD 工具。
- `research/`：当前论文材料与实验工作记录。历史失败或撤回记录继续保留其原状态，
  本次提交不为这些实验重新背书。

截至本次合并，最近已完成硬件验收的候选见
[11 月 30 日 codec 报告](../../../vllm-ascend-decode/csrc/attention/pspkv_decode/MIXED_CODEC_REPORT_20261130.zh-CN.md)。
同日新增的
[等待计时诊断](../../../vllm-ascend-decode/csrc/attention/pspkv_decode/MIXED_WAIT_20261130.zh-CN.md)
只有本地 CPU 检查，尚未完成 CANN 编译、NPU 数值与性能验收，不属于已验证优化。

两套插件以普通源码目录保存，避免将尚未推送的嵌套仓库误记成 gitlink。
原始仓库、基础提交、修改文件和 Catlass 固定版本见
[来源清单](ascend-source-provenance.json)。构建整套插件若需要 Catlass，请按各自
`SNAPSHOT.zh-CN.md` 恢复该依赖；自制 attention 的独立构建入口仍见算子 README。

## 上传与保留范围

[工作区来源清单](workspace-manifest.json) 记录复制前的文件 SHA256，属于来源记录，
不是合并后每个文件的哈希；冲突修正会改变部分当前文件。
[排除清单](excluded-artifacts.json) 记录未上传的大型 profiler 时间线、数据库、
模型/编译二进制及大型原始日志。原始工作目录和服务器上的文件没有被删除。

本地 `.tmp_*`、私有连接配置、虚拟环境和嵌套 `.git` 没有上传。小型测试数据、
验证 JSON、表格与日志仍随报告保留；动态库使用报告中的工具链和 SHA256 复现。

## 本次验证

验证命令与结果保存在本目录 `validation/`。包括独立 CPU 测试、Ascend 协议与
Graph 生命周期测试、报告有效性检查、Ascend CPU 数值与页预算测试、合并核心
文件的 Ruff 检查，以及 develop 定义与参考测试的保留检查。共 198 项通过，
完整 CI 的未通过项与外部依赖限制见 [验证结果](validation/RESULTS.zh-CN.md)。

本次未在 NVIDIA/NPU 上重新编译或进行模型性能测试。华为服务器 SSH 内网链路
仍超时；这不影响 Git 合并，但限制了本次对运行兼容性和性能的验证范围。

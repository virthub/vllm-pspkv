# 环境与复现

原始实验目录：华为服务器 `/root/zhang/pspkv-quant-20261028`。卡为物理 NPU 4，容器逻辑 NPU 0；没有重置其他卡。模型 Qwen2.5-7B base、BF16 权重、TP=1。源码基线为 ascend 的 `14c2fce04375fa18ed1ca4fdf5b2c460ed2324a6` 加前几轮尚未提交的实验改动，不能只 checkout 这个提交就视为同一源码。

镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，digest `a926b560b81785a9f820f975748a39807f0b1753675ab40ec30cb4ae3dabb71e`。CANN 9.0.0、torch/torch_npu 2.10.0、ARM64、dav-2201。使用 uv 管理的 `/workspace/pspkv-native-build/.venv/bin/python`，先 source `/usr/local/Ascend/ascend-toolkit/set_env.sh`。

## 版本与构建

服务器冻结目录与库的对应关系：

| 冻结源码 | 作用 | 动态库 |
| --- | --- | --- |
| `native-before` | 上一轮 Cast reader | 原 Native3 + softmax 目录的 Cube Cast |
| `native-gather16` | 只改 BF16 Gather reader | `libpspkv_cube_gather16.so` |
| `native-page32` | 新 scale 元数据，保留旧 reader，标定消融 | `libpspkv_cube-page32.so` |
| `native-page16` | 新 scale 元数据 + 新 reader | `libpspkv_native-page.so` / `libpspkv_cube-page16.so` |
| `native-tail` | 再加入三种窗口支持 | `libpspkv_native-tail.so` / `libpspkv_cube-tail.so` |
| `native-exact` | Native 增加保留原初始 scale 的选项 | `libpspkv_native-exact.so`，搭配 Cube Tail |

Native3 为 `/root/zhang/pspkv-load-20261028/libpspkv_native_v3.so`；旧 Cube 为 `/root/zhang/pspkv-softmax-20261028/libpspkv_cube_cast.so`。库 hash 见 manifest。最终整模型 reader-only 保持 Native3 不动；page16 使用 NativeExact + CubeTail。

在隔离构建容器中运行，分别构建两个 operator namespace，不能在同一 Python 进程加载不同版本同名库：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/workspace/pspkv-native-build/.venv/bin/python /quant/native-exact/build.py \
  --source pspkv_fp8.asc /quant/libpspkv_native-exact.so
/workspace/pspkv-native-build/.venv/bin/python /quant/native-tail/build.py \
  --source pspkv_cube.asc /quant/libpspkv_cube-tail.so
```

构建容器不挂 NPU。完整 Docker mount、overlay 和服务命令保留在 `raw/pilots/*.sh` 以及各次服务的 inspect JSON 中。它们含本次服务器绝对路径；迁移环境时需要替换这些路径，不能直接在其他机器执行。

## 检查与微基准

```bash
export PSPKV_ASCEND_NATIVE_LIB=/quant/libpspkv_native-exact.so
P=/workspace/pspkv-native-build/.venv/bin/python
$P /quant/check_quant_scales_npu.py --cube-library /quant/libpspkv_cube-tail.so \
  --output /quant/scales-power2.json
$P /quant/check_quant_scales_npu.py --exact-scale \
  --cube-library /quant/libpspkv_cube-tail.so --output /quant/scales-exact.json
$P /quant/check_exact_scales_npu.py --output /quant/exact-prefill.json
$P /quant/benchmark_quantization_npu.py --cube-library /quant/libpspkv_cube-tail.so \
  --scale-group 128 --cases 8192:32,131072:1 --output /quant/micro-page.json
$P /quant/benchmark_tail_copy_npu.py --output /quant/tail-copy.json
```

微基准：5 轮中位数、每轮 10 replay；prefill 每轮 3 replay。写入测量为固定位置、稳定 scale 的 graph，不包含每次都强制扩 scale 的最坏情况。只在另一次不计时调用中启用 kernel 阶段计数。区间存在重叠，不能相加当作硬件利用率。

tail-copy每次graph包含16次copy，20次replay/轮、5轮中位数，结果除以16。旧对照调用通用lossless writer，实际也是DataCopy；初版输出字段误名为old_scalar_ms，保留于tail-copy-initial-label.json，更正字段后重新采集tail-copy.json。没有把两次记录选最优合并。

## 整模型与质量

`raw/pilots/before.sh` 为原生 BF16 参考 + 原 FP8，`previews.sh` 为标定 pilot，`exact.sh` 为精确保留原初始标定的 pilot；`final.sh` 完成两个最终 FP8 profile。FP4 在修正 max model 后又因遗留停止容器重名而未启动，最终使用独立 RUN_TAG 的 `fp4-pilots-r2.sh`；失败启动日志均保留。所有 NPU 任务顺序执行。第一次原 FP8 性能受诊断 view 保留影响而 OOM，最终采用 `previews.sh` 里的独立新进程、audit=0 性能结果，质量数据不受该 OOM 影响。

- BF16/FP8：AOT mode3、FULL_DECODE_ONLY，batch capture `[1,2,4,8,16,32]`，max seq32，max model131072，显存比例0.85，关闭 prefix cache/chunked prefill；split4不变。
- 速度负载：8192输入/32提交并发/64输出；130944/1/64；8192/32/512。只测一波，是探索性对照，不提供多轮置信区间。
- BF16/原 FP8/最终两路 FP8：3/135/8192输入各3窗口、512 teacher-forced输出及512自由输出；每case511个decode分数，共4599，KL每case16个采样位置，共144。
- 标定pilot各输入只有window0，共1533个分数、48个KL；只能和原版的对应window0比较，不能用9窗口总PPL直接对比3窗口总PPL。
- FP4：单请求、mode0、max model16384，3-token输入各3窗口、1024输出，使用相同模式/consumer的lossless BF16单独记录参考。另分段检查超过512窗口后的分数。首次误用max model131072被后端保护拒绝启动，失败日志保留；没有绕过保护。
- 语料 hash：`1d2d3a76e32a64074d29214ea0d9ceae46f67eef552089b1b561a7393aef302d`。源：[Salesforce/WikiText](https://huggingface.co/datasets/Salesforce/wikitext)，使用既有的本地固定文本。
- audit=1 只用于标定pilot/原版诊断；正式计时 audit=0，移除 plan 并恢复原 logits 函数。没有将同步和文件 IO 算入性能。

仓库中的quality JSON以`.json.gz`无损压缩，保留逐token分数和自由输出；汇总脚本自动读取。全词表参考tensor仍在服务器control目录，未提交大型`.pt`。图可用装有matplotlib的uv虚拟环境执行`plot.py`重建。

本地汇总与 CPU 检查：

```bash
.venv/bin/python ascend/results/2026-10-28-quantization/summarize.py
.venv/bin/python -m pytest --confcutdir=tests/v1/attention \
  tests/v1/attention/test_psp_kv_ascend_batch.py \
  tests/v1/attention/test_psp_kv_ascend_strategy.py \
  tests/v1/attention/test_psp_kv_ascend_finite.py \
  tests/v1/attention/test_psp_kv_shared_metadata.py \
  tests/v1/attention/test_psp_kv_pipeline.py \
  tests/v1/attention/test_psp_kv_ascend_policy.py \
  tests/v1/attention/test_psp_kv_ascend_reference.py \
  tests/v1/attention/test_psp_kv_ascend_packed.py -q
```

源码未覆盖 `/root/zhang/vllm-pspkv`，没有在本轮自动提交或推送 GitHub。

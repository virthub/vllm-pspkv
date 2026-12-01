# 固定输入、长输出与多 batch 的复现

服务器原始目录为 `/root/zhang/pspkv-fp32-run-20261029`。仅使用物理 NPU4；运行前确认该卡空闲。模型和三份动态库沿用[此前实验](../2026-10-29-fp32-fp16/COMMANDS.zh-CN.md)，本轮未改动 native kernel。源码快照位于 `source/`，执行时的模型入口保存为 `raw/model-output-sweep.py`。

## 本轮脚本准备

`raw/` 保存每次运行实际执行的入口，`source/` 保存最终可继续开发的版本。长输出和最初 64K×2 使用 `raw/model-output-sweep.py`；内存分块调整后的运行使用 `raw/model-batch-memory.py`。最初 kernel 筛查使用 `raw/check-batch-sweep.py`，更细的参数筛查使用 `raw/check-fine-batch-sweep.py`。按原文件名复制到运行目录，并保留 `raw/text.txt` 内容不变。

以下命令使用已经构建并记录 hash 的 `libfp32vector-v8.so`、`libfp32cube-v4.so`、`libfp32writer.so`。如需重建，使用 `source/native/build.py` 和对应 `.asc`；Cube 必须指定 `--source pspkv_fp32_cube_pipe.asc --link-tiling`。在无 NPU 的构建容器内用 uv 管理的 `.venv/bin/python` 构建，写到新的动态库路径，再相应修改运行命令。不要覆盖正在被进程映射的 `.so`。

## 固定 128K 输入的长输出

```bash
RUN_ROOT=/root/zhang/pspkv-fp32-run-20261029
IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1

docker run --rm --name pspkv-f32-output-replay --shm-size=1g \
  --volumes-from pspkv-cube-dev-20261027 \
  --device /dev/davinci4 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v "$RUN_ROOT:/run32" \
  -v /root/vllm-ascend-smoke-cache:/root/.cache \
  --entrypoint bash "$IMAGE" -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
P=/workspace/pspkv-native-build/.venv/bin/python
$P /run32/model-output-sweep.py \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507 \
  --library /run32/libfp32vector-v8.so \
  --cube-library /run32/libfp32cube-v4.so \
  --writer-library /run32/libfp32writer.so \
  --text /run32/text.txt \
  --modes fp32_cube,fp16_cube --reference-mode fp32_cube \
  --quantize-after-prefill --cases 131072:1 \
  --outputs 4096 --output-checkpoints 512,1024,2048,4096 \
  --rounds 2 --warmup-rounds 1 --warmup-tokens 8192 --splits 32 \
  --output /run32/replay-output-sweep.json
'
```

计时点是同一长生成的累计前缀，不是独立执行四次请求。两路都使用最长输出所需的缓存容量；固定长度生成忽略 EOS。检查点同步与少量日志输出对两路一致。完整请求时间计入一次性缓存转换；质量评分没有混入性能计时。

## 多 batch 筛查与整模型测试

复用上面的 Docker 设备和目录挂载。先单独执行以下命令做 kernel 筛查；与整模型阶段顺序运行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
P=/workspace/pspkv-native-build/.venv/bin/python
$P /run32/check-batch-sweep.py \
  --library /run32/libfp32cube-v4.so --backend cube \
  --benchmark --eager-benchmark \
  --benchmark-cases 65536:2,49152:3,32768:4,16384:8,8192:16,16384:4,8192:8 \
  --output /run32/replay-micro-batch.json
```

`raw/batch-model-command.sh` 保存最初计划的五条命令，实际在 48K×3 的 FP32 prefill 因 OOM 中止，仅 64K×2 得到完整正式结果。它是失败过程记录，不是推荐的后续运行配置。

后续 44K×3 使用 `raw/batch-44k-b3-o2048-command.sh`，三路共同指定 `--prefill-query-tile 128`、每请求输出 2048 token。将该文件复制到原运行目录后，启动同样的 Docker 容器执行：

```bash
docker run --rm --name pspkv-f32-batch-replay --shm-size=1g \
  --volumes-from pspkv-cube-dev-20261027 \
  --device /dev/davinci4 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v "$RUN_ROOT:/run32" \
  -v /root/vllm-ascend-smoke-cache:/root/.cache \
  --entrypoint bash "$IMAGE" /run32/batch-44k-b3-o2048-command.sh
```

原命令写入 `batch-*.json`；如要复现并保留原记录，请先将命令文件中的输出路径改为 `replay-batch-*.json`。正式完整结果的范围以报告和 `complete=true` 的 JSON 为准，不能把原计划中的未执行配置算作完成。每种精度每轮独立执行完整 prefill，4K 轻量预热使用正式缓存容量但不复用正式 prompt 的计算。

## 本地汇总

在项目的 uv 环境执行：

```bash
.venv/bin/python ascend/analyze_fp32_output_sweep.py \
  ascend/results/2026-10-30-fp32-output-batch/raw/output-sweep-128k.json \
  --output /tmp/fp32-output-summary.json

.venv/bin/python ascend/analyze_fp32_batch_experiment.py \
  ascend/results/2026-10-30-fp32-output-batch/raw/batch-64k-b2.json \
  ascend/results/2026-10-30-fp32-output-batch/raw/batch-44k-b3-o2048.json \
  --output /tmp/fp32-batch-summary.json
```

两种汇总入口均拒绝将未完成运行当成最终结果。多 batch 汇总分别按 decode、decode＋转换、完整请求选择更快的已测 FP32 控制，并保留逐轮原始时间、首个 token 分歧位置及重复 4-gram 指标。

报告图表由 `source/plot_results.py` 从汇总 JSON 和原始 micro JSON 生成，使用 Matplotlib 3.11.2。需要重画时，可在另一个 uv 虚拟环境中安装 Matplotlib，再使用该环境的 `.venv/bin/python` 执行此脚本；不需要修改模型环境。

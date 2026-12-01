# 复现 FP32 / FP16 KV 实验

原始服务器目录：`/root/zhang/pspkv-fp32-run-20261029`。只使用物理 NPU4；运行模型阶段需要该卡空闲。模型、容器镜像、uv 虚拟环境沿用本次服务器环境。所有 Python 命令经过 `.venv/bin/python`。

## 构建

在服务器运行。构建容器不挂载 NPU。

```bash
RUN_ROOT=/root/zhang/pspkv-fp32-run-20261029
IMAGE=quay.io/ascend/vllm-ascend:v0.20.2rc1

docker run --rm \
  --volumes-from pspkv-cube-dev-20261027 \
  -v "$RUN_ROOT:/run32" \
  --entrypoint bash "$IMAGE" -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
P=/workspace/pspkv-native-build/.venv/bin/python
$P /run32/ascend/native/build.py --source pspkv_fp32_vector.asc /run32/replay-vector.so
$P /run32/ascend/native/build.py --link-tiling --source pspkv_fp32_cube_pipe.asc /run32/replay-cube.so
$P /run32/ascend/native/build.py --source pspkv_fp32_writer.asc /run32/replay-writer.so
'
```

`source/` 保存最终源码；若当前 `ascend/` 后续已修改，应先将该快照复制到新的隔离目录，保持其中 `native/` 的相对布局，并准备相同的 `text.txt`。不要覆盖运行中进程映射的 `.so`。

## 数值检查、性能与质量

```bash
docker run --rm --name pspkv-fp32-replay --shm-size=1g \
  --volumes-from pspkv-cube-dev-20261027 \
  --device /dev/davinci4 --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v "$RUN_ROOT:/run32" \
  -v /root/vllm-ascend-smoke-cache:/root/.cache \
  --entrypoint bash "$IMAGE" -c '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
P=/workspace/pspkv-native-build/.venv/bin/python
$P /run32/ascend/check_fp32_prefill_npu.py --output /run32/replay-prefill.json
$P /run32/ascend/check_fp32_writer_npu.py --library /run32/replay-writer.so --output /run32/replay-writer.json
$P /run32/ascend/check_fp32_vector_npu.py --backend cube --library /run32/replay-cube.so --output /run32/replay-cube-check.json
$P /run32/ascend/check_fp32_vector_npu.py --backend cube --library /run32/replay-cube.so --benchmark --eager-benchmark --output /run32/replay-micro.json

COMMON=(
  /run32/ascend/fp32_model_experiment.py
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-4B-Instruct-2507
  --library /run32/replay-vector.so
  --cube-library /run32/replay-cube.so
  --writer-library /run32/replay-writer.so
  --text /run32/text.txt
  --modes fp32_cube,fp16_cube
  --reference-mode fp32_cube
  --quantize-after-prefill
)
$P "${COMMON[@]}" --cases 135:1 --outputs 32 --rounds 1 --warmup-rounds 1 --warmup-tokens 64 --output /run32/replay-smoke.json
$P "${COMMON[@]}" --cases 131072:1 --outputs 512 --rounds 2 --warmup-rounds 1 --warmup-tokens 8192 --splits 32 --output /run32/replay-128k.json
$P "${COMMON[@]}" --cases 3:1,135:1,8192:1 --outputs 128 --rounds 3 --quality --output /run32/replay-quality.json
$P "${COMMON[@]}" --task-suite /run32/task-suite.json --outputs 64 --rounds 1 --warmup-rounds 0 --output /run32/replay-tasks.json
'
```

`--cases` 格式为 `输入长度:静态batch`。长输入测试会执行完整 FP32 prefill，单次可能耗时数分钟。固定输出长度忽略 EOS；任务质量解析只读取首次 EOS 之前的回答。性能与带 NLL/KL 同步的质量运行严格区分。

模型计时在各阶段边界执行 NPU 同步；输入/输出/权重相同。预热轮记录在原始 JSON 中，汇总时排除。128K 运行使用同容量缓存的 8K 输入和 8-token 输出预热，覆盖共同的 prefill BMM 形状和 decode 路径；这些记录标记为 warmup 并排除。正式的每个配置仍独立计算全部 128K prefill，未复用一个已算好的 prompt 来冒充独立端到端计时。

## 汇总与静态检查

在本地 uv 环境运行，例如：

```bash
.venv/bin/python ascend/analyze_fp32_experiment.py \
  ascend/results/2026-10-29-fp32-fp16/raw/perf-cube-v4-128k.json \
  ascend/results/2026-10-29-fp32-fp16/raw/quality-cube-v4.json \
  --output /tmp/fp32-summary.json
```

本轮新 Python 入口已通过 pre-commit 和 `compileall`；核心 `.asc` 文件另外执行 `clang-format --dry-run --Werror`。NPU 数值测试见报告原始 JSON。动态库和模型不进入 Git；重建时请核对工具链及 manifest 中的源码 hash。

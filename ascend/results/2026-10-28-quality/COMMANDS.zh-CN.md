# 构建、复测与证据

## 环境和源码

服务器根目录 `/root/zhang/pspkv-quality-20261027`，仅使用物理 `/dev/davinci4`。
本轮 `Native9`、`Cube11` 为最终动态库；`manifest.json` 记录本地源码、结果以及远端库的 SHA256。
`source/` 为本轮修改源码快照，`source.patch` 为相对基线的已跟踪文件补丁，新文件同时包含在快照中。
完整可运行基底位于远端 `source-v1`，服务只读挂载，再叠加每轮冻结文件；原始 `/root/zhang/vllm-pspkv` 未覆盖。

工具镜像 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，venv `/workspace/pspkv-native-build/.venv/bin/python`，CANN 环境脚本 `/usr/local/Ascend/ascend-toolkit/set_env.sh`。
已有停止容器 `pspkv-cube-dev-20261027` 仅提供 volumes；构建容器不挂设备，不占 NPU。

```bash
# 华为服务器上执行；R仅是本任务目录变量。
R=/root/zhang/pspkv-quality-20261027
# 当前库对应的冻结源码分别在cube-v9与cube-v11。
docker run --rm --platform linux/arm64 \
  --volumes-from pspkv-cube-dev-20261027 -v "$R:/quality" \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  /workspace/pspkv-native-build/.venv/bin/python \
    /quality/cube-v11/ascend/native/build.py /quality/libpspkv_cube_v11-rebuilt.so \
    --source pspkv_cube.asc'
```

Native9 类似构建 `cube-v9/ascend/native/build.py`，使用 `--source pspkv_fp8.asc`。新建库名避免覆盖在用二进制。构建完成后，在确认物理4空闲时才运行 NPU 检查。不要重置卡、停止他人任务或同时启动多个本任务模型容器。

完整内核命令见 `raw/diagnostic/check-v11.sh`；其成功门槛为 `kernel_validation_complete`。其中 reference 为 NVIDIA develop 快照 `00b78e954225947fbd05281fc19bd9f22164f851` 的纯参考实现，只是格式/数学对照，没有在 NVIDIA 硬件实测。

## 最终整模型测试

完整实际执行脚本保留为 `raw/kernel-and-tail/final11.sh`。在服务器：

```bash
# 只在确认无前一轮测试进程后执行，避免竞争同一卡。
bash /root/zhang/pspkv-quality-20261027/final11.sh
```

公共参数：`DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1 BENCHMARK_PAIRS=6`，`QUALITY_WINDOWS=3 QUALITY_LENGTHS=3,135,1024,8192 QUALITY_SHORT_DECODE_TOKENS=512`。最终启动参数还保存在每个 `*-inspect.json`，模型/config/请求信息见对应日志和 JSON。

| Profile | 精度/参数 |
| --- | --- |
| FP8 | `STRATEGY_PRECISIONS=e4m3 FP4_CODEC=legacy SCALE_MODE=block FP4_RESIDUAL_TOKENS=0` |
| FP4 | `STRATEGY_PRECISIONS=fp4 FP4_CODEC=finite SCALE_MODE=channel FP4_RESIDUAL_TOKENS=128` |

源码开关对应 `PSPKV_KEY_CENTER`、`PSPKV_FP4_CODEC`、`PSPKV_SCALE_MODE`、`PSPKV_FP4_RESIDUAL_TOKENS`。不要只开一个开关后宣称复制了本报告完整profile。默认值仍是旧兼容行为。

BF16 由相同launcher独立启动；FP8前后测BF16，FP4后再测一次。客户请求随机次序、输出32 token，每个长度6次。最终脚本成功标记为 `whole_model_validation_complete`。

## 质量语料

实际源为 WikiText test 前600行，每批100行，按顺序拼接 `text`，不额外插入分隔符；UTF8字节hash见质量JSON。下载无需账号：

```bash
.venv/bin/python - <<'PY'
import json
import urllib.request
from pathlib import Path
rows = []
for offset in range(0, 600, 100):
    url = ('https://datasets-server.huggingface.co/rows?dataset=Salesforce%2Fwikitext'
           '&config=wikitext-2-raw-v1&split=test&offset=' + str(offset) + '&length=100')
    with urllib.request.urlopen(url) as response:
        data = json.load(response)
    rows.extend(item['row']['text'] for item in data['rows'])
Path('/tmp/pspkv-wikitext-test600.txt').write_text(''.join(rows))
PY
```

对新下载文件必须核对记录的 SHA256，不同数据版本不能直接比较。`evaluate_cache_quality.py` 保留每个窗口的 prompt/target token IDs，因此原始分数也可独立复算。质量hook测原始logits后再强制目标，不是将被强制token的logprob当真实NLL。

## 本地检查

```bash
.venv/bin/python -m pytest --confcutdir=tests/v1/attention \
  tests/v1/attention/test_psp_kv_ascend_strategy.py \
  tests/v1/attention/test_psp_kv_ascend_finite.py \
  tests/v1/attention/test_psp_kv_shared_metadata.py \
  tests/v1/attention/test_psp_kv_pipeline.py \
  tests/v1/attention/test_psp_kv_ascend_policy.py \
  tests/v1/attention/test_psp_kv_ascend_reference.py \
  tests/v1/attention/test_psp_kv_ascend_packed.py -q
# 68 passed；初次本地mypy发现两处新变量注解，已修复并复查。
.venv/bin/pre-commit run --files <本轮修改的源文件和文档>
```

完整日志在 `raw/pspkv-quality-*`。Ascend `.asc` 文件另显式执行 clang-format 检查；历史 `pspkv_fp8.asc` 不做整文件无关重排。

## 数据解释与复算

- `summary.json`：由原始JSON生成的聚合值，保留样本数、均值、标准差和95% t区间。
- `summarize.py`：复算质量公共127步、3-token的完整511步，以及6次请求均值；不把128/512步混在一起宣称同一个PPL。
- `raw/final11`：最终完整独立进程复测。
- `raw/previous-wiki`：前轮E4/E5与失败纯FP4消融。
- `raw/kernel-and-tail`：最终Cube/尾窗口验证，前轮tail128与可选AOT结果。
- `raw/diagnostic`：旧失败质量、中心化修复与早期channel FP4诊断。
- `raw/attention-*.json`：真实捕获的离线attention误差；大型原始 `.pt` 留在服务器，未入Git。

本目录证据对应固定版本、固定硬件和受限单请求形状；没有 NVIDIA GPU 计时、完整 LongBench、MMLU 或生产吞吐数据。

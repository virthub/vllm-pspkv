# 复现与结果口径

## 环境与目录

服务器：`/root/zhang/pspkv-load-20261028`，仅物理NPU4；原项目目录未覆盖。

| 项目 | 路径或版本 |
| --- | --- |
| 镜像 | `quay.io/ascend/vllm-ascend:v0.20.2rc1` |
| Python | `/workspace/pspkv-native-build/.venv/bin/python`，uv管理的既有venv |
| CANN | 9.0.0，先source `/usr/local/Ascend/ascend-toolkit/set_env.sh` |
| 新writer库 | 本实验目录的 `libpspkv_native_v3.so`，不是前轮同名库 |
| Cube库 | `/root/zhang/pspkv-quality-20261027/libpspkv_cube_v11.so` |
| 冻结Native源码 | `native-v3/ascend/native` |
| mode0主矩阵 | `serve-v1/results/enhanced` |
| AOT3补测 | `serve-aot-v1/results/enhanced` |
| 共享源码基底 | `source-v1`，只读挂载后叠加冻结文件 |

不要在有本任务模型运行时再启动NPU checker；不要重置卡或停止其他人的任务。CPU构建容器不挂设备，可以与测试并行。

## 构建与检查

```bash
R=/root/zhang/pspkv-load-20261028
docker run --rm --platform linux/arm64 \
  --volumes-from pspkv-cube-dev-20261027 -v "$R:/load" \
  --entrypoint bash quay.io/ascend/vllm-ascend:v0.20.2rc1 -c '
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  /workspace/pspkv-native-build/.venv/bin/python \
    /load/native-v3/ascend/native/build.py /load/libpspkv_native_rebuilt.so \
    --source pspkv_fp8.asc'
```

检查命令见 `raw/full-v2.sh` 与 `raw/regression.sh`：byte-exact writer通过后才启动整模型；测试结束后重跑旧NPU回归与writer。测试依赖已有stopped开发容器的volumes和设备/驱动挂载，复用volumes不会启动该开发容器。

本地：

```bash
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

## 整模型负载

实际执行顺序：`full-v3.sh`等待Native构建完成，调用`full-v2.sh`，先writer检查，再BF16-before → FP8 mode0 → BF16-after；`aot-v1.sh`等待前一脚本PID退出并核对成功标记，再跑FP8 AOT3。`regression.sh`等待AOT脚本退出后才占用NPU做回归。

共同设置：

```text
NPU_ID=4 STRATEGY_FORMAT=enhanced BATCH_MODE=1
MAX_NUM_SEQS=32 MAX_MODEL_LEN=131072 GPU_MEMORY_UTILIZATION=0.85
GRAPH_CAPTURE_SIZES=[1,2,4,8,16,32]
DECODE_PATH=cube ATTENTION_SPLITS=4 KEY_CENTER=1
STRATEGY_PRECISIONS=e4m3
```

日志中的`PSPKV_GRAPH_AB mode=3`表示pipeline的图重放模式，不是torch.compile模式；编译mode以docker inspect中的`--compilation-config`为准。

原生BF16不启用PSP-KV，使用mode3与相同maxseq/maxlen/memoryutil/graph shapes。FP8初轮mode0，补测设 `CANDIDATE_COMPILE_MODE=3`。

主矩阵：

```text
LOAD_CASES=8192:1,8192:4,8192:16,8192:32,32640:1,32640:4,32640:16,32640:32,65408:1,65408:2,130944:1,130944:2
LOAD_ROUNDS=1 LOAD_OUTPUT_TOKENS=64
```

AOT补测选其中6组：8K并发1/32、约32K并发1/32、约128K并发1/2。

BF16-after与AOT候选客户端另外补8K并发32、512输出。最终客户端提供 `--extra-decode-tokens 512`（默认）；设为0可重现首轮只跑64输出的行为。子集使用固定完整矩阵的case编号生成code，保证AOT与BF16相同负载的输入一致。客户端后来增加的512补测不改变主矩阵的64-token输入生成规则。

每个请求使用预先构造的token IDs，减少tokenizer的CPU成本；并发线程屏障后同时提交。返回SSE token IDs用于准确计数，API同时会返回首包prompt IDs，故TTFT包含该验证性响应开销。所有配置使用同样方式。

## 指标

- 整波输出吞吐：`并发×输出token / (最晚结束-最早提交)`，包含prefill与排队，不是纯decode速度。
- decode尾段：以最后一条请求首token到达为起点，累计后续SSE返回token，除以到最后token的时间。
- 尾段起点活跃请求数：起点后仍有token输出的请求数；不能无条件称为每步GPU batch。
- `peak_running_sampled`、waiting、preemptions来自每250ms抓取的vLLM metrics，峰值可能漏采。
- GPU利用率来自npu-smi卡级采样，每次查询后sleep1秒，实际间隔约1.7秒；分析decode时排除边界各1秒，样本少时不作强结论。
- 检索率：正确access code出现在输出前64字符；原始输出保留，不能代替长文本理解或推理任务准确率。
- 小规模teacher-forced质量检查：135/8192输入各1窗口，共254个decode分数；排除首步prefill预测。计时前恢复原始logits函数。

## 原始证据

`raw/operator`是20组单层扫描；80个FP8 split点。`raw/serve-v1`、`raw/serve-aot-v1`保留实际服务日志、docker inspect、客户端请求结果与质量数据。`integration.sh`在回归后运行整个适配器的CPU参考与图重放隔离检查。库与源码hash见manifest；`summary.json`及`summarize.py`用于复算，不应手工改表中数字。

本次是探索性负载试验，每组一波。前后BF16可检查漂移，但不足以产生正式SLO保证；不能把不同尾段活跃请求数的结果当成固定batch的严格微基准。

## 绘图

`decode-scaling.png`和PDF由`plot.py`从summary生成。绘图依赖单独列于`plot-requirements.txt`，无需改变项目venv；可用uv建立临时`.venv`后安装该清单，再用该`.venv/bin/python`运行plot.py。

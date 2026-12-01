# FP32 / FP16 KV：TTFT、长输出与固定输入的多 batch 测试

入口为 [run_fp32_ttft_benchmark.sh](run_fp32_ttft_benchmark.sh)，在华为服务器运行。核心逻辑为 [benchmark_fp32_ttft_npu.py](benchmark_fp32_ttft_npu.py)。这是与此前表格相同模型路径的 Transformers 进程内测试，不包含模型加载、HTTP、客户端排队或网络传输时间。

输入在计时前已分词并放到 NPU。因此这里是**模型执行级 TTFT**，不含分词及初始输入传输，不能直接作为 HTTP 服务的 TTFT。一个 batch 的 TTFT 指该批全部首 token 可返回的时间，完整推理时间指整批结束时间；表中输出长度均为每条请求的 token 数。

模型仍是 Qwen3-4B-Instruct-2507，加载为 FP32，QK、softmax、PV 均使用 FP32 并禁用 HF32。比较原生 FP32 KV 与 FP16 存储、FP32 计算的缓存路径。

## 默认测试矩阵

| 阶段 | 每条请求输入 | Batch | 每条请求最长输出 | 累计计时点 |
| --- | ---: | --- | ---: | --- |
| 短测 | 135 | 1 | 16 | 8、16 |
| 多 batch | 16384 | 1、2、4、8 | 1024 | 512、1024 |
| 长输出 | 131072 | 1 | 8192 | 512、1024、2048、4096、6144、8192 |

正式配置默认两轮，第二轮配置顺序相反，排除预热。先跑短测和多 batch，让终端较早出现对照表，再跑长输出。每种精度每轮独立重算完整输入。相同长度的输入使用同一份 token 串，每个 batch 内是该输入的相同副本；脚本对 token ID 计算 SHA256 并校验，防止输入变化。

多 batch 选择固定 16K 输入，是为了让两种精度在同一张卡上都能运行。128K×2 的 FP32 KV 加上 FP32 模型权重已超过此前设备容量，不能将它与能装入的量化配置冒充同 batch 速度对照。

同一条生成的多个输出计时点共享它的 prefill，缓存容量按最长输出统一预留。这些点是累计前缀，不能当作多组独立短输出请求。固定长度测试忽略 EOS。

## 计时口径

```text
开始处理输入
  └─ prefill_compute：模型 prefill、首 token argmax、设备同步
      └─ cache_conversion：FP32 KV → FP16（FP32 对照无此转换）
          └─ 首 token 传到 CPU，可供调用方返回：TTFT
              └─ 后续 N−1 步生成、计时点同步与回传、最终结果回传：decode
                  └─ 完整推理结束：total
```

- `ttft_seconds`：开始处理输入到首 token 在 CPU 可用，**包含缓存转换**。
- `prefill_compute_seconds`：纯模型 prefill 阶段，**不包含缓存转换**。
- `cache_conversion_seconds`：单列的一次性缓存转换成本。
- `decode_seconds`：首 token 可用后到输出结束。
- `total_seconds`：完整推理耗时，满足 `TTFT + decode = total`。

所有边界都同步 NPU。计时点的末 token 也实际传到 CPU；最终结束时间还包含完整 token 结果回传。脚本检查分段时间相加关系，不从历史日志猜测 TTFT。旧入口的 `prefill_seconds` 为兼容保留，含转换；新表使用 `prefill_compute_seconds`。

## 运行

在华为服务器、项目目录内执行：

```bash
# 先检查新计时协议，实际加载模型并推理
bash ascend/run_fp32_ttft_benchmark.sh --phase smoke

# 默认完整矩阵，终端逐组打印表格
bash ascend/run_fp32_ttft_benchmark.sh --phase all

# 只做更长输出，扩大到 16K 输出
bash ascend/run_fp32_ttft_benchmark.sh \
  --phase long --long-outputs 16384 \
  --long-checkpoints 4096,8192,12288,16384

# 固定每条请求输入，改变 batch
bash ascend/run_fp32_ttft_benchmark.sh \
  --phase batch --batch-input 16384 --batches 1,2,4,8 \
  --batch-outputs 1024 --batch-checkpoints 512,1024
```

默认物理 NPU4；若已有进程占用，脚本退出，不停止其他任务。本轮现场测试使用空闲 NPU0，设置 `PSPKV_NPU_CARD=0`。脚本显式挂载驱动和此前 uv 虚拟环境，不依赖旧开发容器是否保留。可以用环境变量改路径：

```bash
PSPKV_ASSET_ROOT=/root/zhang/pspkv-fp32-run-20261029 \
PSPKV_TTFT_OUTPUT_DIR=/root/zhang/ttft-new-run \
PSPKV_NPU_CARD=4 \
bash ascend/run_fp32_ttft_benchmark.sh --phase all
```

其他环境变量：`PSPKV_MODEL_CACHE`、`PSPKV_IMAGE`、`PSPKV_BUILD_ROOT`。脚本输出目录须使用新的位置，避免覆盖原始记录。

进入模型测试前先运行最长 90 秒的设备初始化与最小张量检查，时间不计入模型性能。失败会保存运行时诊断日志并退出，不继续长测。`npu-smi` 显示健康、空闲并不保证运行时初始化一定成功。

## 调参与基线

默认先按真实生成中点的有效长度、实际预留容量扫描 split=1～32，FP32 Cube 与 FP16 Cube 独立选择各自的最优值。多 batch 还测 FP32 分组 BMM；长输入若筛查发现 BMM 更快，也会加入完整模型控制。

终端中每项 FP32 指标取已测 FP32 控制的最快均值，各指标所用控制路径保存在 JSON/CSV 中。这样不会只选较慢的 FP32 路径来放大量化收益。小幅 prefill、TTFT 变化可能来自运行波动；两路的 prefill 都是 FP32，不能将该变化直接归因为量化。

如果要锁定此前表格的 split=32、扩展输出后观察同一配置，可执行：

```bash
bash ascend/run_fp32_ttft_benchmark.sh \
  --phase long --no-tune --fp32-splits 32 --fp16-splits 32
```

调参结果与固定参数结果应分开报告，不能把两者的变化全部归因于输出长度增加。

## 终端与文件

每组完成后输出两张表：

1. `TOTAL METRICS`：FP32/FP16 的 TTFT、完整推理时间及相对变化。
2. `PREFILL / DECODE`：FP32/FP16 的 prefill、decode 时间及相对变化。

正的 `delta%` 表示 FP16 延迟降低，负值表示变慢。基准不会过滤负结果。输出目录包含：

- `terminal.log`：现场终端日志。
- 每组 `*.json` / `*.log`：实际运行记录和原始耗时。
- `*-tuning.json`：全部 split 筛查数据。
- `summary.json` / `comparison.csv`：汇总指标、对应基线、逐轮变化、输出首个分歧位置。
- `manifest.json`：测试计划、源码 hash 和输入策略。

延长输出可能放大累计 decode 收益，但不保证每个 batch 都更快；结果必须以新测量为准。KV 存储减半也不表示 prefill 峰值显存减半。

## 无 NPU 的本地检查

```bash
# 只打印计划，不连接服务器、不生成性能结果
.venv/bin/python ascend/benchmark_fp32_ttft_npu.py \
  --output-dir /tmp/ttft-plan --dry-run

# 合成计时数据只用于验证统计与错误检测，不是 NPU 性能测试
.venv/bin/python -m unittest discover \
  -s tests/standalone -p test_fp32_ttft_metrics.py -v
```

## 双卡同时运行两个版本并输出对照表

入口为 `run_fp32_ttft_dual_benchmark.sh`，两张卡各执行一个精度版本，
两边完成后自动校验输入、源码和资源 hash、测量口径、轮次与输出长度，
合并输出相同的 `TOTAL METRICS` 和 `PREFILL / DECODE` 表。
任一 worker 失败或数据不匹配时，不生成完整性能对照。

```bash
PSPKV_FP32_CARD=1 PSPKV_FP16_CARD=4 \
PSPKV_TTFT_OUTPUT_DIR=/root/zhang/ttft-dual-64k-8k-$(date +%Y%m%d-%H%M%S) \
bash ascend/run_fp32_ttft_dual_benchmark.sh \
  --phase long --long-input 65536 --long-outputs 8192 \
  --long-checkpoints 8192 --rounds 1 --skip-smoke
```

此例卡 1 跑 FP32 KV，卡 4 跑 FP16 KV；所有模型计算保持 FP32。
默认每张卡独立调参，并保留原入口的 FP32 BMM 控制选择规则。
同一时间两张卡都必须空闲，脚本不会停止其他任务。
默认卡号仅表示分工，不保证运行时卡仍空闲。设置新输出目录以保留历史结果。

根目录 `terminal.log`、`comparison.csv`、`summary.json` 为最终合并结果。
`fp32/`、`fp16/` 保留各卡原始报告、调参和日志；
`fp32-console.log`、`fp16-console.log` 用于实时查看进度；
`dual-manifest.json` 记录物理卡分工。根目录汇总失败时，先检查两份 console 日志。
例如：

```bash
tail -n 20 -f /root/zhang/你的输出目录/{fp32,fp16}-console.log
```

为避免 SSH 断开影响调度与终端表格输出，建议先 `tmux new -s kvdual`，
再执行双卡命令；重新登录后用 `tmux attach -t kvdual` 返回会话。
另一个选择是在命令的 `bash` 前加 `nohup`，末尾加 `> launch.log 2>&1 &`。

这是双卡并发执行对照实验，每条请求仍只使用一张卡；
它减少整场测试的等待时间，不会直接加速单条推理。
固定卡号分工的结果仍包含卡间差异和并发资源竞争；
正式比较建议交换 `PSPKV_FP32_CARD` 与 `PSPKV_FP16_CARD` 后复测。
`--rounds 2` 会在当前分工下各测两轮，不会自动交换卡号。

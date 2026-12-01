# Ascend 910B：降低 INT8 KV 新增开销

当前算法对照入口是 **`run_controlled.sh`**：默认 batch=1，FP16/INT8
使用同一官方 FIA、同一静态缓存布局和容量、同一模型及写入模板；两边都关闭 graph。
只让 KV 精度、K 中心化/scale 及必要的量化、反量化有差异。
追加 `--execution graph` 可做两边同时开 graph 的独立消融，不能单侧开 graph。
结果见 `../results/2026-11-12-int8-opt/REPORT_CONTROLLED.zh-CN.md`。

```bash
PSPKV_INT8_CARD=4 \
bash /root/zhang/pspkv-int8-opt-20261112/source/run_controlled.sh
```

默认 Qwen2.5-7B、512 输入、64 输出、四轮，输出 TTFT/prefill/decode/total 表格。
长输入可追加
`--models /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B --input 16384 --outputs 512`。
两种精度必须处于同一 execution 组内比较。不会拿 FP16 eager 和 INT8 graph 的差值
当作量化算法收益。计时前共同的输入/mask/辅助 metadata 准备沿用旧口径，不包含在模型计时中。

以下是历史系统对照，保留用于复现：

**batch=1、未改原生基线** 的入口：`run_batch1.sh`。
基线使用 Transformers SDPA + DynamicCache，不使用本项目 attention、writer 或 graph。
对照三列：原生 FP16、INT8 普通执行、INT8 graph 优化执行。
这项比较衡量方案整体收益；不能把 graph 的收益归为 INT8 压缩的独立收益。
结果见 `../results/2026-11-12-int8-opt/REPORT_BATCH1.zh-CN.md`。

```bash
ROOT=/root/zhang/pspkv-int8-opt-20261112
RUN_DIR="$ROOT/batch1-$(date +%Y%m%d-%H%M%S)"
PSPKV_INT8_CARD=4 PSPKV_INT8_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run_batch1.sh" \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

默认 Qwen3-0.6B、16K 输入、512 输出、batch=1、三轮。
7B 短输入可追加：

```bash
--models /root/.cache/modelscope/hub/models/Qwen/Qwen2___5-7B --input 512 --outputs 64
```

下文的 `run_fast.sh` 和 batch=8/16 是历史匹配 graph 对照，保留用于复现；
其中的 FP16 基线也启用 graph，不作为“未改原生”基线。

这是独立的 Transformers FP16 模型、静态 batch 实验。原始 `ascend/int8_kv`、
FP8/FP4、CP 和历史 TTFT 脚本保持原样。本目录尚未接入 vLLM 连续批处理服务。
结果及失败实验见 `../results/2026-11-12-int8-opt/REPORT.zh-CN.md`。

## 计算路径

| 模式 | 历史 KV | Decode attention |
| --- | --- | --- |
| baseline | FP16 | 官方 FP16 FIA |
| int8_fused | INT8 | 官方 FP16 Q、INT8 KV antiquant FIA |
| int8_cube | INT8 | 原始 Torch 缩放/softmax，两次 INT8 quant_matmul |
| int8_cube_opt | INT8 | Q 准备、softmax/P 量化、输出恢复合成三个 Vector kernel |
| int8_cube_dispatch | INT8 | 同上，五个设备算子合到一个 C++ 调用入口 |
| int8_folded | INT8 | K scale 乘 Q、V scale 乘输出；Q/P 保持浮点；一个 C++ 入口 |

模型权重、projection、MLP 均为 FP16。K/V 独立逐通道 scale，K 使用 prompt 中心化。
scale 来自 prompt，后续新增 token 复用并饱和，尚未实现漂移重标定。
Cube 三条路径会额外量化 Q、P；长生成已发现分叉，不能据算子误差小就认为部署质量通过。
原生 FIA 不保证内部全 INT8 Cube；其速度以实测为准。

`int8_cube_opt` 使用固定 2048 元素 UB tile，不生成历史 FP16 KV 页；
仍有 GM scores/P 工作区。`dispatch` 是主机调用融合，不等于全片上融合注意力。
`int8_folded` 利用 `(Q × sk)K8ᵀ`、`(P V8) × sv`，避免额外 Q/P 的 INT8 量化。
它需要两次小 Vector kernel，未必比已有原生 FIA 更快，保留为消融。

## 写入和流水

- Decode：沿用原生 Vector writer，中心化、缩放、舍入、饱和和 scatter 一次完成。
  FP16 基线使用同一扩展的 copy。
- `--fused-prefill`：64 token × 128 dim UB tile，元数据在 tile 内复用，
  编码直接写 INT8 cache，减少 FP32 临时张量。scale 校准仍用 Torch。
- `--overlap-prefill`：先提交原始 FP16 K/V 的 prefill attention，再在独立 stream
  执行 cache 校准和写入。用 event 等待 projection，用 record_stream 管理源张量寿命。
  **FP16 基线也启用同样的异步写入。** Prefill 结束等待写入完成，转换成本计入 TTFT。
  本轮 batch=16 出现碎片/OOM 和耗时波动，此选项保留作实验，主结果不启用。

## 获得净收益的路径

使用 `graph_benchmark.py`，FP16 与 INT8 同时采用固定形状 decode graph。
设备上的 INT32 position 控制每层 KV 写入，mask、RoPE position 和输出位置随 replay 更新。
位置不是在捕获时固定。`verify_graph_writer.py` 对多个非连续 slot 验证了这一点；
完整模型还与 eager 的 512-token 输出逐个比对。

每次请求重新预热和捕获 graph；准备时间计入 decode/total，未从结果中扣除。
Prefill/TTFT 包含校准与写入；graph 不捕获 prefill。固定容量 mask 会屏蔽未写位置，
不是每次 replay 重用第一次 query 的长度。NLL 另用 eager 路径计算。
这是减少公共提交开销后显露 INT8 KV 读端收益，不能把 graph 对模型整体的提速都归于量化。

## 服务器运行

源码：`/root/zhang/pspkv-int8-opt-20261112/source`；二进制在同级 `assets`。
脚本检查指定卡空闲，不自动杀进程。结果目录必须不存在。

```bash
ROOT=/root/zhang/pspkv-int8-opt-20261112
RUN_DIR="$ROOT/compare-$(date +%Y%m%d-%H%M%S)"
PSPKV_INT8_CARD=4 PSPKV_INT8_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run_fast.sh" \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

默认 Qwen3-0.6B、16K 输入、512 输出、batch=8、四轮。可追加 `--batch 16`。
以上是已测试配置，不能保证任意模型/输入都有净加速。首次会对每种模式完整预热一次。
正式轮次交替顺序，报告全部轮次均值和标准差，不选最快值。
终端打印 prefill、TTFT、decode、total 表格，保存 JSON、CSV 和日志。
加载模型、分词、HTTP 不计入；缓存校准/转换、分配、写入和最终 token 返回计入。
Decode 不含首 token；`total = TTFT + decode`。相同模型各路径输入完全一致，固定输出长度。

生成实验只取一个重复文本窗口和 greedy 输出；`--quality` 独立强制喂入文本续写，记录 NLL，
不计入性能均值。自由生成匹配率不是任务准确率，NLL 不是完整语料 PPL。
静态 batch 复制相同输入，不代表真实不同请求的服务吞吐。

`--profile-steps 8` 会记录前八步每层 KV writer、attention 的 NPU event 和 CPU 提交时间。
这是诊断运行，事件会干扰耗时，不能拿它作为正式加速对照。

## 验证与构建

```bash
# 新机器编译；使用镜像内 uv 管理的 .venv/bin/python，原子替换库文件。
bash "$ROOT/source/build.sh"

# 每条命令需新结果目录。verify_opt 同时校验 dispatch 与旧路径。
PSPKV_INT8_CARD=4 PSPKV_INT8_WORKER=verify_opt.py \
PSPKV_INT8_RESULTS="$ROOT/verify-$(date +%Y%m%d-%H%M%S)" bash "$ROOT/source/run.sh"
# WORKER 也可取 verify_prefill.py / verify_folded.py / micro.py / screen_long.py。
```

`verify_prefill` 检查逐字节一致、非整 tile 长度和未写区域哨兵。
`verify_opt` 检查 GQA、多 batch、有效长度 mask、浮点分母、FP64 参考和 host fusion 一致性。
`verify_folded` 检查无额外 Q/P 量化的缩放移动误差，并输出算子级对照。
算子微基准不包含 prefill、模型及 KV 写入，不能当作端到端加速。

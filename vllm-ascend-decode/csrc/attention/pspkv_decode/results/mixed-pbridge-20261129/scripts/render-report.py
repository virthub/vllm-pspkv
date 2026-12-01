"""Render the final report from measured model and operator evidence."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = args.root
summary = json.loads((root / "main/summary.json").read_text())
assert len(summary["models"]) == len(summary["inverse"]) == 2
assert len(summary["quality"]) == 3
assert len(summary["profile"]) == 14
assert all(r["generated_tokens_equal_to_old"] for r in summary["models"])
assert all(r["tokens_equal_to_old"] and r["recorded_nll_equal_to_old"] for r in summary["quality"])
ablations = json.loads((root / "diagnostics/ablations.json").read_text())

def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])

model_table = table(
    ["批量", "旧 decode / s", "新 decode / s", "decode 减少", "旧 total / s", "新 total / s", "total 减少", "原生 total / s", "新版比原生慢"],
    [[f'B{r["batch"]}', f'{r["old"]["decode_seconds"]:.6f}', f'{r["new"]["decode_seconds"]:.6f}',
      f'{r["decode_reduction_pct"]:.2f}%', f'{r["old"]["total_seconds"]:.6f}', f'{r["new"]["total_seconds"]:.6f}',
      f'{r["total_reduction_pct"]:.2f}%', f'{r["native"]["total_seconds"]:.6f}', f'{r["total_slower_than_native_pct"]:.2f}%']
     for r in summary["models"]])
inverse_table = table(
    ["批量", "旧 decode / s", "新 decode / s", "decode 减少", "旧 total / s", "新 total / s", "total 减少", "原生 total / s"],
    [[f'B{r["batch"]}', f'{r["old"]["decode_seconds"]:.6f}', f'{r["new"]["decode_seconds"]:.6f}',
      f'{r["decode_reduction_pct"]:.2f}%', f'{r["old"]["total_seconds"]:.6f}', f'{r["new"]["total_seconds"]:.6f}',
      f'{r["total_reduction_pct"]:.2f}%', f'{r["native"]["total_seconds"]:.6f}']
     for r in summary["inverse"]])
control_rows = []
for r in summary["models"]:
    control = json.loads((root / f'main/model-optimized_fp16-{r["batch"]}x32768.json').read_text())["summary_median"]
    control_rows.append([f'B{r["batch"]}', f'{r["new"]["decode_seconds"]:.6f}', f'{control["decode_seconds"]:.6f}',
                         f'{r["native"]["decode_seconds"]:.6f}', f'{r["new"]["prefill_seconds"]:.6f}', f'{r["native"]["prefill_seconds"]:.6f}'])
control_table = table(["批量", "新 INT8 decode / s", "同版自定义 FP16 decode / s", "原生 decode / s", "新 INT8 prefill / s", "原生 prefill / s"], control_rows)
target_table = table(["批量", "当前 decode 仍需减少（假设 prefill 相等）"],
                     [[f'B{r["batch"]}', f'{100 * (1 - r["native"]["decode_seconds"] / r["new"]["decode_seconds"]):.2f}%'] for r in summary["models"]])

operator_rows = []
for batch in (1, 8):
    r = next(r for r in ablations if r["revision"] == "r3" and r["batch"] == batch and r["preset"] == "group4_command")
    operator_rows.append([f'B{batch}', f'{r["baseline_ms"]:.6f}', f'{r["ms"]:.6f}', f'{r["time_reduction_pct"]:.2f}%'])
operator_table = table(["批量", "旧 attention / ms", "新 attention / ms", "耗时减少"], operator_rows)

def producer(batch, mode):
    return next(r for r in summary["profile"] if r["batch"] == batch and r["mode"] == mode and "MergeDecode" not in r["name"])

profile_rows = []
scalar_rows = []
for batch in (1, 8):
    old = producer(batch, "selected_int8_pair_qk_pv_group4_prefetch")
    new = producer(batch, "selected_int8_pair_qk_pv_group4_command")
    fp16 = producer(batch, "same_cube_fp16_group4_command")
    native = producer(batch, "stock_fia_fp16")
    profile_rows.append([f'B{batch}', *[f'{r["Duration(us)"]:.3f}' for r in (old, new, fp16, native)]])
    scalar_rows.append([f'B{batch}', f'{old["aic_scalar_time(us)"]:.3f}', f'{new["aic_scalar_time(us)"]:.3f}',
                        f'{new["aic_mac_time(us)"]:.3f}', f'{new["aiv_vec_time(us)"]:.3f}'])
profile_table = table(["批量", "旧 INT8 producer / µs", "新 INT8 producer / µs", "同版自定义 FP16 / µs", "原生 producer / µs"], profile_rows)
scalar_table = table(["批量", "旧 AIC Scalar / µs", "新 AIC Scalar / µs", "新 AIC MAC / µs", "新 AIV Vector / µs"], scalar_rows)

quality_table = table(["任务", "新旧 token 全等", "新旧记录 NLL 全等", "与原生首次不同的 token"],
                      [[r["task"], "2/2", "2/2", str(r["first_different_token_from_native"][0]) if r["first_different_token_from_native"][0] else "192 token 内相同"] for r in summary["quality"]])
ablation_rows = []
for name in ("group4_restore", "group4_softmax", "group4_guard", "group4_command", "group4_fused"):
    rs = [next(r for r in ablations if r["revision"] == "r3" and r["batch"] == batch and r["preset"] == name) for batch in (1, 8)]
    ablation_rows.append([name, *[f'{r["time_reduction_pct"]:.2f}%' for r in rs]])
ablation_table = table(["R3 选项", "B1 耗时减少", "B8 耗时减少"], ablation_rows)
card = (root / "quality/quality-card.txt").read_text().strip()

text = f'''# 四页恢复与批量 softmax 优化报告（2026-11-29）

本轮以 `group4_prefetch=56160159` 为旧版，选择 `group4_command=1800990623`：
批量 QK/PV 恢复、按原页顺序的批量 softmax、64 字节 Cube 指令。
没有扫描 split，没有放宽 KV/Q/P 误差预算，没有修改 prefill 实现。
完整模型与独立旧二进制比较，算子消融在同一新二进制内切换显式选项。

## 条件与口径

Worker03，Ascend 910B3 64GB，CANN 9.0.0，torch 2.10.0 / torch_npu 2.10.0，
vLLM 0.20.2，vLLM Ascend 0.20.2rc1。完整性能与逆序复测在 NPU1 同卡串行，
质量在 NPU{card}。Qwen3-1.7B，FP16 权重，28 层，16 Q / 8 KV heads，D=128，
page=128，TP=1，Graph decode，native prefill，direct writer。
KV NMSE=5e-5，Q/P NMSE=1e-4；KV 池 B1 为 8 GiB、B8 为 32 GiB。
B1/32K split=5，B8/32K split=8，均三轮中位数、32 输出。
首 token 来自 prefill，decode 计后续 31 token；性能任务不启用 logprobs。
prefill 是所有请求首 token 的屏障时间，包含写缓存等开销，并非纯设备 attention 时间。

所有有效模型列均通过实际活跃 batch、31 token 后缀、无抢占与 INT8 路径准入。
性能输入为固定重复文本，最后活跃 decode batch 的 INT8 页比例约 99.56%；
不能直接推广到所有自然文本的格式混合比例。阶段分别取中位数，和不必等于 total。

## 完整模型

{model_table}

同版自定义 FP16 control 继续由 host 分派到已验证的两页
`MixedGroupedCube<14217119>`；它不是四页 FP16 attention。

{control_table}

## 逆序复测

主矩阵后按新版 INT8、旧版 INT8、原生的顺序，在 B8、B1 各重新初始化模型。
精度、KV 池、split、Graph、输出长度和三轮条件不变。

{inverse_table}

## 算子、消融与 producer

固定模型匹配 split 的未追踪 Graph attention 测速，采用固定随机输入，
KV NMSE=4.5e-5，Q/P NMSE=1e-4。完整模型采用重复文本和 KV NMSE=5e-5，
分别实测，不能把算子百分比直接作为模型收益：

{operator_table}

以下选项在 R3 同一轮对照，正数表示相对 `group4_prefetch` 耗时减少。
主要收益来自恢复和 softmax；控制合并的额外收益小，不能单独声称稳定提升。

{ablation_table}

R1 的紧凑 P bridge 单独在 B1 慢 1.28%、B8 快 0.37%，没有稳定收益。
虽然逻辑 P payload 从 8 KiB 降为 2 KiB，L1 清零和 scatter/DMA 抵消节省，
不能把 75% payload 减少当作 producer 或 total 减少。L1 零块驻留也未胜出。
R2 的恢复 + softmax 独立筛选在 B1/B8 分别减少 12.69%/14.90%，
R3 同类结果为 13.35%/13.57%。向量 certificate 没有稳定的额外收益，未选用。
各轮原始时间及卡号见 `diagnostics/ablations.json`，没有将不同轮次拼成一次对照。

下面是独立 eager profiler 的 producer，每路三次样本均值；merge 单独保存在 CSV。
profiler 用于归因，不能替代上面的未追踪 Graph 或完整模型时间。
此处旧 INT8 指同一新库中的 `group4_prefetch`；完整模型旧版才使用独立的 99667f9d 库。

{profile_table}

{scalar_table}

不同流水的硬件计数有重叠，不能将 Scalar、Vector、MTE 等直接相加或从总耗时相减。
本轮没有减少物理 M=16 的 MAC 总量；优化减少恢复和 softmax 的重复指令、搬运及控制。

## 数值与生成回归

最终 R3 通过 6,784 项主 NPU 检查、1,800 组逐位输出/LSE 对照、
120 组动态 mutation（各 8 次 replay，全部污染旧 control 并确认未读写），
10 个 preset 的封页/新 FP16 尾页与 41 页实际 INT8 scratch 越界检查，
以及 840 组有序 softmax prefix 压力测试。
prefix 测试覆盖页峰值升降、极小概率、跨组状态、尾页与 Graph 长度变化。
56 项相关 CPU unittest、修改 Python 的 Ruff/format 与 shell 语法检查通过。
未运行全仓测试；pytest 全局 conftest 缺 uvloop，CPU 使用独立 unittest 入口。

自然文本 4K、算术 4K、检索 32K，原生/独立旧版/新版各两轮、192 输出，
prompt SHA 相同，NLL 有限。全部 192 个记录（包含 prefill 首 token，后续为 191 个）
逐项比较：

{quality_table}

这些回归证明本轮保持旧版的生成与概率行为；自然文本相对原生的差异此前已存在。
它们不是语料 PPL 或通用任务质量评估，也不能证明与原生质量等价。

## 使用范围与剩余差距

本轮只对 B1/B8 的 32K 做正式性能比较；保留原有短输入建议和全局默认。
每层 scratch 维持 10 MiB，28 层的预算没有再增加，KV 池预算与对照相同。
页组不完整、混合 FP16、严格 guard 和 GQA>2 的回退行为均保留。

此次改动能减少 decode 的实际开销，尚未超过原生 FP16。
prefill 已接近原生，总请求收益受到 decode 所占比例限制。
按 prefill 相等的假设，要达到本轮原生的 decode 时间，当前 decode 尚需减少：

{target_table}

理论上仍有带宽优势：B1/32K 每层完整 K/V 的 FP16 payload 为 128 MiB，
全 INT8 时主 payload 为 64 MiB，另有约 2 MiB 的 K/V channel scales。
这只是数据体积，实际还要支付 paired Q/P 编码、块对角矩阵、跨核控制和 GM 交换。
它支持继续探索更快实现，不能证明当前架构一定能超过原生。

剩余 producer 差距应继续从跨核协调、Scalar 控制和 GM 往返的关键路径处理，
而不能用各项计数相加推算。进一步的大改包括重新设计 Cube/AIV 流水及页/行布局，
或在工具链支持下验证片上结果交换；直接扩大页组仍受 L0B/L1 容量及混合页约束。

## 复现与记录

- 新库 SHA256：`91163223b3414d153085754d3c473008402fa81a3f31bad788f86a70477fc40b`。
- 独立旧库 SHA256：`99667f9da23a66ecfe1c720af24ceb87d7edbfbab40d9c1af71f831b2c849f70`。
- 远端目录：`/root/zhang/pspkv-pbridge-20261129`。
- [实现、选项和复现入口](MIXED_PBRIDGE_20261129.zh-CN.md)、
  [原始结果与运行脚本](results/mixed-pbridge-20261129/)、
  [机器汇总](results/mixed-pbridge-20261129/main/summary.json)。
- `source-sha256.json` 与 `source-final.tar.gz` 覆盖 42 个交付源文件，
  核对本地与远端一致；保存 R1/R2/R3 源快照及各库 hash，保留成功和失败日志。
- R2 首次在 NPU4 的 worker 启动失败：释放自己的编译 worker 后，该卡被其他任务占用。
  失败发生于自定义 kernel 测试之前，不属于数值错误；之后在 NPU1 重跑通过。
  尝试在空闲 NPU0 并行运行原生质量对照时，设备打开失败（runtime 507033），
  没有生成有效质量结果；保留日志并转到 NPU1 串行完成，未重置设备。
  本轮只释放自建 worker，没有停止其他任务。
'''
args.output.write_text(text)
print(args.output)

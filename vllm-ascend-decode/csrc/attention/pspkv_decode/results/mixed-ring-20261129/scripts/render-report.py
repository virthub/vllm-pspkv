"""Render the final conclusions from measured results, including negative experiments."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('root', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
root = args.root
summary = json.loads((root / 'main/summary.json').read_text())
selection = json.loads((root / 'diagnostics/selection.json').read_text())
env = json.loads((root / 'diagnostics/environment-final.json').read_text())
assert len(summary['models']) == len(summary['inverse']) == 2
assert len(summary['quality']) == 3 and len(summary['profile']) == 14
selected = selection['selected']
assert selected == 'group4_exchange_banks_events_value'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
                     + ['| ' + ' | '.join(map(str, r)) + ' |' for r in rows])


def model_table(rows):
    return table(
        ['批量', '旧 decode / s', '新 decode / s', 'decode 减少', '旧 total / s',
         '新 total / s', 'total 减少', '原生 total / s', '新 total 比原生慢'],
        [[f'B{r["batch"]}', f'{r["old"]["decode_seconds"]:.6f}', f'{r["new"]["decode_seconds"]:.6f}',
          f'{r["decode_reduction_pct"]:.2f}%', f'{r["old"]["total_seconds"]:.6f}',
          f'{r["new"]["total_seconds"]:.6f}', f'{r["total_reduction_pct"]:.2f}%',
          f'{r["native"]["total_seconds"]:.6f}', f'{r["total_slower_than_native_pct"]:.2f}%'] for r in rows])


controls = []
contributions = []
for r in summary['models']:
    control = json.loads((root / f'main/model-optimized_fp16-{r["batch"]}x32768.json').read_text())['summary_median']
    controls.append([f'B{r["batch"]}', f'{r["old"]["prefill_seconds"]:.6f}', f'{r["new"]["prefill_seconds"]:.6f}',
                     f'{r["native"]["prefill_seconds"]:.6f}', f'{control["decode_seconds"]:.6f}',
                     f'{r["native"]["decode_seconds"]:.6f}'])
    contributions.append([f'B{r["batch"]}', f'{100*r["old"]["decode_seconds"]/r["old"]["total_seconds"]:.2f}%',
                          f'{100*(r["old"]["decode_seconds"]-r["new"]["decode_seconds"])/r["old"]["total_seconds"]:.2f}%',
                          f'{100*(1-r["native"]["decode_seconds"]/r["new"]["decode_seconds"]):.2f}%'])
control_table = table(['批量', '旧 prefill / s', '新 prefill / s', '原生 prefill / s',
                       '同版自定义 FP16 decode / s', '原生 decode / s'], controls)
contribution_table = table(['批量', '旧 decode / total', '本轮 decode 对 total 的归一贡献',
                            '新 decode 到原生仍需减少'], contributions)
audits = next(c for c in selection['candidates'] if c['name'] == selected)['audits']
audit_table = table(['审计', '批量', '旧 attention / µs', '新 attention / µs', '减少'],
                    [[r['trial'], f'B{r["batch"]}', f'{r["old_ms"]*1000:.3f}',
                      f'{r["new_ms"]*1000:.3f}', f'{r["time_reduction_pct"]:.2f}%'] for r in audits])


def producer(batch, mode):
    return next(r for r in summary['profile'] if r['batch'] == batch and r['mode'] == mode
                and 'MergeDecode' not in r['name'])


profile_rows, metric_rows = [], []
for batch in (1, 8):
    old = producer(batch, 'selected_int8_pair_qk_pv_group4_command')
    new = producer(batch, 'selected_int8_pair_qk_pv_' + selected)
    fp16 = producer(batch, 'same_cube_fp16_' + selected)
    native = producer(batch, 'stock_fia_fp16')
    profile_rows.append([f'B{batch}', *[f'{r["Duration(us)"]:.3f}' for r in (old, new, fp16, native)]])
    for label, r in (('旧 INT8', old), ('新 INT8', new)):
        metric_rows.append([f'B{batch}', label, *[f'{r[k]:.3f}' for k in (
            'aic_scalar_time(us)', 'aic_mac_time(us)', 'aic_mte1_time(us)', 'aic_mte2_time(us)',
            'aic_fixpipe_time(us)', 'aiv_vec_time(us)', 'aiv_scalar_time(us)')]])
profile_table = table(['批量', '旧 INT8 producer / µs', '新 INT8 producer / µs',
                      '同版自定义 FP16 / µs', '原生 producer / µs'], profile_rows)
metric_table = table(['批量', '模式', 'AIC Scalar', 'AIC MAC', 'AIC MTE1', 'AIC MTE2',
                     'AIC Fixpipe', 'AIV Vector', 'AIV Scalar'], metric_rows)
quality_table = table(['任务', '新旧 token 全等', '新旧记录 NLL 全等', '与原生首次不同 token（两轮）'],
                      [[r['task'], str(r['tokens_equal_to_old']), str(r['recorded_nll_equal_to_old']),
                        str(r['first_different_token_from_native'])] for r in summary['quality']])
card = (root / 'quality/quality-card.txt').read_text().strip()
old_sha = env['library_sha256']['libpspkv-mixed-cube-previous.so']
new_sha = env['library_sha256']['libpspkv-mixed-cube.so']
text = f'''# INT8 缓冲、V 读取和 QK 交换实测（2026-11-29）

本轮从 `group4_command=1800990623` 继续，选中
`{selected}=46898278303`：独立 Q/P A1、双 K/V bank、显式事件、
四次 V 转置读取、GQA=2 的 K 重排及 QK 批量写回。
这些改动只有小幅 decode 收益，total 没有稳定改善，尚未超过原生 FP16。
算子改善不能直接作为完整请求收益，total 还受 prefill 时间变化影响。

## 条件和完整模型

Worker03，Ascend 910B3 64GB，CANN 9.0.0，torch / torch_npu 2.10.0，
vLLM 0.20.2，vLLM Ascend 0.20.2rc1。性能主矩阵及逆序在 NPU7 同卡串行；
生成质量在 NPU{card}。Qwen3-1.7B，FP16 权重，28 层，16 Q / 8 KV heads，
D=128、page=128、TP=1。Graph decode，native prefill，direct writer。
KV NMSE=5e-5、Q/P NMSE=1e-4，paired 编码和 guard 不变。
B1/32K split=5、KV 池 8 GiB；B8/32K split=8、KV 池 32 GiB。
没有扫描 split，没有更改 prefill 实现。

各配置三轮中位数、32 输出，首 token 来自 prefill，decode 计后续 31 token。
所有有效列通过实际活跃 batch、31-token 后缀、无抢占与量化路径准入。
prefill 计所有请求首 token 的屏障，包含 KV 写入等开销；阶段各自取中位数，
其和不必等于 total。性能输入是固定重复文本，不能推广为所有自然文本的结果。
旧 INT8 使用独立旧二进制。

{model_table(summary['models'])}

{control_table}

同版自定义 FP16 control 仍分派至两页 `MixedGroupedCube<14217119>`，
它不是本轮四页 INT8 kernel 的 FP16 版本。

## 逆序复测和 total 的归因

主矩阵后，按新版 INT8、旧版 INT8、原生的顺序，在 B8、B1 各重新初始化模型；
精度、KV 池、split、Graph 和三轮条件保持一致。

{model_table(summary['inverse'])}

下面只把 decode 的实测差值除以旧 total，表示假设 prefill 不变时本轮
decode 改动的贡献；这列是归一估算，不是另一次测得的 total。
最后一列为 `(新 decode - 原生 decode) / 新 decode`，也假设 prefill 相等。

{contribution_table}

本轮没有优化 prefill，因此不能将其上下波动记为新 producer 的收益。
total 的微小改善应结合主矩阵和逆序一起看，不能称为显著的整体提速。

## 算子重复审计和未胜出的改动

同一新库内比较旧、新 preset，B1/32K 和 B8/32K 保持原 split。
KV NMSE=4.5e-5、Q/P NMSE=1e-4，输入为固定随机数据。
先筛选，再正序和逆序审计；后两次各 11 轮、每轮 30 次未追踪 Graph replay。
每轮轮换各模式顺序，结果取中位数。数据分布和 KV NMSE 与整模型不同，
所以算子百分比不能直接代入模型。

{audit_table}

R1 单独压缩 bank / 增加三级预取，在 B1 约慢 0.46%～6.35%，
B8 约慢 0.09%～0.83%，未选用。R2 的四次 V 读取有小幅收益，
但单独更深预取和省略 PV 尾部 FIX 等待均未成为最终选择。
R3 的 K 重排或单次 QK 写回单独使用也没有稳定的大幅收益。
新布局同时引入更多 ND 描述和 UB Gather，不能以减少指令数代替测速。
各轮结果、全部候选及选择条件保存在 `diagnostics/ablations.json` 和
`diagnostics/selection.json`；没有把不同轮次拼成一轮对照。

## Producer 与剩余瓶颈

独立 eager profiler，每路三次样本均值。未追踪的 Graph attention 和
完整模型时间另外记录。这里旧 INT8 是新库内的 `group4_command`，
完整模型才使用独立旧库。merge kernel 另存 CSV。

{profile_table}

以下计数单位为 µs：

{metric_table}

不同流水的计数互相重叠，不能直接相加或从 Duration 中相减。
Scalar 时间也包括流水等待，不能全部当成可删除的控制指令。
本轮保留相同的 MAC 形状、paired Q/P 编码和 GM 有效 score 字节数，
主要减少 V 搬运描述与 QK 写回调用，调整缓冲复用和事件等待。
设备时间仍明显长于原生 producer，小幅搬运优化不足以补齐这个差距。

理论上 INT8 仍能减少历史 KV payload：B1/32K 每层完整 FP16 K/V
为 128 MiB，全 INT8 主 payload 为 64 MiB，另有约 2 MiB channel scales。
但不能据此推导端到端快两倍，也不能把逻辑 payload 减少当作分配器容量收益。
页级 Q 准备、P 编码、严格 guard、跨核同步、片外结果交换和受限矩阵布局
仍需支付成本。

下一步较大的方向是减少这些必经阶段：例如让更多页共享可复用的 Q 表示，
或设计省去中间 GM 交换的 Cube/AIV 流水。前者涉及 KV scale 布局与精度选择，
后者受当前硬件及 CANN 支持约束；都需要新的实现和质量验证，尚无收益数字。
不能将本轮已测试的双/三级 bank 直接等同于完成这种整体重构。

## 数值、重放与生成质量

最终 19 个新 preset 全部通过 8,000 项主 NPU 检查、3,420 项旧版
逐位 output/LSE 对照、228 组动态 mutation（每组 8 次 replay），
19 组 writer 封页/新 FP16 尾页与 41 页实际 INT8 scratch 检查，
以及 1,596 组有序 softmax prefix 压力测试。旧 control 被污染后保持未读写；
scratch guards 完整。相关 CPU unittest 共 29 项，修改 Python 的 Ruff/format
和 shell 语法检查通过，未运行全仓测试。

独立 CPU INT32 matmul 对照通过 76 项受支持 primitive 检查，无额外写入。
另外保存的 80 项诊断中，GQA=1 的 strided QK export 有四项不匹配，
因此生产路径明确限制该 export 为 GQA=2；GQA=1 继续使用原写回方式。
不能把这些负结果标为通过。

自然文本 4K、算术 4K、检索 32K，原生/独立旧版/新版各两轮、192 输出，
prompt SHA 相同，记录 NLL 有限。每轮比较全部 192 个 NLL 记录，
包含 prefill 首 token 和后续 191 token。

{quality_table}

这些回归检查本轮是否保持旧版行为；相对原生的生成差异此前已存在。
它们不是语料 PPL，也不能证明与原生通用质量等价。

## 文件和复现

- 新库 SHA256：`{new_sha}`。
- 独立旧库 SHA256：`{old_sha}`。
- 远端目录：`/root/zhang/pspkv-ring-20261129`。
- [实现与开关](MIXED_RING_20261129.zh-CN.md)、
  [原始数据及脚本](results/mixed-ring-20261129/)、
  [机器汇总](results/mixed-ring-20261129/main/summary.json)。
- 源 manifest 和最终快照覆盖 44 个文件；保留旧版 42 文件快照、
  R1/R2/R3 快照、SDK stride 依据、失败的 GQA=1 primitive 结果和编译日志。
- 初始 NPU1、NPU4 在启动前被其他任务占用，未停止这些任务；
  随后固定 NPU7 测性能。只释放自建 NPU7 / NPU6 worker。

本轮保留为显式实验开关，整请求没有稳定收益，不据此更改全局默认；
短输入建议沿用此前配置。
每层 scratch 仍是 10 MiB，KV 池预算与对照一致。
'''
args.output.write_text(text)
print(args.output)

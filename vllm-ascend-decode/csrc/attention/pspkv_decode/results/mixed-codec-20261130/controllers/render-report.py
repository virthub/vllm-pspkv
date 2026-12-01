from pathlib import Path
import json,shutil,statistics
p=Path('.tmp_mixed_codec_20261130');d=p/'delivery';out=Path('vllm-ascend-decode/csrc/attention/pspkv_decode')
a=json.loads((d/'analysis/summary-final.json').read_text());rows=a['models']['final2-model-6'];quality=a['quality']['final2-quality-4']
assert len(rows)==4 and len(quality)==6
assert all(all(r['same_tokens_as_native'].values()) for r in rows)
for record in quality:
 for r in record['rounds']:
  assert r['new_same_tokens_as_previous'] and r['max_abs_target_nll_delta']==0
  if record['kind']=='teacher':assert r['predeclared_teacher_gate_passed']

def table(headers,lines):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|',*['| '+' | '.join(map(str,row))+' |' for row in lines]])+'\n'
parts=['''# 2026-11-30 Decode producer 优化与传输开销报告

本轮保持精度与运算顺序的选中配置为
`group4_fixed2_vscale_batch_unity=61619549433759`。
相对当前独立旧库，完整模型 decode 的耗时下降约 **1.1%–3.0%**；
两种顺序的 total 下降约 **0.08%–0.62%**，收益较小，仍未超过原生 FP16。
本轮没有找到大幅领先原生的方案。实现、验证和全部负结果均保留。

## 配置与比较边界

Qwen3-1.7B、28 层、FP16 权重，Ascend 910B3 64 GiB；
CANN 9.0、torch/torch_npu 2.10、vLLM 0.20.2、vllm-ascend 0.20.2rc1。
所有性能列启用相同 Graph 策略，输入 32K，输出 32 token，预热后各三轮取中位数。
B1 固定 split=5、KV pool 8 GiB；B8 固定 split=8、KV pool 32 GiB，没有扫描 split。
KV NMSE=5e-5，Q/P NMSE=1e-4，INT8 使用 native prefill 和 direct writer。

基线是上一轮 `group4_exchange_banks_events_value=46898278303`，
使用独立的旧二进制；原生列使用原生 FP16 backend。
主顺序为 native→旧 INT8→新 INT8，B1 后 B8；逆序为新→旧→native，B8 后 B1。
下表的 total 是本地请求区间，**不含跨机器 KV 迁移**、模型加载和首次编译。
输入分词位于计时区间之外，三列一致。总时间直接取每轮 total 的中位数，
不能将阶段中位数相加重建 total。

## 本地完整模型
''']
lines=[]
for r in rows:
 for name,label in [('native','原生 FP16'),('previous_int8','旧 INT8'),('optimized_int8','新 INT8')]:
  s=r['seconds'][name];lines.append([r['order'],r['shape'],label,*[f'{s[k]:.6f}' for k in ('prefill_seconds','decode_seconds','total_seconds')]])
parts.append(table(['顺序','B×输入','路径','prefill / s','decode / s','total / s'],lines))
parts.append('\n'+table(['顺序','形状','decode 耗时减少','total 耗时减少','仅 decode 对 total 的贡献¹','新 total 比原生慢'],[[r['order'],r['shape'],f"{r['decode_reduction_pct']:.3f}%",f"{r['total_reduction_pct']:.3f}%",f"{r['decode_contribution_at_old_prefill_pct']:.3f}%",f"{r['native_total_gap_pct']:.3f}%"] for r in rows]))
parts.append('''
¹ `(旧decode−新decode)/旧total`，用于隔离 prefill 波动，不是另外一次实测 total。
本轮这项贡献约 0.21%–0.36%；B8 prefill 的波动会明显影响 total。
因此不能把某一组较低的 prefill 中位数归因于本轮 decode 改动。
四个正式对照组的输出均与各自原生相同，均通过并发、无抢占、KV 误差和
Graph 无 eager 回退检查。质量计时未混入性能数据。

在 prefill 相同的条件下，新 decode 还需进一步降低以下比例，才能达到
本轮对应原生 decode：
''')
parts.append(table(['顺序','形状','需再减少新 decode'],[[r['order'],r['shape'],f"{100*(1-r['seconds']['native']['decode_seconds']/r['seconds']['optimized_int8']['decode_seconds']):.2f}%"] for r in rows]))
parts.append('''
## 算子与设备 profile

固定工作负载的九轮轮换算子对照、选中后另外五轮对照如下。
这里测的是完整自定义 attention（含 merge 和测量提交开销），没有以局部乘法探针代替。
''')
lines=[]
for kind in ('screen-r4','kernel-profile-final'):
 for b in (1,8):
  name=f'{kind}-b{b}.json';r=json.loads((d/'results'/name).read_text())['records'][0];m=r['ms'];old=m['selected_int8_pair_qk_pv_group4_exchange_banks_events_value'];new=m['selected_int8_pair_qk_pv_group4_fixed2_vscale_batch_unity'];lines.append([kind,b,f'{old*1000:.3f}',f'{new*1000:.3f}',f'{100*(1-new/old):.3f}%'])
parts.append(table(['对照','B','旧 attention / µs','新 attention / µs','耗时减少'],lines))
parts.append('\n以下为另行开启 profiler 的 producer 设备任务均值，各取三个样本。原生行是 FIA 设备 kernel；自定义路径还需独立 merge。\n\n')
profile=json.loads((p/'profile-summary.json').read_text());lines=[]
for b in (1,8):
 for mode,label in [('selected_int8_pair_qk_pv_group4_exchange_banks_events_value','旧 INT8'),('selected_int8_pair_qk_pv_group4_fixed2_vscale_batch_unity','新 INT8'),('same_cube_fp16_group4_fixed2_vscale_batch_unity','同版自定义 FP16'),('stock_fia_fp16','原生 FP16 FIA')]:
  r=next(x for x in profile if x['batch']==b and x['mode']==mode);v=r['mean_us'];lines.append([b,label,*[f'{v[k]:.3f}' for k in ('Duration(us)','aic_mac_time(us)','aic_scalar_time(us)','aiv_vec_time(us)','aiv_scalar_time(us)')]])
parts.append(table(['B','路径','任务 / µs','AIC MAC / µs','AIC Scalar / µs','AIV Vector / µs','AIV Scalar / µs'],lines))
parts.append('''
这些硬件计数有重叠，Scalar 时间还包含等待，不能相加或全部视为可直接删除的指令。
它们表明 INT8 的矩阵乘法本身已较快，而 Vector 处理、格式恢复和协调路径仍有明显开销。
这里 profile 的旧选项和新选项来自同一新库；完整模型的旧列则使用独立旧库。
profile 数据不用于替代未开启 profiler 的加速比例。

## 为什么 KV 读取减半仍未覆盖额外开销

B1/32K、8 KV heads、D=128 时，每层历史 KV 的 FP16 payload 为 128 MiB，
INT8 约 64 MiB；还需读取 scale 和页元数据。
这减少的是每步从 HBM/L2 读取历史 KV 的有效数据量。
两侧 KV 都已驻留 NPU，不是每一步从 CPU 重新上传整份 KV。

当前通过预算的 INT8 页**直接使用 INT8 Cube Mmad 做 QK 和 PV**，
并未将整段历史 KV 展开成 FP16 后再计算。当前数据通路仍包括：

```text
INT8 KV → Cube INT8 QK → GM 中的 INT32 scores
                         ↓
Vector：FP32 缩放恢复、softmax、P paired INT8 编码
                         ↓
GM 中的 INT8 P → Cube INT8 PV → GM 中的 INT32 结果 → Vector 累加
```

Q/P 的 high/low 两个 INT8 分量、scale 恢复、布局处理、跨核同步和 merge 都有成本。
GM 访问可能命中 L2，不能把每次 GM 交换都算成一次实际 HBM 读取；
但缓存命中也不会消除指令、发布/等待和数据通路切换的开销。
KV 读取又能与计算部分重叠，因此读取量减半不代表总延迟减半。
本轮实际测量的净结果仍慢于原生；上述计数不足以精确拆出“节省多少读取时间”。

“乘法在片上”和“整个 tile 的中间结果都留在片上”也需要区分。
910B 的 AIC/Cube 与 AIV/Vector 使用不同的片上存储。
已核对所用 CANN 9.0 的 `kernel_operator_fixpipe_intf.h`：
`__NPU_ARCH__==2201` 的公开 Fixpipe 重载列出 L0C→L1 与 L0C→GM；
不能据其他架构的 L0C→UB 接口，直接把本项目 GM 目标替换成 Vector UB。
L1 也不等于 AIV 的 UB。进一步消除中转需要验证可用的跨核通路并重写流水，
本报告没有声称物理上所有片上交换都不可能。
32K 的历史 KV 本身也远大于单核片上容量，仍需分块读取；
片上融合的目标是让每个 tile 的 scores/P/累积量尽量不往返 GM。

### 若“传输”指 prefill/decode 之间的 KV 迁移

这时压缩带来的收益**可能覆盖本地 decode 变慢**。在不重叠的简化模型下，
获益条件为：

```text
(原 FP16 迁移字节 − INT8 迁移字节) / 有效链路带宽
    > 新增编解码/打包时间 + 新增 decode 时间
```

以 B1/32K、28 层为例，纯 payload 约 3.5 GiB→1.75 GiB。
只举例假设 100 Gbit/s 链路达到理想 12.5 GB/s，理论传输节省约 150 ms，
而本轮主顺序的本地 decode 相对原生多约 40.5 ms。
这说明在此假设下有覆盖空间；这**不是已测得的 PD 加速**。
实际必须计入 scales、打包/接收、协议效率和传输与计算的重叠。
迁移收益通常只发生一次，而 decode 额外开销随输出 token 数累积。
发送端还必须只发送压缩后的有效字节，接收端直接消费 INT8；
发送整个 FP16-sized arena 不会得到上述字节节省。

本轮未更改 serving allocator，不能把有效 payload 减半说成预留显存减半。

## 较大改动与负结果

四页 chunk softmax/累加的整模型结果如下。它的 decode 收益更大，但改变浮点顺序。
''')
parts.append(table(['顺序','形状','decode 耗时减少','total 耗时减少'],[[r['order'],r['shape'],f"{r['decode_reduction_pct']:.3f}%",f"{r['total_reduction_pct']:.3f}%"] for r in a['models']['chunk-model-6']]))
parts.append('''
自然文本固定上下文的平均 target NLL 增量为 0.00009175，
最差单 token 增量 0.024193，超过运行前设定的 0.02 门限；
算术和检索通过该门限。自然文本的自由 greedy 结果反而与原生相同，
旧版从第 19 个 token 分叉。不能只凭其中一项改善就宣布全部质量通过，
所以 chunk 保留为显式实验选项。

成对 channel equalization + per-token K scale 的共享 Q 原型减少了逐页 Q 编码。
全 28 层真实 KV 可行性审计中，原始 per-token K 的联合页/head 通过率约 0.4%，
成对最大值 equalization 约 96.5%。但两个真实模型层的完整 reader 没有测出净收益：
''')
eq=json.loads((d/'results/shared-query-r1.json').read_text())['records'];lines=[]
for r in eq:
 m=r['ms'];lines.append([r['layer_index'],r['batch'],f"{m['baseline']*1000:.3f}",f"{m['sharedq']*1000:.3f}",f"{m['chunk']*1000:.3f}",f"{m['sharedq_chunk']*1000:.3f}"])
parts.append(table(['层','B','原格式 / µs','共享Q / µs','chunk / µs','共享Q+chunk / µs'],lines))
parts.append('''
该原型用不计时的 Torch KV 初始化器，保留相同 KV 预算以及 channel INT8/FP16 fallback；
没有实现 serving writer，也没有将 reader 数字作为完整模型 total。
只测两个模型层，不能据此否定所有共享 Q 架构；可以确认本轮实现未胜出。
它在隔离源码快照中保存，没有合入主实现。
解析证书和二进制 scale 的 1,704 项 primitive 检查通过，但算子收益较小或回退，未被选中。

## 精度、重放与生成质量

最终内核通过 9,280 项完整矩阵检查；R4 四个新选项另有 720 项精确旧版对照、
48 组缓存变更（每组八次 Graph replay）和 336 项前缀/下溢/长度检查。
writer sealing、FP16 tail、workspace guard 和无 eager 回退检查通过。
替代浮点顺序的实验另对照独立高精度 attention，重放仍须与同版本 eager 精确相等。

CPU 协议测试 19 项、117 个 subtests 通过，八个改动 Python 文件 Ruff 检查与格式检查通过。
新增跨入口测试复现并阻止模型 CLI 遗漏新 preset：修复前缺八个名称，修复后通过。

最终选项在自然文本 4K、算术 4K、检索 32K 上，各两轮、192 输出 token：
自由 greedy 输出与旧版的 1,152 个 token 全等，逐 token NLL 差为零；
固定同一上下文的 1,152 个 target NLL 差也为零。
算术与检索保留 42/7319 的答案。自然文本与原生仍有旧版已有的第 19 token 分叉。
这只覆盖这三个提示，不等同于大语料困惑度或通用质量保证。

固定上下文测试在原始 logits/logprobs 计算后选择固定 token，逐 token 独立复核 NLL，
未修改 logits，退出恢复 hook。计时标为 `eligible_for_speedup=false`。
两个已完成的自然文本 teacher 控制从首次最终任务复用，原 JSON 和哈希均保留；
它们的推理代码和库未变，R4c 只修复模型 CLI 与 CPU 入口检查。
新选项及其余质量运行均重新执行，性能列全部重新执行。

## 失败记录、源码与交付

最初 chunk 原型遇到 Vector 未对齐地址，R2b 改为对齐展开后通过。
首次跨版本重放测试错误地要求替代浮点顺序与旧版逐位相同；
改为同版本重放精确对照并增加独立高精度参考，原失败日志保留。
NPU3 被其他任务占用的一次模型预检没有执行推理，也未停止其他任务。
首次最终模型/质量任务因 CLI 缺少八个新 preset 以 exit=2 结束，
没有执行优化模型推理；修复后增加 CLI preflight，失败运行没有混入收益计算。

当前运行源码 R4c 共 47 个文件；相对 R4 仅模型 CLI 和 CPU 测试改变，
C++ 代码与已验证二进制相同。所有阶段的源码快照、失败原型、日志和 manifest 均保留。

| 库 | SHA256 |
|---|---|
| 独立旧库 | `c34a57b40ea5e22bf65bef88a49d91bbb64ff1a5f71e4454e0a446948cccf78d` |
| 最终新库 | `dac4dda1e7e14f099cde355a43e5a12ac37376a0586f00f7f54482a3e14f1746` |

原始数据在 [results/mixed-codec-20261130](results/mixed-codec-20261130/README.md)，
复现和开关见 [实现说明](MIXED_CODEC_20261130.zh-CN.md)。
所有本轮 worker 已退出；未停止其他任务。
''')
(out/'MIXED_CODEC_REPORT_20261130.zh-CN.md').write_text(''.join(parts))
implementation=(p/'IMPLEMENTATION_DRAFT.zh-CN.md').read_text().replace('实际模型收益、逆序复测、原生差距与完整质量范围以配套报告为准。','实际模型收益、逆序复测、原生差距与完整质量范围见\n[完整报告](MIXED_CODEC_REPORT_20261130.zh-CN.md)。')
(out/'MIXED_CODEC_20261130.zh-CN.md').write_text(implementation)
print('REPORT_WRITTEN',len(''.join(parts)))
print('COUNTERFACTUAL_RANGE',min(r['decode_contribution_at_old_prefill_pct'] for r in rows),max(r['decode_contribution_at_old_prefill_pct'] for r in rows))
for r in rows:print(r['order'],r['shape'],r['seconds'])

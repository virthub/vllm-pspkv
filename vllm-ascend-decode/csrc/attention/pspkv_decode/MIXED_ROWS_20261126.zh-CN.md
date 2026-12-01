# 混合INT8 decode：有效行搬运与编码优化

本轮基于[已修正的混合KV实现](MIXED_FIX_20261126.zh-CN.md)。
现场结果及局限见[完整测试报告](MIXED_ROWS_REPORT_20261126.zh-CN.md)。
KV格式、K/V独立scale、FP16/INT8选择门限、原生FP16 backend和Graph执行方式保持一致。
修改前源码保存在工作区`.tmp_mixed_rows_20261126/before.tar.gz`，服务器实验目录为
`/root/zhang/pspkv-mixed-rows-20261126`。此前测试目录及动态库保留。

## 实现

### 有效行搬运

`mixed_cube_worker.h`保留Mmad的物理M=16以及L1/L0的16行布局与步长。
在ND→NZ搬运Q/P时，将源行数设为实际使用的行数；Fixpipe只搬出相同的有效行。
普通FP16使用`GQA`行，双分量INT8使用`2×GQA`行。
未使用的矩阵行不参与结果恢复和softmax。

GQA=2时，每次QK或PV：

| 数据 | 原逻辑搬运量 | 新逻辑搬运量 |
| --- | --- | --- |
| INT8 Q/P输入 | 16×128=2048 B | 4×128=512 B |
| INT8矩阵结果 | 16×128×4=8192 B | 4×128×4=2048 B |
| FP16 Q/P输入 | 16×128×2=4096 B | 2×128×2=512 B |
| FP16矩阵结果 | 16×128×4=8192 B | 2×128×4=1024 B |

这里是接口指定的逻辑数据量，不是测得的HBM计数；K/V tile、Cube物理矩阵大小及其乘加次数没有因此减半。
参数依据：[Fixpipe](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0251.html)、
[DataCopy格式转换](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_00129.html)。

### 按需生成Q残差

双分量编码原本总是生成主分量和残差。本轮增加可选的高分量实际NMSE测量：

```text
生成主分量 → 实际重建并计算NMSE
           → 通过原门限：只搬运、恢复主分量
           → 不通过：用已保留的归一化残差继续双分量编码
```

拒绝时复用已做的max/div/round，以及原值能量归约，避免重新生成主分量。
实际误差检查一直保留，没有用门限1.0关闭检查，也没有放宽门限。
单分量验收以同一个GQA组内的最坏head为准。

Q/P同时尝试的首轮算子消融中，随机Q通过率约99%，P只有约10%；P的大量失败尝试增加了成本。
因此`codec`组合只对Q尝试省残差，P保持双分量。旧的Q/P同时尝试开关作为消融记录保留。
Cube仍处理固定的行布局；本轮没有为每页追加新的动态控制消息，未使用的残差行结果被忽略。

真实Qwen3-1.7B的B1/32K检查中，Q单分量仅通过224/57315个tile（约0.39%），
与随机数据的约99%不同。因此`codec`保留为实验消融，不能根据随机算子的收益直接推荐给模型。
后续完整模型主对照在短输入使用`rows`，在长输入使用`rows_pmax`，关闭单分量尝试。
这两个预设保持原有双分量编码和误差门限，只减少搬运或复用已有统计量。

### 复用softmax最大值

P为online softmax产生的非负指数值。利用已有的页最大值和运行最大值：

```text
max(P_tile) = exp(page_max - running_max)
```

把该值交给P编码，省掉再次对整块P执行Abs/Max/WholeReduceMax。
P的重建误差验收保留。NPU检查要求该优化与原计算逐位相同；组合模式要求与同样Q选择、
不复用最大值的路径逐位相同。测试中通过不代表所有输入上的模型质量已被充分评估。

## 开关和诊断

原`none/certificate/controls/pipeline/cast/all`含义保留。新预设均包含原`all`：

| 预设 | 标志 | 内容 |
| --- | --- | --- |
| `rows` | 31 | 有效行搬运 |
| `query` | 79 | 仅Q按需生成残差 |
| `rows_query` | 95 | 上述两项 |
| `pmax` | 143 | 复用softmax最大值 |
| `rows_pmax` | 159 | 行搬运与最大值复用 |
| `codec` | 223 | 行搬运、Q按需残差、P最大值复用 |
| `adaptive` / `rows_adaptive` | 47 / 63 | Q/P同时尝试，供消融复现 |

按需残差需要显式paired INT8引擎；同版FP16控制可以使用相同预设。
没有将普通单分量引擎隐式改成双分量。默认预设不变，避免把实验选项自动施加于未验证模型。
16列诊断的最后四列分别记录Q单分量、P单分量、Q双分量、P双分量tile数。
实测NMSE、证书上界及证书命中数仍分别报告。

## 测试与复现

正确性覆盖新预设、GQA1/2/7/8、split1/4/8/32、FP16/INT8/自适应、严格零门限、
无效页、未使用尾部NaN、Graph可变输入、封页/复用和scratch边界。
行搬运和最大值复用与原算法逐位比较；按需残差检查实际误差门限和分量计数。
新增零误差数据检查，只有确实能精确重建的Q/P才允许在零门限下选择单分量。

同一新库中比较`all/rows/query/rows_query/pmax/rows_pmax/codec`，用真实自适应KV选择。
完整模型对照重新运行修正版本的FP16/INT8库，并保留原生Graph基线；
新FP16和新INT8必须使用相同预设、KV池、split和调度条件。
首轮完整模型B1/512使用`rows`，其余场景测试`codec`；首轮原始结果保留。
根据上述真实模型通过率，另在`final-model`目录补测：B1/512沿用首轮`rows`，
B8/512使用`rows`，B1/32K与B8/32K使用`rows_pmax`。
原生和旧版控制沿用本次同一张卡上的测量，不用历史报告数值替代。

在新的结果目录中测试一个长输入场景：

```bash
cd /root/zhang/pspkv-mixed-rows-20261126/source
bash benchmarks/run_pspkv_mixed_opt.sh \
  --card 2 --run-dir /root/zhang/pspkv-rows-repeat \
  --previous-library /root/zhang/pspkv-mixed-fix-20261126/assets/libpspkv-mixed-cube.so \
  --previous-optimization all --optimization rows_pmax --shapes 1x32768
```

短输入B1可将`--optimization`改为`rows`，`--shapes`改为`1x512`。
在上述新目录已完成构建后，另运行新预设的完整算子消融：

```bash
bash benchmarks/run_pspkv_mixed_cube.sh \
  --card 2 --run-dir /root/zhang/pspkv-rows-repeat kernel \
  --kv-heads 8 --group 2 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
  --int8-pair --int8-pv \
  --optimizations all,rows,query,rows_query,pmax,rows_pmax,codec \
  --shapes 1x512,1x32768,1x131072,16x512,16x32768,8x131072 \
  --rounds 5 --iterations 10 --output /results/kernel-rows-recheck.json
```

脚本使用空闲卡，不结束其他任务；结果JSON不覆盖已有文件。

所有新模型结果继续通过[有效性检查](../../../benchmarks/pspkv_benchmark_validity.py)，
全FP16回退、容量不足或未达到目标并发的配置不生成量化加速百分比。
Graph墙钟耗时与eager profiler事件分别记录，不能把两者直接相减。

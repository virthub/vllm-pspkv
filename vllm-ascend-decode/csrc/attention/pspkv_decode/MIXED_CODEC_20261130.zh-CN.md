# Decode producer：GQA 特化、批量缩放与单位衰减快路径

本轮基线是上一轮的 `group4_exchange_banks_events_value=46898278303`，
独立旧库 SHA256 为 `c34a57b40ea5e22bf65bef88a49d91bbb64ff1a5f71e4454e0a446948cccf78d`。
B1/32K 固定 split=5，B8/32K 固定 split=8，没有扫描 split。
KV NMSE=5e-5、Q/P NMSE=1e-4；模型权重、native prefill、direct writer、
paired INT8 编码和 KV 页格式沿用基线。

## 保留原运算顺序的实现

`MixedQuadCube`、`QuadCubeWorker`、`QuadQueryWorker` 增加 `FixedGroup`
模板参数。选中 GQA 特化时，host 只对实际 GQA=2 分派 `FixedGroup=2`，
让编译器消除动态 group 的地址计算和分支。
GQA=1 使用动态 group 的原路径；更大 group 和自定义 FP16 control
继续使用此前的 grouped fallback。

批量 V 缩放把独立页的 FP32 `result × value_scale` 合并到 strided Vector
指令中。每页仍使用自己的 per-channel scale，页间的 alpha 乘法和累加
保持原顺序，不把四次累加改成树形归约。

单位衰减快路径只在该页所有 query heads 的 alpha **精确等于 1** 时跳过
`acc × alpha`。Scalar 读取发生在已有 `PIPE_ALL` 之后；其他情况继续执行
原来的广播、乘法和逐页 Add。它不会把“接近 1”当作 1。

| 新功能 | bit | 单独 preset |
|---|---:|---|
| GQA=2 编译期特化 | 43 | `group4_fixed2` |
| 独立页 V 缩放批量执行 | 44 | `group4_vscale_batch` |
| 跳过精确单位衰减乘法 | 45 | `group4_unity` |

本轮选中的组合为
`group4_fixed2_vscale_batch_unity=61619549433759`。
各项收益不能相加；单独 V 缩放在 B1 上没有稳定正收益。
现有 10 MiB/layer scratch、KV 格式、FP16 tail 和 page sealing 协议保持兼容。

## 同时评估过的较大改动

`group4_chunk` 将四页 softmax 的在线状态更新和输出累加合并成一次 chunk
更新。完整数值、独立高精度对照和同版本 Graph 重放通过，但它改变浮点
运算顺序。固定上下文的自然文本 target NLL 最差单 token 增量为 0.024193，
超过运行前设定的 0.02 门限，因此保留为显式实验选项。
它的自然文本 greedy 输出恰好与原生一致，而旧版从第 19 个 token 分叉；
不能将这项局部改善解释为已经通过全部质量门限。

解析误差证书和二进制 scale 编码分别使用 bit 36–39。前者尽量保留原
payload，后者改变 Q/P 编码；两者都保留严格预算及异常值 fallback。
1,704 项独立 primitive 检查通过，但性能不足以作为本轮推荐方案。

另一个隔离原型尝试先对 K 做成对 channel equalization，再用 per-token
scale，让 Q 每个 head/split 只量化一次。原始 per-token K 在真实 28 层
KV 上只有约 0.4% 页通过相同预算；成对 equalization 的可行性显著更好。
不过，两个真实模型层的完整 reader 实测均没有胜过原页格式。
该原型使用**不计时的 Torch KV 初始化器**，没有实现 serving writer，
没有作为整模型结果或主分支功能发布。源码快照和原始结果随报告保存。

## 复现与适用范围

先在隔离运行目录编译新库，并把旧库保存成独立文件。运行器沿用现有
uv `.venv/bin/python`、Ascend 镜像和资源检查。B1 的模型对照入口为：

```bash
bash benchmarks/run_pspkv_mixed_opt.sh --card 7 --run-dir /path/to/isolated-run \
  --phase model --skip-build --previous-library /path/to/c34a57b4.so \
  --previous-optimization group4_exchange_banks_events_value \
  --optimization group4_fixed2_vscale_batch_unity --prefill-writer direct \
  --model-splits 5 --shapes 1x32768 --rounds 3 \
  --variants native,previous_int8,optimized_int8
```

B8 改为 `--model-splits 8 --shapes 8x32768`。
这是已测长输入的显式配置，没有改共享安装包、默认 selector 或全局默认。
实际模型收益、逆序复测、原生差距与完整质量范围见
[完整报告](MIXED_CODEC_REPORT_20261130.zh-CN.md)。

## 验证方法

保留原运算顺序的选项要求与旧 attention 精确相等。替代编码或 chunk
归约另外对照独立高精度 attention，并要求每次 Graph 重放与该版本 eager
精确相等。缓存格式、scales、页表、长度和 query 的重放变更均纳入检查。

整模型质量检查分别执行自由 greedy 生成和固定上下文 target NLL。
后者在测试进程内选择预先固定的 token，先计算未经修改的 logits/logprobs，
再选择 token；逐 token 独立复核 NLL，退出时恢复 hook。
这些测试的计时明确标记为 `eligible_for_speedup=false`，不参与性能比较。
质量结果只覆盖报告中的模型、提示和长度，不等同于语料困惑度评测。

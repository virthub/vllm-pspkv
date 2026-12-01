# 两页成组的完整分页 attention

这版将此前只计算预编码乘积的两页原型，接入完整 decode attention。
它包含逐页 Q/P 编码与误差保护、分页读取、online softmax、PV、结果恢复和 split 合并。
实现位于 `mixed_cube_group*.h`，由原有 Torch custom op 的显式 preset 调用。
实测见[完整报告](MIXED_GROUP_REPORT_20261127.zh-CN.md)。

## 数据路径

```text
AIV1：分别为 page0/page1 准备 Q × Kscale，编码 Q
      → packed Q、两份页描述符及各自的编码 scale → GM

AIC ：分别读取真实物理 K 页到 L1
      → 合并 QK → 只将两个有效对角 score 块写 GM

AIV0：两个 score 块读入 UB
      → 按原页顺序更新 softmax
      → 分别编码 P，在 UB 写入块对角布局 → GM

AIC ：分别读取真实物理 V 页到 L1
      → 合并 PV → 页0/页1结果写 GM

AIV0：分别恢复编码 scale 和 Vscale
      → 按原顺序应用 rescale、累加 → split partial → 原 merge
```

GM 桥接仍然存在；没有生成整份历史 FP16 KV。
INT8 主路径由 Cube 直接读取 INT8 K/V，计算 INT32 乘积后恢复 scale。
精度拒绝时仅为当前页暂存 FP16 数据，沿用原来的回退语义。

## 两个对照 preset

| preset | 标志值 | 调度 | 矩阵计算 |
| --- | ---: | --- | --- |
| `vscale_warm` | 28575 | 上一版逐页深流水 | 一页一次 QK/PV |
| `group2_serial` | 126879 | 两页一组交接 | 仍分别执行两页 QK/PV |
| `group2` | 61343 | 两页一组交接 | 同计算类型时合并 QK/PV |

两个新 preset 都使用同样的 UB P 打包、元数据与同步协议。
因此 `group2_serial` 对照可衡量成组后的整体变化；与 `group2` 的差别主要是矩阵合并。
不是通过计时前打包 P、隐藏额外 kernel 或删掉误差检查得到收益。

QK 和 PV 独立判断是否可合并。混合 INT8/FP16、Q/P 严格门限拒绝、单页尾组
仍由同一算子在设备端选择正确类型和布局，无主机读回决策。
GQA group≤4 时可把两页双分量 INT8 的最多16行放入当前 M=16；
GQA更大时使用一页组，正确性覆盖到group=7/8，性能结论不外推。

## 保持逐页 scale 和 softmax 顺序

不同页的 Kscale 不同，分别构造并编码 `Q_page = Q × Kscale_page`。
合并 QK 后只导出本页对应的对角分块，不消费跨页乘积。
K/V scale 不跨页、跨 head 或跨层共用，KV NMSE 选择不变。

先处理页0，再处理页1的 softmax，分别保存 `alpha0`、`alpha1`。
等待两页 PV 后按以下顺序累加，其中 `R0/R1` 已恢复各自的编码和 V scale：

```text
acc = alpha0 * acc + R0
acc = alpha1 * acc + R1
```

代码保持两次乘加的原顺序，没有把两次 rescale 折成一次、改变精度保护，
或把两页 Vscale 错当成同一个 scale。

## M 行打包的实际含义

当前典型 GQA=2，每页双分量INT8有4条计算行，两页共有8条计算行。
Q沿M拼、K沿N拼；P为块对角矩阵、V沿归约维拼。
这样能摊薄 Mmad 调用及交接的固定开销，但物理 MAC 数没有因此减少：

```text
QK：2 × (16 × 128 × 128) = 16 × 256 × 128
PV：2 × (16 × 128 × 128) = 16 × 128 × 256
```

部分空行工作变成了丢弃的跨页乘积。块对角 P 的有效输入字节也会增加。
实测包含填零、UB 打包、GM 搬运及同步，不能将行数变多直接当作有效算力利用率提高。

Torch/NPU kernel 的数量仍是每层 producer + merge；减少的是设备内部的矩阵操作和按页交接，
不是声称每层 kernel launch 数量减半。物理页可以离散，两路均按真实页地址分别 DMA。

## 流水、workspace 和 Graph

沿用三角色深流水：

```text
Cube：QK(group0), QK(group1), PV(group0), QK(group2), PV(group1), ...
AIV1：在前组 PV 期间准备后组 Q
AIV0：在发布下一组许可前，先把当前组两个 score 块复制到 UB
```

两份 relay 按组交替复用；AIV1 只有在前组 PV 完成后才发布对应 P-ready 许可，
避免重复消费 flag。空分片、一页组与多组分别正确排空。

- 新路径固定6MiB scratch，旧路径仍为2MiB；每层额外4MiB，28层约多112MiB。
- 原 sticky error 和旧诊断地址保留，新数据桥从2MiB之后开始。
- 扩展缓冲区在配置/捕获前分配，没有逐 token 分配或 `.item()` 同步。
- 同一 op schema 与 capture 输入绑定；Graph replay 支持长度、页表与格式就地变化。
- `grouped_qk_joined/pv_joined` 等计数只在显式诊断读回时搬到CPU，记录最后一次launch。

早期测试在INT8 split=3重放中遇到L0B搬运冲突。当前验证版在分块LoadData之间保留
MTE1完成屏障，并在QK/PV子计算边界保留较保守的完成屏障。失败库与日志归档。
这些同步成本已包含在性能数据中；尚未逐个消融每一处屏障，不声称全部都是最小必要同步。

## 复现

在本轮隔离源码目录执行，卡必须空闲；脚本只释放自己创建的worker。

```bash
cd /root/zhang/pspkv-group-20261127/source
bash csrc/attention/pspkv_decode/results/mixed-group-20261127/reproduce.sh \
  3 /root/zhang/pspkv-group-reproduce-$(date +%Y%m%d-%H%M%S)
```

复现入口重新编译、验证并运行四类场景的五路模型对照，最后输出
`results/OPT_COMPARISON.md`。归档旧库必须为上一版预取库，SHA256为
`34efd281e8972a1a356dc6dd97075c2d72f8478602920506318df5d8f2f18692`。
旧的 `ttft-*` 和前几轮实验目录保持独立。

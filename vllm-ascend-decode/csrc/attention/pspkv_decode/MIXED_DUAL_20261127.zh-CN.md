# 双Vector协作的混合INT8 Cube decode

本轮基于[跨页流水版本](MIXED_STREAM_20261127.zh-CN.md)，将原先只参与同步的AIV1用于Q准备。
旧版动态库和测试目录保留；新服务器隔离目录为`/root/zhang/pspkv-mixed-dual-20261127`。
默认预设、模型计算精度、K/V选择门限、独立scale及Q/P双分量表示保持不变。
完整结果见[测试报告](MIXED_DUAL_REPORT_20261127.zh-CN.md)。

## 工作分配

旧跨页版本的AIV0依次完成当前score恢复、下一页Q准备、当前softmax/P编码。
新版本让两个Vector核协作：

```text
AIV1：准备 Q_i ─────────────→ 准备 Q_{i+1} ────────────→ …
          │                       │
Cube：    QK_i ────────────────── QK_{i+1} → PV_i ───→ …
          │                                  │
AIV0：    读取/恢复 score_i → softmax/P_i ──── 累加 O_i
```

Cube仍使用`QK0 → QK1 → PV0 → QK2 → PV1 → …`的一步前瞻调度。
AIV1准备下一页Q时，AIV0可以恢复当前score、计算softmax并编码P。
每页的四个逻辑交接未删除；本版AIV1仍等待当前PV完成后进入下一轮，尚未实现更深的多阶段流水。

- `mixed_cube_dual.h`：新增AIV1查询生产者，承担页表/格式读取、Q缩放、双分量编码和Q误差验收。
- `mixed_cube.asc`：AIV0接收查询元数据和scale，继续负责score恢复、online softmax、P编码、PV恢复及累加。
- `mixed_cube_stream.h`：查询准备函数增加受控发布参数，允许先写完relay，再发Q-ready信号。
- Python策略、基准和检查增加显式`dual`/`dual_resident`预设；自定义op参数及Graph workspace接口不变。

## Relay布局与生命周期

AIV的UB彼此独立，查询scale不能直接从另一个AIV的UB读取。
每个Cube core使用两个704-byte的GM relay，索引为该job内的`tile % 2`。

| 区间 | 内容 | 使用方式 |
| --- | --- | --- |
| 0–63 B | offset、mode、format、valid、error、query_single | 每页发送 |
| 64–95 B | Q高分量scale，最多8个FP32 | 仅INT8 QK使用 |
| 96–127 B | Q残差scale，最多8个FP32 | 双分量恢复使用 |
| 128–191 B | Q计数/误差诊断 | 仅job最后一页发送 |
| 192–703 B | V的128维scale | 仅有效INT8格式页发送 |

只传递恢复所需的Q scale，不传递完整1 KiB Q工作统计。
两个relay合计每core 1408 B，20个core占28,160 B，放入既有2 MiB scratch的空余区域。
没有增加Graph捕获阶段或decode热路径的host分配。C++检查实际scratch容量，并用静态断言限定范围。
新增relay会增加少量GM读写；这是用独立Vector流水换取重叠的成本，不能称为全片上实现。

发布和回收须同时满足以下条件：

1. AIV1完成Q、控制槽及relay的MTE3写入后，才发布自己的flag 0。
2. AIV0将当前score和relay读入UB后，才发布下一页的flag 0，允许Cube覆盖score桥接区。
3. AIV0/AIV1都参与flag 0/2及flag 1/3，保持Cube期望的收发顺序。
4. 两个relay交替复用；写`relay_{i+2}`之前，AIV0已消费`relay_i`。
5. FP16 Q驻留在每个job和每次kernel调用重新初始化，Graph replay仍读取新Q。

严格P回退仍写当前页的控制槽。非法页继续完成匹配的协议，并由merge返回错误状态。
Q诊断由AIV1累计，最后一页传给AIV0，与其P诊断合并；不以未测量值冒充实际NMSE。

## 预设与任务划分

| 名称 | flags | 内容 |
| --- | ---: | --- |
| `stream_resident` | 927 | 上一轮跨页流水＋FP16 Q驻留 |
| `dual` | 1439 | 跨页流水＋AIV1准备Q |
| `dual_resident` | 1951 | 上述双Vector协作＋FP16 Q驻留 |

完整模型主对照使用旧927与新1951；每个版本FP16/INT8使用相同预设。
`benchmarks/run_pspkv_mixed_opt.sh`新增`--model-splits N`，允许在捕获前显式设置1–32个split；
不传时保留原来的短/长输入配置。补充split=5对照中，新旧FP16/INT8及原生控制都使用相同参数。

## 多页矩阵布局的成本核算

本轮没有把四页直接拼成一个大矩阵。GQA=2、双分量时，每页有4行有效Q。
四页拼接可以组成16行Q及512列K，但不同页的K scale不同，Q也不同：
完整乘法会额外生成`Q_i K_j^T (i != j)`，只有对应页的对角子块需要保留。
其有效乘积占比仍约25%，而完整score临时矩阵会变大。
与现有四次M=16填充乘法相比，分组后的总物理乘法数可以相当，并非必然增加；
潜在收益主要来自合并搬运和交接。若直接导出完整score，字节数由8 KiB变为32 KiB，
需要对角子块提取、P的分块填零及跨页softmax处理，才能控制新增成本。
因此，简单拼页不能作为“已消除M填充浪费”的证据。
多页成组仍可能摊薄同步成本，但需要单独设计子块提取和流水，尚未纳入本次实现。

## 复现

在新结果目录运行同一32K场景的五路对照：

```bash
cd /root/zhang/pspkv-mixed-dual-20261127/source
bash benchmarks/run_pspkv_mixed_opt.sh \
  --card 2 --run-dir /root/zhang/pspkv-dual-repeat \
  --previous-library /root/zhang/pspkv-mixed-stream-20261127/assets/libpspkv-mixed-cube.so \
  --previous-optimization stream_resident --optimization dual_resident \
  --shapes 1x32768 --rounds 3
```

加入`--model-splits 5`可运行均衡划分的完整对照；使用新的结果目录保存每组实验。
仅使用空闲卡，脚本不会停止其他任务。具体精度和性能结论以报告、JSON及库哈希为准。

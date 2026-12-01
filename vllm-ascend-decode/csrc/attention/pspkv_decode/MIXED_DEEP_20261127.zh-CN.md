# 深流水与逐阶段计时实现说明

本轮继续优化双 Vector / Cube 混合 decode。旧版本和旧测试目录保留，
正式新预设为 `deep`（3999），显式选择，不修改全局默认。
实测数据和结论见 [性能报告](MIXED_DEEP_REPORT_20261127.zh-CN.md)。

| 文件 | 本轮修改 |
|---|---|
| [mixed_cube_dual.h](mixed_cube_dual.h) | 移动 AIV1 的 PV 等待位置，补齐单页与多页排空 |
| [mixed_cube.asc](mixed_cube.asc)、[mixed_cube_stream.h](mixed_cube_stream.h) | 新预设与 AIV0/AIC 阶段计时接入，保留 Cube 页顺序 |
| [mixed_cube_timing.h](mixed_cube_timing.h) | 独立计数区、周期记录和事件采样 |
| [pspkv_mixed.py](../../../vllm_ascend/ops/pspkv_mixed.py) | 预设、固定 workspace 检查及显式诊断读取 |
| [两页原型](mixed_cube_pair_probe.asc)、[原型测试](../../../benchmarks/bench_pspkv_pair_layout.py) | 对角 score 导出、block-diagonal P、独立正确性和性能比较 |
| [阶段分析工具](../../../benchmarks/summarize_pspkv_mixed_stages.py) | 从原始计数输出 JSON、CSV 和 SVG |

## 1. AIV1 提前准备 Q，而非改变 attention 数学

Cube 的页顺序保持：

```text
QK0, QK1, PV0, QK2, PV1, QK3, PV2, ..., PVlast
```

旧双 Vector 实现在准备 Q1 后等待 PV0，随后才准备 Q2。
`deep` 将这次等待移到 Q2 准备完成以后，使 Q2 的编码和发布有机会与 PV0 重叠。
所以准确的重叠是 `Q_{i+2}` 与 `PV_i`；`Q_{i+1}` 已在该轮 PV 之前被 Cube 使用。

| AIV1 行为 | dual_resident / 1951 | deep / 3999 |
|---|---|---|
| 等待上一页 score | 是 | 是 |
| 准备并发布当前 Q、scale、页控制 | 是 | 是 |
| 确认上一页 P-ready 前 | 已等待上一页 PV | 等待前前页 PV |
| 确认上一页 P-ready 后 | 立即等待上一页 PV | 继续等 score 并准备下一 Q |
| 排空 | 等最后 score / PV | 先消费倒数第二页 PV，再确认最后 P / 等最后 PV |

保留了重要的同步条件：**上一个 PV 完成后，才允许确认下一个 P-ready**。
两个 AIV 都参与 mode-2 flag，若直接删除等待，可能将不同页的两个确认配成同一个 flag。
新排空分支还区分 0 页、1 页和多页，防止多消费一个 PV flag。

继续使用既有两个 relay 槽：AIV0 已读取 page i 的 score 和 relay，才能发布 Q_{i+1} 的另一半 ready；
AIV1 又必须等待 QK_{i+1} 的 score，才准备并覆盖 page i 槽位为 page i+2。
共用 Q、P、score、result 桥接区的生命周期与 Cube 顺序一致。

未改变 KV NMSE、独立 K/V scale、Q/P 选择门限、单/双分量选择、FP16 回退或 online softmax 的顺序。
未新增 host `.item()`、CPU 元数据更新、op 参数或正式路径 workspace 分配。

## 2. 单独的阶段计时

`dual_trace`（6047）与 `deep_trace`（8095）是**诊断预设**。
在固定 2 MiB scratch 尾部增加三个 actor 各自独占的计时记录，不改变正式路径 scratch 大小。

- trace 起点：`1,873,280` byte。
- 每核 AIV0、AIV1、AIC 各 96 个 int64（768 byte），最多 20 核。
- trace 末尾：`1,919,360` byte，小于 `2,097,152`。
- AIV 的计数器在自己的 UB 内累加，结束时一次写 GM。
- AIC 没有 AIV UB，诊断计数器走独占 GM / Scalar DCache，结束时 flush。
- 头部包含 magic、预设、actor 和 core，CPU 读取时拒绝缺失、陈旧或不匹配的记录。
- 每阶段记录次数、总周期、最大周期；额外采样每核第一个 job 的前八页事件。

计时使用 A2 `GetSystemCycle()`，系统时钟为 50 MHz，周期数除 50 转微秒；
不是用 AI Core 运行频率换算。
参考 [CANN GetSystemCycle 文档](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0282.html)。

计时前后有额外完成屏障，AIC 还有标量记账，**会扰动并行关系**。
阶段统计只能用于带插桩路径定位，不能当作原始路径的精确耗时占比。
不同核、不同 actor 的时间重叠，不能将占比相加当作请求总时间。
正式性能只使用不带 trace 的 `deep`、旧 `dual_resident` 和原生路径。

| Actor | 主要阶段 |
|---|---|
| AIV0 | 等 score、读 relay、恢复 score、softmax、编码 P、发布 P、等 PV、恢复 PV、写 partial |
| AIV1 | 等 score、准备 Q、发布 relay、等 PV |
| AIC | 等 Q、QK 与后续预取、等 P、PV |

`qk_and_prefetch` 包含 K/V 预取，不是纯 Mmad 指令时间。
SVG 时间线也来自这份诊断采样，不代表完整生产请求。

## 3. M=16 与两页布局原型

新增独立 `mixed_cube_pair_probe.asc` 和 `bench_pspkv_pair_layout.py`，
使用独立 `pspkv_pair_probe` namespace 与动态库，不接入正式 attention 或 vLLM 路由。
它在真实 Cube 上比较两页分别计算与两页合并计算：

- Q 沿 M 拼接，K 沿 N 拼接，一次 QK。
- Fixpipe 只导出两个有效的对角 score 块。
- P 使用 block-diagonal 布局，V 沿 K 拼接，一次 PV；保留各页独立结果。
- K/V 每路各执行两次独立页 DMA，避免将合并版本一次连续搬运的收益冒充布局收益。
- 检查 FP16 / INT8 累加结果、不同有效行数和 Graph replay 输入更新。
- 测试输入更新完成后再 replay，独立验证打包 Q/P；此同步在计时区间外，未加入正式 decode。

输入物理页仍是 dense 合成 fixture，未覆盖随机页表、混合格式或尾页。

**它不是完整 attention**：Q/P 编码、softmax、精度选择、页表、P 打包和跨核握手在两路计时中均不包含。
P 打包在计时前，报告明确列出额外 P 输入字节；
原型两路在空闲 NPU3 上运行，正式模型对照保持同一 NPU2，不跨卡拼接比较。
不能将该原型的耗时变化称作 attention 或模型提速。

简单两页拼接无法消除所有无效 MAC。例如每页 4 行时：

| 项目 | 两次单页 | 一次两页 |
|---|---:|---:|
| QK 物理 MAC | 2 × 16 × 128 × 128 | 16 × 256 × 128 |
| PV 物理 MAC | 2 × 16 × 128 × 128 | 16 × 128 × 256 |
| 两阶段有效 MAC | 262,144 | 262,144 |
| 两阶段物理 MAC | 1,048,576 | 1,048,576 |
| INT8 P 输入 | 1,024 byte | 2,048 byte |
| 对角 score 输出 | 4,096 byte | 4,096 byte |

两页版本的空行变成了跨页无效乘积，物理 MAC 未减少。
可能的收益来自更少的调用和更大的搬运块；还必须抵消额外 P 打包。
因此不能因为 M 行看似填满就宣称提高了有效计算利用率，更不能宣称这一问题已全面解决。

## 4. 复现

服务器隔离目录：`/root/zhang/pspkv-mixed-deep-20261127`。
源代码与旧测试目录隔离；旧动态库 SHA256 为
`0c67b4878c2a9c2d0864e767fc515a4f9d88607917a30ccd4e1f2387b6150f5a`。
只使用空闲卡；启动器检测到占用会退出，不会终止其他任务。

按已有镜像和 uv 环境编译，然后进行完整模型五路对照：

```bash
cd /root/zhang/pspkv-mixed-deep-20261127/source
RUN=/root/zhang/pspkv-mixed-deep-repro-$(date +%Y%m%d-%H%M%S)
bash benchmarks/run_pspkv_mixed_opt.sh \
  --card 2 --run-dir "$RUN" --optimization deep \
  --previous-optimization dual_resident \
  --previous-library /root/zhang/pspkv-mixed-dual-20261127/assets/libpspkv-mixed-cube.so \
  --phase all --rounds 3 --output-tokens 32
```

本轮完整 paired INT8 验证还显式运行了：

```bash
bash benchmarks/run_pspkv_mixed_cube.sh \
  --card 2 --run-dir /root/zhang/pspkv-mixed-deep-20261127 verify \
  --optimized --int8-pair --output /results/verify-repro.json
```

阶段诊断必须分开运行，在已编译库且卡空闲时：

```bash
bash benchmarks/run_pspkv_mixed_cube.sh \
  --card 2 --run-dir /root/zhang/pspkv-mixed-deep-20261127 kernel \
  --kv-heads 8 --group 2 --kv-nmse 4.5e-5 \
  --q-nmse 1e-4 --p-nmse 1e-4 --int8-pair --int8-pv \
  --optimizations dual_trace,deep_trace --shapes 1x32768,8x32768 \
  --rounds 2 --iterations 1 --output /results/stage-repro.json
```

在本地外层 `vllm-pspkv` 项目根目录，用其 uv 虚拟环境解析取回的诊断 JSON，无需 NPU：

```bash
.venv/bin/python vllm-ascend-decode/benchmarks/summarize_pspkv_mixed_stages.py stage-repro.json \
  --output stage-summary.json
```

它输出分 actor 的 JSON、CSV 和各场景的 SVG 时间线。

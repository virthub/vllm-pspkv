# 四页 decode producer：实现与复现

本轮从已验证的 `group2_direct_exchange=14217119` 继续优化 decode。
新增四页完整 attention，保留两页实现作为独立对照；prefill writer、native prefill、
KV/Q/P 的误差预算和 paired INT8 编码公式均沿用上一轮。
结果见 [完整模型、逆序与质量报告](MIXED_QUAD_REPORT_20261129.zh-CN.md)。

## 实现范围

新增三个头文件：`mixed_cube_quad_worker.h` 管理 Cube/L1 流水，
`mixed_cube_quad_query.h` 负责 AIV1 的 Q 准备，`mixed_cube_quad.h` 负责
AIV0 的逐页 softmax、P 编码、PV 恢复与输出累积。
这些头文件由 `mixed_cube.asc` 的显式 specialization 调用。

四页路径仅在 GQA group ≤ 2 且启用 INT8 QK 或 PV 时选择；其他情况继续调用
`MixedGroupedCube<14217119>`。因此同版 FP16 control 使用已验证的两页实现，
不能把它描述成“四页 FP16 attention”。原有 preset 和全局默认保持原来的含义。

每个 split 按四页分组。完整 INT8 组的 Q/P 编码可一次处理最多八个 GQA 行，
但每页仍使用自己的 K/V scale、Q/P 误差判定和 online-softmax 状态转换。
两页或三页的最后一组也可以合并 INT8 矩阵；不足四页的 Q/P 编码沿用逐页过程。
FP16 页或严格误差预算拒绝后的 FP16 计算按页执行，保持 L0B 容量约束。

## 缓冲与同步

- `group4_prefetch` 的 K0/K1/V0/V1 四个 L1 bank 各为 128 KiB，合计 512 KiB。
  A1 借用已经消费的 K bank；不再额外分配独立 A1。QK、PV 和下一组 K 预取的
  bank 生命周期不同，复用前继续保留 MTE1/MTE2、M/MTE1 等事件保护。
- L0B 固定为 64 KiB，容纳 512×128 INT8；FP16 每次只处理一页。
  每次物理 M 仍为 16，四页合并没有降低处理同样历史长度的物理 MAC 总量。
- QK 默认只写回每页的有效对角块。矩形写回的 `group4_rect` 也经过对照，
  但更大的 GM 写回抵消了一部分减少 Fixpipe 调用的收益。
- 两个 704 字节 query-relay 槽继续交错使用，每个槽放四份 128 字节页头，
  最后 64 字节页组诊断放在偏移 512。旧的按页 control 不用于正常 relay 路径；
  严格 P guard 的动态路由仍保留。
- 每 core 的 GM bridge 为 384 KiB；总 scratch 从每层 6 MiB 增至 10 MiB。
  Qwen3-1.7B 的 28 层增加 112 MiB scratch。KV 池预算保持对照值，
  不能把压缩 payload 的减少直接算成调度器可用容量增加。
- AIV0 的大 FP32 暂存降为 64 token；仅在 staged V 路径分两块转换，保持原来的
  INT8→FP16→FP32→乘 scale→FP16 顺序。Q/P 编码、softmax 和累积顺序不变。

Cube 继续采用 QK0、QK1、PV0、QK2、PV1 的交错顺序；AIV0 按原页顺序更新
softmax，并按同样顺序将 alpha 应用于 acc。这里没有采用新的近似倒数，
没有放宽精度预算，也没有把反量化后的整段历史 KV 放回 GM。

## 显式选项

| preset | flags | V 缓冲 | QK 写回 | 事件策略 |
|---|---:|---|---|---|
| group4 | 22605727 | 单 bank，无 V 预取 | 对角块 | 保留原有完整 drain |
| group4_prefetch | 56160159 | 双 bank，借用已消费 K bank 作 A1 | 对角块 | 保留原有完整 drain |
| group4_rect | 64548767 | 双 bank | 矩形 | 保留原有完整 drain |
| group4_events | 64679839 | 双 bank | 矩形 | 同质 INT8 组减少部分完整 drain |

算子筛选在固定 B1/32K、split=5 与 B8/32K、split=8 上选择
`group4_prefetch`。完整模型收益、短输入限制以及与原生的差距以报告为准。

## 复现

使用空闲的 910B3，在既有 uv 管理的 NPU 环境中运行。下面的 run-dir 必须是
新目录，编译和脚本不会安装或替换共享 vLLM/Ascend 插件。

```bash
cd /root/zhang/pspkv-quad-20261129/source
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir /root/zhang/pspkv-quad-reproduce build
bash benchmarks/run_pspkv_mixed_cube.sh --card 4 --run-dir /root/zhang/pspkv-quad-reproduce kernel \
  --kv-heads 8 --group 2 --splits 5 --kv-nmse 4.5e-5 --q-nmse 1e-4 --p-nmse 1e-4 \
  --int8-pair --int8-pv --optimizations group2_direct_exchange,group4,group4_prefetch,group4_rect,group4_events \
  --shapes 1x32768,8x32768 --rounds 5 --iterations 10
```

完整模型采用 FP16 权重的 Qwen3-1.7B、TP=1、Graph decode、native prefill、
直接 writer、KV NMSE=5e-5、Q/P NMSE=1e-4。对照库来自上一轮独立二进制，
而不是在新库中仅切换一个选项。运行脚本、全部参数和原始结果归档在
[results/mixed-quad-20261129](results/mixed-quad-20261129/)。

协议和图接入 CPU 测试可以直接通过 `.venv/bin/python` 执行相应 unittest 文件。
NPU 校验入口是 `verify_pspkv_group.py`（`--baseline group2_direct_exchange --bitwise`）、
`verify_pspkv_group_pipeline.py` 与 `verify_pspkv_mixed_cube.py --optimized --int8-pair`。
四页 scratch 边界 fixture 会实际执行 INT8 路径，并覆盖 41 页和超过 20 core 的 job 轮转。

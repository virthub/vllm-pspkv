# 四页 decode：恢复、softmax 与控制批处理

本轮从 `group4_prefetch=56160159` 继续优化 decode producer，固定 B1/32K
split=5、B8/32K split=8，没有进行 split 扫描。精度预算、paired INT8
payload 编码、native prefill 和 direct writer 沿用上一轮。

## 主要改动

`mixed_cube_quad.h` 将合并 QK/PV 的有效结果紧凑写回并一次读取、转换，
向量恢复覆盖四页的有效行；每页仍使用自己的 Q/P/K/V scale。
这里将分散的读取和转换合为批处理，并非将有效结果的总字节数减少四倍。
QK 在原始结果读入 UB 后释放下一组 query 的握手，保留与恢复阶段的重叠。
逐页 high/low 相加、V scale、alpha 和 acc 更新继续采用原来的顺序。

新增 `mixed_cube_quad_softmax.h`。四个完整 INT8 页的独立 Max、减法、Exp
和 Sum 可以批量执行；各页使用的 prefix maximum 仍按原页顺序计算。
分母依次执行原来的 `old_sum * alpha + page_sum`，acc 也逐页更新，
没有将 online softmax 改成不同的归约公式。非完整组、混合格式和严格 guard
继续走原路径。新增 NPU prefix stress 覆盖逐页峰值升降、极小概率、跨组
状态、尾页和 Graph 重放长度变化。

`mixed_cube_quad_query.h` 在原有四份 relay 页头之外，向 704 字节槽内
偏移 576 写入一条 64 字节 Cube 指令。它包含四个 offset 与四个 mode；
Cube 通过一次 cache-line invalidation 读取。原页头、严格 P guard 控制、
跨核发布顺序不变。**入口的整段 GM cache invalidation 继续保留**，
因为 Graph replay 还会改变长度、页表和格式，不能仅根据 relay 改动删除。

## 对照实验

P bridge 压缩只传每页有效块，在 Cube 的 L1 中通过 `Fill` 清零后做
ND2NZ scatter。另一个选项将 A1 放在 INT8 K bank 的空闲上半区，
尝试跨组保留 P 的非对角零块；加载 FP16 K、staged K 或串行 PV 时失效。
这些路径均需实际 L1 初始化，不能依赖 GM scratch 的初始内容。
减少 P payload 本身未测出稳定收益，额外 scatter/DMA 抵消了节省。

Q/P guard 的实验将原 FP32 certificate 公式向量化，并复用每行 bound，
避免两处重复 Scalar 除法。payload 编码、1.01 margin 和原预算不变；
阈值附近继续计算原 Scalar 公式，失败时仍测实际 NMSE。
该选项没有测出稳定的额外收益，因此不作为推荐组合。

## 选项与兼容性

| preset | flags | 内容 |
|---|---:|---|
| group4_pbridge | 123269023 | 压缩 P bridge |
| group4_restore | 190377887 | 批量 QK/PV 恢复 |
| group4_bridge_restore | 257486751 | 恢复 + P bridge |
| group4_resident | 525922207 | 恢复 + P bridge + L1 零块驻留 |
| group4_softmax | 727248799 | 恢复 + 按原顺序的批量 softmax |
| group4_softmax_bridge | 794357663 | softmax + P bridge |
| group4_softmax_resident | 1062793119 | softmax + P bridge + L1 零块驻留 |
| group4_guard | 729345951 | softmax + 向量 certificate |
| group4_command | 1800990623 | softmax + 64 字节 Cube 指令 |
| group4_fused | 1803087775 | softmax + 向量 certificate + Cube 指令 |

新选项仅用于已支持的四页路径：GQA ≤ 2 且启用 INT8 QK 或 PV。
其余情况，特别是同版自定义 FP16 control，仍分派到两页
`MixedGroupedCube<14217119>`。每层 scratch 维持 10 MiB，未增加 KV 池预算。
没有更改全局默认或共享环境的安装包。

## 复现入口

使用已有 uv 管理的 Ascend 环境与一张空闲 910B3。编译与模型测试通过隔离
source mount 执行。固定 split 的模型比较示例：

```bash
bash benchmarks/run_pspkv_mixed_opt.sh --card 1 --run-dir /root/zhang/pspkv-pbridge-reproduce \
  --phase model --skip-build --previous-library /path/to/previous-99667f9d.so \
  --previous-optimization group4_prefetch --optimization group4_command \
  --prefill-writer direct --model-splits 5 --shapes 1x32768 --rounds 3 \
  --variants native,previous_int8,optimized_fp16,optimized_int8
```

`--skip-build` 前需将编译的新库放在 run-dir 的 `assets/libpspkv-mixed-cube.so`。
B8 采用 `--model-splits 8 --shapes 8x32768`。
数值与重放入口为 `verify_pspkv_group.py --baseline group4_prefetch --bitwise`、
`verify_pspkv_group_pipeline.py`、`verify_pspkv_quad_prefix.py` 和
`verify_pspkv_mixed_cube.py --optimized --int8-pair`。

最终性能、验证结果和使用限制见 [测试报告](MIXED_PBRIDGE_REPORT_20261129.zh-CN.md)。

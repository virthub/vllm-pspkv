# 四页 decode：INT8 缓冲、V 读取与 QK 交换

本轮以 `group4_command=1800990623` 和独立旧库 `91163223…` 为基线，
继续优化完整 decode producer。B1/32K 固定 split=5，B8/32K 固定 split=8，
没有扫描 split。KV 预算、Q/P paired INT8 编码、online softmax 页顺序、
native prefill 与 direct writer 保持原配置。

## V 转置读取

原先 `QuadLoadValue` 沿 token block 循环，512 tokens 时发出 16 次
`LoadDataWithTranspose`。新路径沿四个 channel block 循环，把 token
block 合并到指令的 repeat 中，只需四次调用。

这里使用 V1 `LoadData2dTransposeParams`：`srcStride=1`、
`repeatTimes=tokens/32`、`dstGap=7`、`dstFracGap=0`。
`dstGap` 以 512 字节为单位。GM 中的 KV 格式、per-channel scale、
writer 和 Cube 输入矩阵的数值不变。

独立 NPU primitive 对 128/256/384/512 tokens、紧凑/512-token L1 stride
及四个 seed 检查两种 loader，56 项均与 CPU INT32 matmul 完全一致。

## 独立 A1 与预取实验

原路径的四个 K/V bank 各占 128 KiB，INT8 实际只使用各自的 64 KiB；
Q/P 借用已经消费的 K bank。新选项把 INT8 K/V bank 缩至 64 KiB，
为 Q、P 分别保留 8 KiB 独立 A1。双缓冲占用 272 KiB，三级缓冲占用
400 KiB，均在 512 KiB L1 内。

混合页、严格 guard 拒绝或 FP16 页使用原来的逐页计算。紧凑 bank 内
按页重载，包括同组尚未计算的 INT8 页，避免较宽 FP16 数据覆盖预取内容。
三级缓冲在当前 MTE2→MTE1 完成后预取后两组的 K，元数据也按三个槽分离；
原来的两个 query relay 槽与 QK/PV 消费顺序不变。

`pipe` 选项只在独立 A1 和显式事件路径中省略合并 PV 尾部的
FIX→MTE2 等待；FIX→M、M→MTE1、MTE1→MTE2 与跨核 GM 发布仍然保留。
混合页继续使用完整等待。入口保护长度、页表和格式重放的整段 cache
invalidation 保留。

单独增加 bank 或预取深度没有测出稳定收益。三级缓冲和省略该等待也
没有成为最终选择，相关开关用于保留可复现的消融。

## QK 批量写回

在 L1 中按 16-token block 交错排列四页 K，Cube 的矩阵尺寸保持不变。
四个有效对角块可作为八个 64-column 小矩阵，用一次
`FixpipeParamsV220` 写回：`ndNum=8`、`srcNdStride=4`、
`dstNdStride=rows*64`。SDK 中 source ND stride 以 1024 字节为单位，
destination ND stride 以输出元素为单位。

AIV 读取相同的有效 INT32 字节数，在 UB 中 Gather 回原来的
`[page,row,token]` 顺序，再执行原来的 scale 恢复和 high/low 相加。
没有扩大矩阵、增加无效 GM score 写入或合并不同页的 scale。
索引只在每次 kernel 启动时构造一次，新增 8 KiB UB。

**此交换只在 GQA=2 启用。** 独立实验中，GQA=1 的完整 K 重排矩阵正确，
但该 strided Fixpipe 的行布局未通过 CPU 对照；四个失败 seed 的结果保留。
GQA=1 继续使用原 K 布局和四次写回。Qwen3-1.7B 的 16 Q heads / 8 KV
heads 属于已验证的 GQA=2。

## 选项和复现

Quad 模板和 host 分派使用 `uint64_t`，Torch op 已有的 `int` 参数仍为
INT64；旧路径的 32 位模板继续使用原值。新功能位为：

| 功能 | bit | 代表 preset |
|---|---:|---|
| 独立 Q/P A1、紧凑 INT8 K/V bank | 31 | `group4_banks` |
| 三级 K/V bank | 32 | `group4_ring` |
| 四次 V 转置读取 | 33 | `group4_value` |
| 独立 A1 下选择性减少 FIX 等待 | 34 | `group4_banks_pipe` |
| GQA=2 K 重排及 QK 批量写回 | 35 | `group4_exchange` |

本轮固定工作负载三轮审计选择
`group4_exchange_banks_events_value=46898278303`。
它包含独立 A1、原有显式事件、V loader 和 QK exchange，使用双缓冲。
该选择用于本轮验证，不代表已确认完整请求有稳定收益。
其余组合及逐轮结果见 `results/mixed-ring-20261129/diagnostics/selection.json`。
所有 19 个新 preset 均通过完整数值和重放验证。

非 Quad 配置沿用原分派，包括同版自定义 FP16 control；每层 scratch 仍是
10 MiB。新选项显式启用，未改变共享安装包或全局默认。

```bash
bash benchmarks/run_pspkv_mixed_opt.sh --card 7 --run-dir /path/to/isolated-run \
  --phase model --skip-build --previous-library /path/to/previous-91163223.so \
  --previous-optimization group4_command \
  --optimization group4_exchange_banks_events_value --prefill-writer direct \
  --model-splits 5 --shapes 1x32768 --rounds 3 \
  --variants native,previous_int8,optimized_fp16,optimized_int8
```

先在空闲 910B3、已有 uv 管理的 Ascend 环境中编译，并将新库放到
run-dir 的 `assets/libpspkv-mixed-cube.so`。B8 使用 `--model-splits 8`
和 `--shapes 8x32768`。完整复现脚本和源快照随结果保存。

整模型收益、原生差距及质量范围见
[测试报告](MIXED_RING_REPORT_20261129.zh-CN.md)。

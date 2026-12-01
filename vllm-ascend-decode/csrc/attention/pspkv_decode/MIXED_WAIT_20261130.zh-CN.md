# Quad 等待计时：本地实现，等待 NPU 校准

截至 2026-11-30 13:10 UTC，本轮完成诊断代码和 CPU 检查，尚未在 NPU
编译或运行。因此没有新的等待占比、性能收益或超过原生 FP16 的结论。
现有已验证版本仍以 [上一轮报告](MIXED_CODEC_REPORT_20261130.zh-CN.md)为准。

## 访问阻塞

SSH 跳板机可以正常认证，但跳板机到 `100.127.0.22:22022` 的 TCP 连接超时。
只读检查发现跳板机的 `aTrustVNIC` 为 `Disconnected`，目标地址走普通网关
`192.168.9.1`，没有 VPN 路由。已请求恢复 VPN；未重启共享网络服务。
本轮未申请 NPU、启动 worker 或修改远程部署。

## 已实现的诊断入口

保留当前 `group4_fixed2_vscale_batch_unity`，flags `61619549433759`。
参考独立库 `libpspkv-codec-r4.so` 的 SHA256 为
`dac4dda1e7e14f099cde355a43e5a12ac37376a0586f00f7f54482a3e14f1746`。

| 新入口 | Flags | 用途 |
| --- | ---: | --- |
| `group4_wait_trace` | 61619549437855 | 原有同步边界上的 Scalar 时间戳，不新增 PIPE_ALL |
| `group4_wait_fenced` | 131988293615519 | 等待后增加 MTE2→Scalar fence 的校准对照 |

这些入口显式启用，不改变默认 compute policy 或 high/low 编码。
仅支持 GQA 1/2，且至少请求 INT8 QK/PV 之一。纯 FP16 和 GQA>2 会调度到
另一种未插桩内核，现已在 Python/C++ 入口明确拒绝这类 trace 配置。
完整 attention benchmark 为新 trace 跳过不适用的纯 FP16 同版对照，
仍保留未插桩基线和原生 FIA 对照。

`mixed_cube_quad_timing.h` 为 AIV0、AIV1、AIC 分别记录分段计数及首个 job
前八组的事件，使用现有 scratch 中各自独立的 768-byte 区域，不增加 UB 分配。
Python 解析器检查 magic、flags、actor/core 和时间区间，拒绝旧记录或非法计数。
修改包含 C++ 白名单、64-bit 模板分发、Python policy、模型 CLI、shell 校验与
来源哈希采集入口。
模型结果校验器将这些诊断配置标记为 `instrumented_pipeline`，保留计时数据，
但不允许据此报告优化加速。

## 必须区分的两个就绪来源

当前 Quad 的握手不是单独的 Q-ready/P-ready：

- Cube 等待 flag 0：AIV1 发布 Q，AIV0 释放下一组 score 缓冲。
- Cube 等待 flag 2：AIV0 发布 P，AIV1 释放 query/relay 相关协议。
- Cube 发布 flag 1/3：分别供 Vector 消费 QK/PV 结果。

因此 `wait_q_and_score_buffer` 不能全部归为 Q 量化，
`wait_p_and_query_protocol` 也不能全部归为 P 编码。
事件数组带有每种 actor 各自的字段名，发布时刻代表 Scalar 发出 flag 的时刻，
不能无条件当作目标管线已完成。

## 校准与性能验证顺序

`mixed_cube_wait_probe.asc` 单独延迟 AIV1，让 AIV0 立即发布同一 flag，
检查 AIC 的等待区间是否随延迟增长。比较自然时间戳、MTE2→Scalar fence
和 PIPE_ALL 三种方式，覆盖 1/20 个 Cube、五种延迟、每项九次重复。
Python 校准器保留原始 tick 和样本，检查当前模式/延迟标记并拒绝未写入记录。
只有两种核心数的延迟响应均在 0.8–1.2，才标记相应 AIC 计时方式通过。
本 probe 不校准 AIV 等待，不进行 attention，也不是加速结果。

若自然 Scalar 读数仅测到发指令开销，应报告未验证，不能宣称 Cube 没有等待。
有 fence 的对照改变了调度与重叠，也不能代替自然流水的等待占比。
所有插桩仍有计数开销，需独立比较旧 R4 二进制、新库未插桩基线及两个诊断入口。
跨核心、跨 actor 的分段时间有重叠，不能直接相加得到串行耗时占比。

本地任务目录 `.tmp_mixed_wait_20261130/` 保存修改前 47 文件快照、差异、
测试日志及准备好的 `calibrate-and-trace.sh`。该脚本尚未执行：恢复连接后先
检查空闲卡，再创建本任务隔离的 source/assets/results 和自有 worker，验证
源码及旧库哈希，然后执行 probe、编译、逐位对照、Graph 重放和前缀检查。

B1/32K 固定 split=5，B8/32K 固定 split=8；KV NMSE=5e-5，Q/P NMSE=1e-4。
不做 split 扫描。拿到可靠时序后，再优化暴露在关键路径上的生产或握手步骤，
最后重新验证完整模型、原生 FP16 对照及原有质量门限。

## 本地验证范围

46 项 CPU 测试通过：22 项 protocol、8 项 benchmark 有效性和 16 项报告回归，
覆盖入口一致性、trace 适用范围、旧记录拒绝、事件字段解析和插桩结果限制。
8 个修改的 Python 文件通过 Ruff 检查与格式检查，两个 shell 入口通过语法检查。
完整命令与退出码存于
任务目录。CPU 结果不证明 Ascend C 编译、NPU 数值或同步行为正确。
当前新增的 NPU 代码需要实际 CANN/910B 验证后才能采用。

# Decode V scale 直读和预取消融（2026-11-27）

本轮只改变 decode 每页 V scale 的传输，不改变量化公式、精度选择、
误差门限、prefill attention、模型权重或原生 FP16 路径。
实测与负结果见 [完整报告](MIXED_VSCALE_REPORT_20261127.zh-CN.md)。

## 修改内容

原 `deep` 路径中，AIV1 为每个 INT8 page/head 读取 128 个 FP32 V scale，
写入 512B GM relay；AIV0 等待该页 score 后，再从 relay 读取。

新路径保留原始 scale 张量及其地址，使用现有 128B relay header 的空闲
第 6 个 int64 字段传递经过校验的 `physical_page/head * 128` 索引。
AIV0 直接将对应 V scale 搬入已有 UB buffer，随后按原公式计算。
没有增加算子参数、workspace、跨核 flag、设备到主机同步或 graph replay 分配。

| preset | 标志值 | V scale 路径 | 相对 deep 的逻辑 GM 请求减少量 |
| --- | ---: | --- | ---: |
| `deep` | 3999 | AIV1 读原张量 → 写 relay → AIV0 读 relay | — |
| `vscale` | 12191 | AIV0 直接读原张量 | 每 INT8 page/head 1024B |
| `vscale_warm` | 28575 | AIV1 提前读原张量；AIV0 直接读原张量；不写 relay | 每 INT8 page/head 512B |
| `vscale_trace` | 16287 | 直读加逐阶段诊断 | 不用于正式性能结论 |
| `vscale_warm_trace` | 32671 | 预取直读加逐阶段诊断 | 不用于正式性能结论 |

上述是代码发出的逻辑 GM 请求，**不是实测 HBM 流量**。
原 relay 可能命中缓存；预取也不保证 AIV0 一定命中 L2。
直接删传输会把 source read 移到 AIV0 临界路径，可能更慢。
因此同时保留旧 preset 和预取消融，不自动替换默认配置。

## 代码位置

- `mixed_cube_stream.h`：校验 page/head、保存 `scale_index`，可选提前读取 scale。
- `mixed_cube_dual.h`：不再写 V scale relay；发布索引；原同步协议保持一致。
- `mixed_cube.asc`：AIV0 从原始 scale tensor 读取；新增编译期约束和 host allowlist。
- `vllm_ascend/ops/pspkv_mixed.py`：显式 preset；原精度策略和诊断结构保持一致。
- `benchmarks/verify_pspkv_vscale.py`：Graph 重放、scale 更新、物理页复用与 relay 毒化验证。
- `benchmarks/run_pspkv_mixed_opt.sh`：显式指定 `--prefill-writer direct`，确保新旧自制路径一致。

scale 是**当前层、当前物理页、当前 KV head 的数据**，没有跨层复用。
只复用原张量地址及索引协议。新页从 FP16 tail 重封为 INT8、物理页复用和
K/V scale 更新均经过重放验证；非法页仍在搬运前拒绝。

## 正确性验证方法

独立验证器将 relay 中所有 40 个 V scale 槽位填成 `0xFF`（FP32 NaN），
再重放新 kernel。检查输出和 LSE 与旧 `deep` 逐位一致，诊断无错误，
且整片 V scale relay 保持 `0xFF`。
同时更新 K scale、V scale、block table、FP16/INT8 页状态，验证 replay
读取当前数据；fixture 更新后的同步在计时外，不引入生产热路径。
完整矩阵验证另对照参考 attention，覆盖 GQA、尾页、拒绝量化和越界页。

## 复现

在服务器中进入本轮隔离源码目录，不覆盖旧 `ttft-*` 或其他实验。
先确保选中的卡空闲；脚本不会停止别人的任务。

```bash
cd /root/zhang/pspkv-vscale-warm-20261127/source
bash csrc/attention/pspkv_decode/results/mixed-vscale-20261127/reproduce.sh \
  4 vscale_warm /root/zhang/pspkv-vscale-reproduce-$(date +%Y%m%d-%H%M%S)
```

参数依次为物理卡号、preset、新输出目录、可选旧 `.so` 路径。
旧库 SHA256 必须为 `82abc3e10ee0d9a5bcf001dd3506c779255331a206b12fbd5ea0835da1075d66`。
脚本编译当前源码，运行真卡验证与五路完整模型对照，最后生成
`results/OPT_COMPARISON.md`；退出时仅释放自己创建的 worker。

旧冷直读库和后来加入预取的库分别保存源码快照与 SHA256。
`results/mixed-vscale-20261127/analyze.py` 从保留的原始 JSON/CSV
重新生成对照并核验两次源码版本，不把旧实测错误归属到后改的源码。

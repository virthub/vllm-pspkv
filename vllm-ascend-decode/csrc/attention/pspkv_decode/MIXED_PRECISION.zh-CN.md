# Ascend FP16 / INT8 混合 KV：实现与复现

本版迁移的是逐层、逐物理页、逐 KV head 的 FP16 / INT8 精度选择和完整分页 attention，
不是 NVIDIA FP8/FP4 位格式的直接移植。模型权重和 query 仍为 FP16。
旧固定 INT8 算子、脚本和四模型报告保持独立，参见 [旧报告](MODEL_BENCHMARK.zh-CN.md)。
新实测参见 [混合精度报告](MIXED_REPORT.zh-CN.md)。

## 精度协议

- page=128 token，head dimension=128；format=0 表示 FP16，1 表示有符号 INT8。
- 每层独立决策，每页每 KV head 一个格式；K/V 使用同一格式，但有独立逐 channel scale。
- 未写满页始终保留 FP16。首次写入 offset=0 重置页状态，支持物理 block 回收。
- 页写满后，分别对 K/V 计算 `scale[channel] = max_token(abs(x))/127`，下限为 1e-8。
- `q = round_even(x/scale)`，限制在 [-127,127]；重建 `q*scale`。
- 自适应误差为 `NMSE = sum((x-q*scale)^2)/(sum(x^2)+1e-20)`。
  K 和 V 都满足门限才选择 INT8，否则原始 FP16 内容保持不变。
- 三种策略：始终 FP16；完整页 INT8、尾页 FP16；误差自适应 FP16/INT8。
  默认门限 1e-5 很保守，不保证产生 INT8 页；测试显式使用 1e-4 验证真实混合选择。

这解决了 decode 新页沿用默认 scale、K/V 共用 scale、跨层复用精度决策的问题。
量化误差门限只能约束 KV 重建误差，不能代替语言模型质量评估。

## 设备计算路径

写入 op 在同一 stream 顺序启动页重置、FP16 scatter、完整页选择 kernel。
完整页的 K/V 在 UB 内向量化估计 scale、量化、统计误差，只有通过选择才写 INT8。
因此写入仍有一次 FP16 GM staging，尚未融合 projection/RoPE 或消除全部写入搬运。

读取是完整的自定义 attention：

```text
FP16/INT8 页 + format/offset/scale
 -> UB tile；INT8 转换，K scale 预乘 query，V 按 tile 缩放
 -> Vector QK -> online softmax -> Vector PV
 -> split 的 FP32 部分结果 -> merge -> FP16 output
```

不生成整份历史 FP16 临时页，不调用 vendor attention 进行 decode。
并行粒度为 `(sequence, KV head, split)`，GQA group 1–8，共享 KV tile。
仍使用 Vector，尚未完成 Cube 流水线；split 合并仍经过 GM。
完成页索引和 decode 长度按一次 forward 共享给各层，热路径不逐层读回 scale/format。

## 文件和接入边界

| 文件 | 内容 |
| --- | --- |
| `mixed_kv.asc` | FP16 scatter、页选择、Torch 注册及参数校验 |
| `mixed_attention.asc` | FP16/INT8 混合页的完整 attention 与 merge |
| `vllm_ascend/ops/pspkv_mixed.py` | 格式协议、策略、调用、容量审计、离线 compact snapshot |
| `vllm_ascend/attention/pspkv_mixed.py` | 显式配置/恢复单层 backend，接原生 FP16 KV pool |
| `benchmarks/verify_pspkv_mixed.py` | 真 NPU 数值、策略及页生命周期测试 |
| `benchmarks/bench_pspkv_mixed_vllm.py` | 原生 FP16、同 kernel FP16、INT8、自适应端到端对照 |
| `benchmarks/run_pspkv_mixed.sh` | 独立 Docker 运行，不停止占卡任务 |
| `benchmarks/summarize_pspkv_mixed.py` | 从 JSON 输出延迟、精度和有效数据量表格 |

实验 backend 需要显式 `configure_mixed_attention`，不改变默认 selector 或共享 backend class。
在完整请求之间切换，prefix cache 关闭；不依赖旧 C8 固定 scale 激活补丁。
当前验证范围为 FP16、ND cache、eager、fresh prefill + 单 token decode、D=128。
不支持 serving ACL graph、chunked prefill、prefix cache、CP、KV transfer、滑窗、ALiBi 或 sinks。
不支持 BF16 query，也没有迁移 Basic/Enhanced/BTKV 的 NVIDIA 物理位布局。

## 容量边界

当前 serving 直接复用原生 FP16 pool 的 byte view，按 FP16 最大跨度预留，不另建完整 KV 副本。
INT8 页使用较短有效区间，但调度器 block 数、pool 实际预留大小不会自动改变。
因此应报告有效 payload 降幅，不能宣称进程显存减半或容量翻倍。

`compact_snapshot` 是离线只读压紧功能，有真实可变 byte offset 和更小 arena，已验证 reader 可读。
它不是在线 serving allocator；同时持有原始和压紧副本会增加峰值显存。
在线可变容量管理、block 回收和调度器容量接入仍需后续开发。

## 服务器复现

已同步代码：`/root/zhang/vllm-ascend-pspkv-decode`。
已编译库：`/root/zhang/pspkv-mixed-20261113/assets/libpspkv-mixed.so`。
运行器沿用该服务器已有 image、模型目录和 uv 环境，卡被占用会退出。

```bash
cd /root/zhang/vllm-ascend-pspkv-decode
bash benchmarks/run_pspkv_mixed.sh verify 4 /root/zhang/mixed-verify
bash benchmarks/run_pspkv_mixed.sh model 4 /root/zhang/mixed-model \
  --model /models/Qwen3-1.7B --input 512 --output-tokens 64 \
  --rounds 2 --thresholds 0.00001 0.0001
# 跨 decode 页边界：
bash benchmarks/run_pspkv_mixed.sh model 4 /root/zhang/mixed-boundary \
  --input 135 --output-tokens 192 --rounds 1 \
  --thresholds 0.00001 0.0001 --prompt-kind arithmetic
```

JSON 保存每轮 token、时间和所有层的页精度计数。用有 Python 的 uv 环境打印表格：

```bash
.venv/bin/python benchmarks/summarize_pspkv_mixed.py /root/zhang/mixed-model/benchmark.json
```

需要重新编译时，在已有 CANN/torch_npu Docker 环境中使用 uv Python，参数为：

```bash
/workspace/pspkv-native-build/.venv/bin/python \
  /plugin/csrc/attention/pspkv_decode/build.py \
  /assets/libpspkv-mixed.so --source mixed_kv.asc
```

构建需要把 source 挂到 `/plugin`、可写 assets 挂到 `/assets`；
具体挂载参考运行器，但编译输出目录不能使用它的只读 assets 挂载。

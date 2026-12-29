# 昇腾 910B3 的 Decode 流水和长输出实验

Qwen3-1.7B 使用 FP16 权重，软件为 CANN 9.0、vLLM 0.20.2 和 vLLM-Ascend 0.20.2rc1。输入固定为每请求 32,768 token，页长 128，B1 固定 5 splits、B8 固定 8 splits。PSP-KV 按门限在 FP16 和逐页、每 KV head、每通道 INT8 之间选择，使用原生 FIA prefill、直写 prefill 和 fused decode writer。KV、Q、P 的 NMSE 门限分别为 `5e-5`、`1e-4`、`1e-4`。

## 单层 Decode

下表在同一张 910B3 的卡 3 上采集。设备 producer 各取三个 eager PMU 样本的中位数，Graph attention 单独测 13 轮，包含 PSP-KV 的 merge。Cube 和 Vector 计数器各用自己的设备活动时间作分母。

| 32K 单层 | Producer / µs | Graph attention / µs | Cube MAC 活跃率 | Vector 活跃率 | Cube MTE2 活跃率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 原生 FIA FP16 | 104.78 | 113.10 | 17.1% | 2.3% | 79.6% |
| B1 PSP-KV 优化前 | 152.32 | 167.01 | 3.7% | 26.9% | 23.8% |
| B1 PSP-KV 优化后 | 141.42 | 156.33 | 4.0% | 26.9% | 25.9% |
| B8 原生 FIA FP16 | 1095.24 | 1112.43 | 9.2% | 1.3% | 98.5% |
| B8 PSP-KV 优化前 | 1194.28 | 1222.00 | 3.7% | 26.4% | 39.2% |
| B8 PSP-KV 优化后 | 1076.44 | 1101.65 | 4.1% | 27.0% | 43.8% |

完整单层 attention 相对优化前缩短 6.40% 和 9.85%。相对同轮 FIA，B1 慢 38.22%，B8 快 0.97%。B1、B8 的 MTE2 分别提升 2.1 和 4.6 个百分点，仍未达到原生的活跃率。B8 的 MTE2 活动时间为 456.34 µs，原生为 1046.13 µs。优化减少了 Cube 等待以及 P 的中间搬运。两版 PSP-KV 执行同样的 INT8 矩阵乘法，Cube MAC 活动时间在 B1 和 B8 分别为 5.43 µs 和 43.24 µs。[PMU CSV 和 Graph 原始计时](results/p-publish)

优化前是 `group4_q_publish_row_bounds_q_batch`。选中版本 `group4_p_direct_publish` 让 Q 和 QK score 使用各自的双缓冲。AIV0 把四页的 P 高低分量直接按 Cube 需要的布局写入 GM，并把恢复 PV 用的逐行尺度一次排好。Cube 从更紧凑的 P bridge 批量搬入 L1，已初始化的非对角零块在后续组复用。[Q 缓冲与发布](../../../vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_cube_quad_query.h) · [P 发布](../../../vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_cube_quad.h) · [紧凑 P 的 L1 装载](../../../vllm-ascend-decode/csrc/attention/pspkv_decode/mixed_cube_p_l1.h)

B8 的累计 Cube 等 Q 和 score 缓冲时间按核取中位数，在另一轮插桩中由 695.9 µs 降到 235.6 µs，主要等待移到 P。随后在 P 直发对照中，softmax 加 P 准备由 470.8 降到 404.4 µs，等 P 与输出缓冲协议由 536.1 降到 422.3 µs。K/V 提前取数的候选缩短了 QK 和取数阶段。P 直发在 13 轮中均快于同轮 FIA，B8 每轮少用 6.76–15.23 µs。[双缓冲和提前取数](results/kernel) · [P 直发时钟样本](results/p-publish/traces-b8.json) · [轮换计时](results/p-publish/b8-pmu.json)

普通 INT8、GQA=1、包含 128 个 INT8 与 384 个 FP16 页/head 的混合输入、全 Q 拒收以及严格 P 门限均使用 ACL Graph 验证，与优化前的 attention 输出和 LSE 逐位一致。P 直发在整组满足使用条件时启用。[NPU 验证](results/p-publish)

## 整模型长输出

每个请求完整生成指定数量的 token。每种长度先预热一次，再测三轮取中位数。native-fused 和两个 PSP-KV 版本使用同一个 prefill Q/K RMSNorm + RoPE 融合。B1 在卡 2 同卡复测，B8 在卡 6 同卡测量。多长度复用同一 Graph 配置时按 512 个输出分配上下文。B8 的优化前 128-token 记录来自首轮独立运行，按 128 个输出分配上下文。所有展示的请求均验证了全批 prefill、全部 decode step 的并发数、无抢占和生成 token 一致性。

| Batch | 每请求输出 token | 原生 FP16 | 优化后 PSP-KV | 相对原生减少 | 相对同样启用 prefill 融合的 FP16 减少 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 32 | 1.849 s | 1.776 s | 3.99% | 1.13% |
| B1 | 128 | 2.770 s | 2.614 s | 5.63% | 2.74% |
| B1 | 512 | 6.427 s | 5.997 s | 6.68% | 6.50% |
| B8 | 32 | 14.315 s | 13.617 s | 4.88% | 1.58% |
| B8 | 128 | 18.589 s | 16.999 s | 8.55% | 6.24% |
| B8 | 512 | 36.258 s | 31.287 s | 13.71% | 12.41% |

B8 的 decode 优势在三个输出长度均约 19%。当输出从 32 增到 512 时，原生同融合对照的 decode 占总时延由 10.0% 升到 65.5%。

相对上一版 PSP-KV，512 输出的整模型总耗时在 B1 减少 2.91%，在 B8 减少 5.10%。B8 输出 32 时，decode 缩短 8.36%，实测总时延增加 0.23%，该组 prefill 中位数相差 135 ms。[全部比较和原始样本索引](results/summary.json) · [整模型原始记录](results/model)

B1 卡 5 的部分轮次出现明显时延波动，原生未融合的 512 token 复测中位数仍为 26.35 s，接近前一轮异常值 28.92 s。上表使用卡 2 上完整的同卡复测数据。[卡 5 记录](results/model-card5)

## 复跑

选中预设通过完整 Cube 扩展构建。运行脚本使用 `quay.io/ascend/vllm-ascend:v0.20.2rc1` 镜像。将 `BUILD_ROOT` 指向与镜像匹配的 uv 环境父目录，其中包含 `.venv/bin/python`，将 `MODELS_DIR` 指向包含 `Qwen3-1.7B/` 的目录。选择空闲的 910B3 并指定新的 `RUN`。下面是 B8 的命令。B1 使用 `--batch 1 --splits 5 --kv-bytes 8589934592` 并更换输出文件名。[完整扩展验证](results/full/verify-full.json)

```bash
RUNNER=vllm-ascend-decode/benchmarks/run_pspkv_mixed_cube.sh
device=(--card "$CARD" --run-dir "$RUN" --build-root "$BUILD_ROOT"
        --models-dir "$MODELS_DIR" --cache-dir "$CACHE_DIR")
workload=(--graph --input 32768 --output-tokens 512 --measure-outputs 512 128 32
          --batch 8 --splits 8 --kv-bytes 34359738368 --rounds 3)
mixed=(--engine cube_int8_pair_pv --prefill-writer direct
       --decode-writer fused --kv-policy adaptive)

bash "$RUNNER" "${device[@]}" build
VLLM_CACHE_ROOT=/results/cache-b8-native-stock \
  bash "$RUNNER" "${device[@]}" model "${workload[@]}" --engine native \
    --output '/results/b8-native_stock-o{tokens}.json'
VLLM_CACHE_ROOT=/results/cache-b8-native-fused \
  bash "$RUNNER" "${device[@]}" model-fused "${workload[@]}" --engine native \
    --output '/results/b8-native_fused-o{tokens}.json'
VLLM_CACHE_ROOT=/results/cache-b8-before \
  bash "$RUNNER" "${device[@]}" model-fused "${workload[@]}" "${mixed[@]}" \
    --cube-optimization group4_q_publish_row_bounds_q_batch \
    --output '/results/b8-psp_before-o{tokens}.json'
VLLM_CACHE_ROOT=/results/cache-b8-after \
  bash "$RUNNER" "${device[@]}" model-fused "${workload[@]}" "${mixed[@]}" \
    --cube-optimization group4_p_direct_publish \
    --output '/results/b8-psp_after-o{tokens}.json'
```

可用随附的 PMU CSV 和模型请求记录在 CPU 上重建汇总。

```bash
EXPERIMENT=research/experiments/ascend-cube-overlap-20261228
.venv/bin/python "$EXPERIMENT/analyze.py" "$EXPERIMENT/results" \
  --selected-b1 group4_p_direct_publish --selected-b8 group4_p_direct_publish \
  --output /tmp/pspkv-ascend-cube-overlap-summary.json
```

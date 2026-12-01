# CP 分阶段性能测量

本目录是 `context_parallel_opt` 的独立诊断副本，不修改原来的快速测试或双卡 TTFT 测试。
服务器目录为 `/root/zhang/pspkv-cp-profile-20261105`，扩展从旧 assets 复制，未重新编译。
测量只使用空闲的物理卡 4、7；结果目录必须不存在。

## 推荐运行方式

先测无 profiler 的完整请求，用它报告延迟：

```bash
ROOT=/root/zhang/pspkv-cp-profile-20261105
RUN_DIR="$ROOT/control-$(date +%Y%m%d-%H%M%S)"
PSPKV_CP_CARDS=4,7 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run.sh" \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 2048 --outputs 32 --batch 8 --rounds 2 --warmup-input 2048 \
  --fused-cast --fused-writer > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
```

再使用相同模型与形状，加 `--profile --profile-level communication --profile-stride 8`，
只采样通信。将 level 改成 `sampled` 则采样全部组件；改成 `all` 测全部组件的每一次调用。
每次都应使用新的结果目录，并依次运行。

```bash
RUN_DIR="$ROOT/comm-$(date +%Y%m%d-%H%M%S)"
PSPKV_CP_CARDS=4,7 PSPKV_CP_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run.sh" \
  --model /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B \
  --input 2048 --outputs 32 --batch 8 --rounds 2 --warmup-input 2048 \
  --fused-cast --fused-writer --profile \
  --profile-level communication --profile-stride 8 \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

4B 实验省略 `--model`，使用 `--input 1024 --outputs 16 --batch 8 --warmup-input 1024`。
两种精度使用同一组卡依次执行，每轮反转顺序，权重和 attention 计算仍为严格 FP32。

## 计时含义

- 子模块 hooks 记录 embedding、QKV projection、输出 projection、MLP、归一化和 LM head。
  不给 parent attention/decoder 建相加组件范围，避免重复统计。
- Runtime 记录 KV writer、pack、Cast、prefill attention、KV ring、decode Cube、统计量 all-gather、全局 merge。
- `model_forward` 是嵌套父范围，仅作检查，不参与组件加和。
- prefill 组件比例分母为 TTFT，decode 分母为首 token 之后的 decode 墙钟，整请求分母为 Total。
- 未单独归属的 RoPE、layout、Python 调度空隙、首 token 返回、token broadcast、阶段 barrier/同步等保留在 other，不称为纯计算。
- 通信比例主要覆盖 KV ring 和逐层统计量 all-gather。token broadcast、边界 barrier 不含在这两个主要通信范围内。
- Event 在当前 NPU stream 上记录的范围可能包含 HCCL 等待、其他 rank 的到达差和 host enqueue 间隙。
  它是暴露通信调用范围，不是纯 HCCS wire time，更不是硬件带宽计数器。
- 每 8 次采样一次时，按机会数/样本数外推，属于估计。保持全部 raw 数据，不将估计冒充全量精确计时。
- 全量 hooks/Event 会显著增加 decode 延迟。先比较 profiler 与 control 的墙钟，不能将全量 profile 的耗时作为正式推理性能。

## 汇总

每次运行照常打印 TTFT/prefill/decode/Total 对照，细分数据在 `rank-*.json` 的
`profile_ms`、`profile_counts`、`profile_opportunities`、`profile_host_range_ms`。
Host range 也会包含等待，不能将它与 NPU 时间相加。

将完整结果目录下载到本地统一根目录后：

```bash
.venv/bin/python ascend/context_parallel_profile/analyze.py \
  ascend/results/2026-11-05-cp-profile/raw \
  --output ascend/results/2026-11-05-cp-profile
```

生成 `components.json` 和 `components.csv`，请求延迟按每轮最慢 rank 汇总，组件按两 rank、全部轮次平均，不把两卡耗时相加。
无 profiler 的空范围不代表通信时间为零；不能据其汇总字段零值计算通信收益。

## 本副本新增的 A/B 开关（2026-11-06）

本目录从 `ascend/context_parallel_profile/` 复制，只改 `experiment.py`，默认行为与 profile 版一致。
三个开关默认关闭：

- `--ring-overlap`：prefill 每 hop 先提交 `batch_isend_irecv`，再跑本 hop 的 Cast/attention，最后只 `wait()` 残余；
  communication 采样里 `kv_ring_communication` 因此只统计暴露的残余等待。
- `--stats-fp16`：decode 统计量在 Python 层转 FP16 后 all-gather，再转回 FP32 交给现有 merge。
  实测为负收益（多出 2 个 Cast kernel），仅用于验证载荷效应，不建议开启。
- `--reuse-buffers`：复用 decode 的 statistics/gathered 缓冲。

实测与结论见 `../results/2026-11-06-cp-comm/overlap/REPORT.zh-CN.md`。
远程部署目录 `/root/zhang/pspkv-cp-comm-20261106/overlap-source/`，runner 见
`../results/2026-11-06-cp-comm/overlap/scripts/run_overlap_ab.sh`。

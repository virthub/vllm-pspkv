# 最新 develop GPU 实验：性能归因与 Ascend 对照

分析日期：2026-11-14。只分析新 E15c / E11，不复用已经作废的旧 CUDA reference 数据。
本次工作为本地原始 JSON 重算及源码审计，没有重新运行 GPU/NPU，也没有采集 Nsight。
因此延迟差值是实测，具体硬件瓶颈仍需 profiler 验证。

## 1. 当前证据支持什么

- 新实验确实基于 develop `c2fb80a8bad2b68781ad974d54c27ef7d0ce9128`，不是旧 Ascend checkout。
- 机器是 RTX 5090 D v2，24455 MiB，sm_120；不是 32GB 的标准 RTX 5090。
- 512 token、B=1 时，PSP FP8 比 native eager 总延迟低 10.29%，但比同一 PSP 后端 lossless 慢 2.04%。
- 长上下文下，PSP lossless 自身已经明显落后原生；FP8 转换在这个基础上又增加开销。
- 华为最新混合精度报告也没有证明量化的独立加速：同一 attention 的 FP16 比固定 INT8、自适应 INT8 更快。
- 不能据此否定量化算法，也不能把容量增加当成已有延迟加速；当前实现还没有可靠地把少读 KV 转化为端到端净收益。

## 2. 重新计算后的 NVIDIA 数据

来源：`research/experiments/osdi-v1/results/osdi-v1/E15c/rtx5090d_v2/Qwen3-1.7B/cfg-base-v1/20261114T181354/B0*.json`。
每形状 5 轮，每轮先对请求取中位数，再对 5 轮取中位数；输出 128 token。
下表 B=1，时间秒；括号内为相对 native eager 的延迟降低，负号表示变慢。

| 实际输入 token | native eager | PSP lossless | PSP FP8 E4M3 | PSP 幅值自适应 | FP8 相对 PSP lossless |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.8757 | 0.7699（+12.08%） | 0.7856（+10.29%） | 1.1528（−31.65%） | −2.04% |
| 8192 | 0.8928 | 0.8624（+3.41%） | 0.9288（−4.03%） | 1.5353（−71.96%） | −7.70% |
| 32640 | 0.9911 | 1.9094（−92.66%） | 2.1978（−121.76%） | 2.5778（−160.10%） | −15.10% |

长输入 B=1 的 TPOT：native eager 7.459 ms、PSP lossless 14.272 ms、FP8 16.559 ms。
这说明自制 decode 长上下文实现是第一层问题；FP8 的额外开销是第二层问题。
其中 FP8 对 lossless 的 TPOT 增幅约 16.02%，不是“量化导致所有 2 倍差距”。

不是所有场景都没有量化收益：32640 输入、B=4，FP8 总延迟 2.4263 s，lossless 2.4479 s，降低约 0.88%；
TPOT 17.108 vs 17.256 ms。这个差值很小，顺序测试、没有置信区间，暂不能称稳定加速。
完整 40 行及统一方向的比较见同目录 `DEVELOP_E15_RECOMPUTED_2026-11-14.csv`。

## 3. 为什么不能直接说“华为有效，NVIDIA 无效”

华为来源：`vllm-ascend-decode/csrc/attention/pspkv_decode/MIXED_REPORT.zh-CN.md`。
Qwen3-1.7B，FP16 模型，B=1，512 输入、64 输出，page=128，两轮均值：

| 方法 | 总延迟 s | 相对原生延迟降低 | 相对同自制 FP16 延迟降低 |
|---|---:|---:|---:|
| native FP16 | 3.337272 | 0% | — |
| mixed FP16 | 2.562079 | +23.23% | 0% |
| 完整页 INT8 | 2.572793 | +22.91% | −0.42% |
| NMSE 自适应，1e-4 | 2.678578 | +19.74% | −4.55% |

自制 attention 贡献了大部分收益，不能全部归于量化。该报告本身已写明这个边界。
GPU 的短输入结果其实类似：自制 lossless 赢 eager，量化后部分收益被新增工作抵消。
不能比较两平台绝对秒数：输出长度、权重 dtype、基线、调度、前缀命中情况均不同。
旧 FP32→FP16、CP 通信压缩实验也属于另一条路径，不等同本次 BF16→FP8 单卡实验。

## 4. 源码确认的差异与尚需实测的瓶颈

以下 GPU 源码位置均指上述 develop commit，而不是本地 Ascend 分支的同名文件。

### A. 本次 FP8 是存储低精度，默认计算路径仍为 FP16 WMMA

`csrc/attention/psp_kv_wrapper.cu` 的 uniform FP8 分支，默认调用 `launch_paged_attention_enhanced_fp8_tc`。
`enhanced/paged_attention_enhanced.cu` 中，压缩字节经 cp.async 到 shared memory，
再 `__nv_cvt_fp8x2_to_halfraw2` 展开成 half，之后执行 half WMMA、online softmax、PV。

因此读取字节减少，同时增加转换、共享内存读写、同步；没有自动得到原生 FP8 MMA 的全部收益。
纯 decode 这里没有把整页解量化结果写回 GM，不能套用以前 Ascend 的 GM 桥接诊断。
可选 `PSPKV_FP8_QUERY` 分支不在本轮记录的配置中；直接开启还会改变量化 Q 的数值行为，必须独立测正确性。

4-warp 分支在 D=128 时 shared memory 布局约 74 KiB/CTA，Q 还补齐到 16 行。
这些可能限制驻留/有效计算比例，但尚无 Nsight 数据证明占用率或 stall 是主导项。

### B. 长上下文的页循环/流水线本身落后

本轮 C++ 编译块大小和运行时均为 16 token，源码 tile 也为 16；32640 输入约 2040 页。
每层每步都需要分块寻址、读 scale、tile 搬运、转换、softmax 和同步；默认 split=16，另有 partial merge。
wrapper 每次调用还构造 partial workspace 张量，尚未统一为预分配工作区。

lossless 在长上下文已经慢约 93%，说明必须先改进读入/分块/并行调度这一公共底座。
页粒度、split 数、warp 数、shared memory 占用、L2/DRAM 命中之间的贡献目前只是候选解释。
可测试 16/32/64/128 页，但必须同时重编 C++ 并同步 Python/allocator 配置；只改运行时环境变量会寻址错误。

### C. 自适应有全池元数据开销，不能简单归为“每层一次 ReduceMax”

`gpu_model_runner.py` 真实调用位置：对 `prefill_kv_scratch[0]` 执行 fused `derive_precision_kv`，
之后 `_compute_block_offsets()`，再进入各层写缓存循环。
判据为幅值/log2 的 FP8/FP4 选择，不是华为 NMSE 的 FP16/INT8 策略；本次也没有完整的按层独立判据。

`_compute_block_offsets()` 对整个 precision pool 执行 where/cumsum/cat，
通过 `.item()` 读取总字节，并把 block sizes、offsets、precision、**整张 scale_table** 拷回 CPU。
这引入多次同步及与缓存池大小相关的数据传输。
512/B1 自适应 TTFT 比固定 FP8 多约 170.6 ms；32640/B1 多约 169.1 ms，
与固定全池管理开销的解释一致，但不能在没有分段 event/CPU trace 时把这 170 ms 全记给某一个函数。

应优先只处理活跃/新关闭页、复用常量元数据、延迟 sidecar 的 CPU 序列化，
并确认偏移改变时历史页搬迁/前缀复用仍正确。

### D. 原生部署路径更完整

原生支持 graph+compile，而 PSP 当前捕获会 illegal memory access，需要 eager。
512/B1 native graph 总延迟 0.4645 s，FP8 0.7856 s。
eager 对照适合隔离 kernel 差异；graph 对照仍是必须报告的真实部署基线，不能省略。

## 5. 测量与质量方面的问题

1. **200/200 个形状-轮次记录 `warm_cache=true`。** 脚本复用输入且未显式关闭 prefix cache。
   只保存首个请求命中的布尔值，没有每请求 cached token 数，无法确认各方法命中长度完全一致。
   这些数据可以描述当前缓存复用负载，不能直接当作冷启动完整 prefill 指标。
2. develop 的 fresh prefill 调的是 FlashAttention varlen；cached/chunked prefix 的部分路径会
   `cpu().tolist()`、解压完整 prefix、分配 dense K/V、cat 后再 FlashAttention。
   最新报告把所有 TTFT 退化归为“SDPA+量化写”不准确；需要记录实际分支和调度 chunk。
   这里可能产生 dense GM 往返，与纯 decode 的 shared-memory 转换需区分。
3. driver 是一个方法跑完五轮再跑下一个，不是方法间交错的配对五轮；没有置信区间。
4. B03 被写为 “INT8(e4m3)” 是误标：E4M3 是 FP8；本轮没有真正 INT8 主矩阵。
   lossless 标签也不应泛称 FP16：本轮权重/query 设置为 BF16；“无损缓存”不意味着 attention 与原生逐 bit 一致。
5. 报告的比值表对 total 和 TTFT/decode 使用了相反方向；本分析/CSV 统一为 `(baseline - method)/baseline`。
   报告中 32k 的 0.081 s/token 也不匹配原始 TPOT；应为 FP8 0.01656 s/token，lossless 0.01427 s/token。
6. E11 只有 16 条短 prompt，fmt1 lossless 11/16、FP8 9/16 逐字一致，不是任务准确率。
   `e11_decoded_nll.py` 实际评价各方法自己的 greedy 序列；没有共同参考续写，因此不是可比的 teacher-forced NLL/PPL。
   缺少 SamplingParams 的 logits_processors 不意味着固定历史评测不可能，可用专用逐 token scoring runner。
7. 不能把所有质量变化归因于“FP8 per-group reader 只取第 0 组”：prefill finalize 对 FP8
   **有意把同一个 head scale 广播到各组**，reader 取第 0 组与其一致。INT8/FP4 才有独立 group scale。
   应另测 decode 新页 scale 初始化、后续 token 的范围增长、混合精度和数值路径，不能凭此判定 bug。

## 6. 最小而有解释力的下一轮实验

按顺序推进；不要先扩到更多模型，把无法归因的问题复制一遍。

| 优先级 | 实验 | 必须保存的证据 / 通过条件 |
|---|---|---|
| P0 | native eager / PSP lossless / FP8，同输入/权重/dtype，关闭 prefix cache；另列热缓存组 | 每请求输入 hash、cached tokens、调度 chunk、实际 dispatch、TTFT/total/TPOT；冷/热不混报 |
| P0 | KV 写入→读回→attention 对齐，覆盖 prefill 页、decode 新页、跨页、混合页 | 与真实缓存解码后的 FP32/64 attention 参考误差；另外测原始 KV 的量化误差；不能只看输出通顺 |
| P1 | 8192、32640，B1/B4 的三路径 Nsight Systems + Compute | 写入/derive/offset/attention/merge/拷贝/CPU 空洞；DRAM/L2 bytes、带宽、SM 活跃度、stall、shared memory/寄存器占用 |
| P1 | 只把共享元数据的 CPU 回读移出请求计时，不改精度策略 | 检查 TTFT 中约 170ms 的额外部分实际减少多少；保存时间分解和前缀正确性 |
| P1 | 预分配 workspace、调 split/页/tile/warp 的单变量消融 | lossless 先缩小长上下文差距，再看 FP8 对同底座的增量；编译/运行配置一起归档 |
| P2 | 单独评估真正 FP8 MMA 路径及真正 INT8 路径 | 两者分别报告，含 Q/P 是否量化及质量代价；不要将 FP8 改名 INT8 |
| P2 | 固定参考续写的 NLL、KL/top-k、重复率、任务准确率 | 两路径相同历史、真实读取量化缓存；自然文本/长文 QA；给出置信区间 |
| P2 | 同字节预算的实际并发 admission/吞吐评测 | 不能只报 allocator 的 2x token 数；测 OOM 边界、队列、p95 TTFT/TPOT 与吞吐 |

容量数据支持 allocator 约 2x/4x token 槽位，但尚未证明对应 serving 吞吐收益。
在完成这些实验之前，当前新结果适合作为工程负结果和优化动机，不足以支持论文的跨平台性能提升主结论。

复算命令：

```bash
.venv/bin/python research/paper/experiments/analyze_develop_e15.py
```

原始 artifact、既有测试脚本、旧报告均未改动。

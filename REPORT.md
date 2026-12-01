# vLLM-Ascend 910B3：1P1D PD 分离 + C8 INT8 KV 调试报告

日期：2026-11-17 · 机器：worker03（8×910B3）· 镜像：`quay.io/ascend/vllm-ascend:v0.22.1rc1`（vLLM 0.22.1 + vllm-ascend 0.22.1rc1）
卡：4（P）/ 7（D）。模型：`Qwen/Qwen3-0.6B`。

## 0. 结论速览

| 项 | 结果 |
|---|---|
| FP16 + MooncakeConnectorV1 1P1D | ✅ 跑通，完整矩阵已测（见 §3） |
| INT8 KV cache 容量翻倍 | ✅ 实测 2.05× / 2.01×（见 §4.1） |
| INT8 + V1 双端 | ❌ P 首个 prefill 崩在 FIA（`ReshapeCacheOperation` / `ERR00100`）|
| INT8 + Layerwise 双端 | ❌ 起得来、传输通道 OK，但 P 首次 attention 崩在同一个 FIA |
| INT8 + P bf16 / D int8 + Layerwise | ❌ P 在 layer 0 `Receive timeout`（dtype 宽度不匹配）|
| **INT8 PD 是否可用** | **不可用**，阻塞点与证据见 §4.2 / §4.3 |

## 1. 可复现启动命令

### FP16 基线（V1，跑通的那套）

```bash
bash /root/zhang/pspkv-pd-c8-debug/start_pd_fp16.sh
# 等价于 pspkv-pd-20261117/start_pd_v2.sh，但：
#   - 受保护目录 /root/zhang/pspkv-pd-20261117 以 :ro 挂载（不改 logs-v2）
#   - 日志写 /root/zhang/pspkv-pd-c8-debug/logs-fp16/
#   - 端口 14950/14951/18081，kv_port 33000/33100
#   - --max-model-len 16384（8192 的 ctx 需要留出 output 64 的余量）
```
容器名 `zmhpd-fp16`，P=卡4、D=卡7，`MooncakeConnectorV1`，proxy 18081。
`/healthcheck` 约 180–200s 变 200 OK；P `GPU KV cache size: 322,816 tokens`，D `326,528`。

### INT8（能起到"传输通"、但请求崩）

```bash
# 双端 int8 + Layerwise（推荐先看这个，最能说明问题）
bash /root/zhang/pspkv-pd-c8-debug/start_pd_lw_i8.sh     # 容器 pdc8-i8lw
# 双端 int8 + V1
INT8=1 bash /root/zhang/pspkv-pd-c8-debug/start_pd_c8_v2.sh
```
layerwise 版必须同时满足 4 件事（缺一个就起不来）：

1. `--distributed-executor-backend uni`（`launch_pd_lw.py:150`）。默认 `mp` 会 spawn 临时 WorkerProc，
   `KVCacheRecvingLayerThread` 跟着 WorkerProc 一起退出 → 30100 `Connection refused`。改 `uni` 后
   30100 稳定 `LISTEN ... users:(("VLLM::EngineCor",pid=...,fd=83))`，实测持续 >3 分钟不掉。
2. D 侧 `VLLM_ENABLE_V1_MULTIPROCESSING=0`（`--decode-env`，需要给 launcher 打补丁，见 `launch_pd_lw.py`
   的 `--prefill-env/--decode-env`）。
3. proxy 必须用 `load_balance_proxy_layerwise_server_example.py`（普通 V1 proxy 不返回
   `remote_cached_tokens`，P 会在 `mooncake_layerwise_connector.py:982 update_state_after_alloc`
   抛 `KeyError: 'remote_cached_tokens'`）。
4. proxy 的 host 不能是 `0.0.0.0`：layerwise proxy 会拒绝
   `ValueError: ... Wildcard Address 0.0.0.0 is not allowed for proxy`，必须 `127.0.0.1`。

## 2. 崩溃根因

### 2.1 先排掉的两个假象（都花了时间，写下来避免重走）

**(a) `basic_string::_S_construct null not valid` + `corrupted size vs. prev_size` 是环境竞争的偶发崩溃，
不是 C8/connector 的问题。** 依据：

- 同一份 `all` 补丁 + `INT8=1` + V1 配置连跑 3 次全绿（`STAB_T0_r1/r2/r3 healthy=1 basic_string=0`）；
- `INT8=0`（补丁全挂但 env 关闭）能起；`INT8=1` 但**去掉 `--kv-transfer-config`** 也能起（单卡形态，
  `GPU KV cache size: 654,720 tokens`，与历史单卡 C8 成功记录同量级）；
- 反过来，**纯 FP16 的 V1 也复现过两次**（`logs-pd-c8-fp16/prefill.log:87-88`，
  `terminate called after throwing an instance of 'std::logic_error'` / `what():  basic_string::_S_construct null not valid`，
  发生在 `Registered model loader ... rfork` 之后、`Dynamic EPLB` 之前），原地重试、**零配置改动**就好了。
  → 同卡多进程/多租户时 HCCL 初始化会崩，重试即可。

**(b) `corrupted size vs. prev_size` 出现在成功运行正常 shutdown 之后**，是退出噪音。

### 2.2 真崩溃：int8 KV cache 进了 FIA，acl 层拒收

INT8 + V1 与 INT8 + Layerwise **崩在完全相同的地方**（`logs-pd-c8-int8/prefill.log`、
`logs-pd-lw-i8/prefill.log`）：

```
(EngineCore pid=137) ERROR [core.py:1167]   File "/vllm-workspace/vllm-ascend/vllm_ascend/attention/attention_v1.py", line 1275, in forward_impl
(EngineCore pid=137) ERROR [core.py:1167]     output = self.forward_fused_infer_attention(query, key, value, attn_metadata, output, kv_cache)
(EngineCore pid=137) ERROR [core.py:1167]   File "/vllm-workspace/vllm-ascend/vllm_ascend/attention/attention_v1.py", line 1146, in forward_fused_infer_attention
(EngineCore pid=137) ERROR [core.py:1167]     attn_output, _ = torch_npu.npu_fused_infer_attention_score(
(EngineCore pid=137) ERROR [core.py:1167] RuntimeError: The Inner error is reported as above. The process exits for this inner error, and the current working operator name is ReshapeCacheOperation.
(EngineCore pid=137) ERROR [core.py:1167] ... please set the environment variable ASCEND_LAUNCH_BLOCKING=1.
(EngineCore pid=137) ERROR [core.py:1167] [ERROR] 2026-11-17-11:24:59 (PID:137, Device:0, RankID:-1) ERR00100 PTA call acl api failed.
(APIServer pid=78) ERROR [async_llm.py:704] vllm.v1.engine.exceptions.EngineDeadError: EngineCore encountered an issue.
```
随后 `[launcher] prefill exited with code -6.`（SIGABRT）→ launcher 连带 terminate D 和 proxy。

同一签名在 V1 那轮是：
```
(EngineCore pid=144) ERROR [core.py:1167] RuntimeError: Worker failed with error '... the current working operator name is ReshapeCacheOperation.
... [ERROR] 2026-11-17-10:43:53 (PID:198, Device:0, RankID:-1) ERR00100 PTA call acl api failed.
```
→ **与 connector 无关**：V1 只传裸字节（`mooncake_connector.py` 里没有任何 int8 分支），
layerwise 有 C8 分支（`mooncake_layerwise_connector.py:368`），两者都在 P 的 attention kernel 上炸。

判定：**int8 KV cache 分配出来了（容量 2×），但 P 侧 attention 走的仍是通用 FIA 路径，
没有 C8 antiquant 的 scale/impl 生效，FIA 拿到 int8 cache 直接 `ERR00100`。**
佐证：所有 engine 日志里**从未出现** `[vllm-ascend/C8_KV] KV cache producer is disabled; setting
kv_cache_torch_dtype to torch.int8.`（`kv_c8.py:create_weights` 的那行 `logger.info_once`），
也就是说 `AscendC8KVCacheAttentionMethod.create_weights()` 在 PD 这条链上压根没被调用过。
（`PSPKV_INSTALL_PLATFORM/DONE` 是有出现的，`prefill.log:13-14` 就在 `Registered model loader` 之后，
说明 `install()` 在 engine 进程里跑过 —— 所以缺口在 `quant_config` 注入/C8 method 选择这一段，不在 install 有没有跑。）

### 2.3 为什么"P bf16 + D int8"也不行

P 不设 `VLLM_ASCEND_INT8_KV` 时，P 的 `quant_config.enable_c8_quant` 为假 → 不产生 `k_quant_cache`，
layerwise 只能发裸 bf16，而 D 的 cache 是 int8（block bytes 差 2×）。实测 P 侧从第 0 层就开始超时：

```
(EngineCore pid=280) WARNING [mooncake_layerwise_connector.py:1813] MooncakeLayerwiseConnector transfer fail. req_id=cmpl-...-0-be7a6d2b, layer_idx=0, error=Failed to receive data from 100.127.0.22:30100 after 3 retries: Receive timeout.
(EngineCore pid=280) ERROR [mooncake_layerwise_connector.py:1869] Query to port and kv base addr for request fail. ...
```
给 P 也开 `VLLM_ASCEND_INT8_KV=1`（双端 int8）之后这些超时**全部消失**（传输通了），
于是暴露出真正的阻塞点 2.2。

## 3. FP16 实测（MooncakeConnectorV1，1P1D，卡4/7）

条件：`Qwen/Qwen3-0.6B`，output 64，greedy（`temperature=0.0, ignore_eos, seed=0`），
`--max-model-len 16384`，`--gpu-memory-utilization 0.6`，`--max-num-seqs 8`；
每档 warmup 1 轮 + 实测 2 轮（表内为两轮均值，括号为两轮中最好的一轮）。
prompt 实测 token：524 / 4104 / 8204。TTFT 用 SSE 流式首字节测（`bench_pd_ttft.py`）。

| ctx | batch | TTFT (s) | decode (ms/tok) | total (s) | total 最好 (s) | logs-v2 参考 (s) |
|---|---|---|---|---|---|---|
| 512  | 1 | 0.1096 | 9.41 | 0.7028 | 0.666 | 0.667 |
| 512  | 8 | 0.2218 | 9.69 | 0.8324 | 0.810 | 0.776 |
| 4096 | 1 | 0.1598 | 8.68 | 0.7067 | 0.687 | 0.708 |
| 4096 | 8 | 0.4976 | 9.40 | 1.0896 | 1.081 | 1.089 |
| 8192 | 1 | 0.2907 | 8.57 | 0.8311 | 0.816 | — |
| 8192 | 8 | 0.9871 | 9.32 | 1.5741 | 1.543 | — |

- 与 `logs-v2` 的 512b1 / 4096b1 / 4096b8 三点吻合（0.667 vs 0.666、0.708 vs 0.687、1.089 vs 1.081），
  说明本套 harness 与历史脚本等价，可放心对比。
- 冷启动会污染数据：第一轮 4096b8 的 TTFT 2.02s、total 2.59s（首轮编译/首次 prefill），
  已用 warmup 消掉（表里是两个稳态轮）。
- `decode ≈ 9ms/token` 全程几乎不变 → 0.6B 的 decode 与 ctx 基本无关，total 的差异主要来自 TTFT。

## 4. INT8 侧实测与阻塞点

### 4.1 KV cache 容量（这一项成功了）

| | P | D |
|---|---|---|
| FP16 | `GPU KV cache size: 322,816 tokens` | `326,528 tokens` |
| INT8 | `GPU KV cache size: 662,656 tokens` | `654,720 tokens` |
| 倍数 | 2.05× | 2.01× |

配置：`VLLM_ASCEND_INT8_KV=1` + `--enforce-eager` + C8 补丁（`--kv-cache-dtype` 不传，
由补丁在 `EngineArgs.create_engine_config` 里强设 `cache_dtype=int8`）。

### 4.2 阻塞点

1. 双端 int8（V1 或 Layerwise）→ 首个（或紧随其后的）请求里 P 崩在
   `torch_npu.npu_fused_infer_attention_score` → `ReshapeCacheOperation` → `ERR00100` → SIGABRT。
2. P bf16 / D int8 → layerwise 从 layer 0 起 `Receive timeout`（bf16 vs int8 字节宽度不匹配，V1 更早崩
   在 `ReshapeCacheOperation`）。
3. 所以"单侧量化、另一侧保持 bf16"在这版代码里不可行；而双端 int8 又被 (1) 卡住。

### 4.3 需要继续查的具体位置（给下一个接手的人）

- `vllm_ascend/quantization/methods/kv_c8.py:create_weights` 是否被调用（看有没有
  `[vllm-ascend/C8_KV]` 这行日志）；没被调用说明 `quant_config` 没带上 C8 method，
  int8 cache 只是"分配了"而 attention 端没有 C8 impl。
- `vllm_ascend/attention/attention_v1.py:390-394` 的
  `self.enable_c8_quant = quant_config is not None and getattr(quant_config, "enable_c8_quant", False)`
  在 P 的实际取值；以及 `layer.impl.__class__` 有没有被换成 `AscendC8AttentionBackendImpl`。
- `attention_v1.py:1146` 传给 FIA 的 `k_cache_scale/k_cache_offset`（必须 bfloat16）是否为 None。

## 5. 排查用的隔离台（可复用）

`dbg/iso_run.sh`（单引擎、可切换补丁子集）、`dbg/repro.sh`（重复 N 次统计偶发率）：

```bash
# 例子：只挂 platform.py，双端 int8 形态（不带 kv-transfer-config）
docker exec -e ISO_TIMEOUT=200 -e ISO_HOLD=5 -e ISO_NO_PD=1 \
  <容器> bash /workspace/dbg/dbg/iso_run.sh T_noPD consumer 0 14900 31000 1 1 1 platform
# → RESULT T_noPD healthy=1 alive=1 elapsed=87s
```
这套台子证明了：崩/不崩只取决于 `cache_dtype=int8 × --kv-transfer-config` 的组合，
与挂哪些补丁文件无关（全 stock attention + 只有 platform 补丁也崩）。

## 6. 踩过的环境坑（都验证过）

- 容器里 `docker exec` 不走镜像 ENTRYPOINT，必须自己 source
  `ascend-toolkit/set_env.sh`、`ascendnpu-ir/bin/set_env.sh`、`nnal/atb/set_env.sh`，否则 `libhccl.so` 找不到。
- `LD_LIBRARY_PATH` 必须含 `/usr/local/lib`（mooncake 的 `libtransfer_engine.so` 在那里），
  否则 `vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py:25` import 就炸。
- 本机 ssh 环境带 `http_proxy=127.0.0.1:7899`，host 上 curl 容器端口一律要 `--noproxy "*"`，
  否则表现为"端口在 LISTEN 但连不上"。
- launcher 的 `--log-dir` 必须是**容器内路径**（我一开始传 host 路径，日志写进容器内部看不到，白等 200s）。
- 有人/有脚本会清 `pspkv-pd-c8*`、`pdc8-*` 这类容器名：调试中 `pspkv-pd-c8b`、`pdc8-fp16`
  都是被我起好之后整个删掉的（不是 Exited，是 No such container）。容器名要起得独一无二。

## 7. 文件清单（都在 `/root/zhang/pspkv-pd-c8-debug/`）

| 文件 | 说明 |
|---|---|
| `start_pd_fp16.sh` | FP16 1P1D（V1）一键启动，**跑通的那套** |
| `start_pd_lw.sh` / `dbg/pd_lw_run.sh` | layerwise，P bf16 / D int8（P 会 layer 0 超时） |
| `start_pd_lw_i8.sh` / `dbg/pd_lw_i8_run.sh` | layerwise，双端 int8（传输通、FIA 崩） |
| `start_pd_c8_v2.sh` / `dbg/pd_c8_run.sh` | V1，`INT8=0/1` 可切 |
| `launch_pd_lw.py` | launcher 副本：`--prefill-env/--decode-env`、`uni` backend、proxy host 127.0.0.1 |
| `bench_pd_ttft.py` | TTFT/decode/total 压测（SSE 流式，token 级 prompt） |
| `probe_stream.py` | 流式可用性 + 非流式稳态探测 |
| `results-fp16.jsonl` | §3 全部原始数据（含 warmup 轮） |
| `patchset/patched/`、`patchset/orig/` | C8 补丁集快照 / 镜像 stock 快照（逐字节校验过） |
| `dbg/iso_run.sh`、`dbg/repro.sh` | 单引擎隔离台、偶发率统计 |
| `logs-fp16/` | FP16 1P1D 日志（P/D/proxy） |
| `logs-pd-c8-int8/`、`logs-pd-lw/`、`logs-pd-lw-i8/` | 三轮 INT8 尝试的日志 |

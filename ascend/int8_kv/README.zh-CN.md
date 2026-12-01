# Ascend 910B：FP16 模型 / INT8 KV 实验

这是独立的 Transformers 静态 batch 实验，参考 NVIDIA develop `c2fb80a` 的整数 QK/PV 思路。
原 vLLM 后端、FP8/FP4、FP32/FP16 CP 和历史 TTFT 入口均不修改。当前不是 vLLM 连续批处理服务。

## 三条对照路径

| 模式 | KV 存储 | Decode 注意力 |
| --- | --- | --- |
| baseline | FP16 | 官方 FP16 fused infer attention |
| int8_fused | INT8 | 官方 FP16 query + INT8 KV antiquant 融合 attention |
| int8_cube | INT8 | 两次原生 INT8 Cube quant matmul，QK/PV 均用整数输入 |

模型参数、projection、MLP 均为 FP16；int8_cube 会进一步量化 Q 和 softmax 中间权重。
它不是严格 FP32 计算实验。int8_fused 的输入接口支持不能证明内部使用全整数 QK/PV。

两条 INT8 路径都对 K 做请求级、时间不变的中心化，K/V 各自按通道校准；尺度用 prompt 计算，
后续 token 固定复用，超范围饱和到 [-127,127]。不是每个 decode token 重新改写全部历史。
中心化在精确算术下只给同一个 query 的全部 logits 减去同一常数，不改变 softmax。
但量化后的近似和后续生成范围漂移仍需质量检查。

NVIDIA 按 16 维分组，在每组点积后缩放；这里改为逐通道 K scale 预乘到 Q 上，再量化 Q，
避免为了每组独立 scale 执行多次小 Cube matmul。两者不保证逐位等价。

## INT8 Cube 计算

```text
K8 / V8 保持整数缓存
Q' = Q × K_channel_scale
Q' → 动态逐 query-head INT8
INT8 Q' × INT8 Kᵀ → 缩放后的浮点 scores
浮点 exp / softmax 分母；未归一化权重 ×127 → INT8 P
INT8 P × INT8 V → 按 V_channel_scale /127 恢复并除以分母
```

两次矩阵乘调用 torch_npu.npu_quant_matmul，输入均为 INT8。
固定输出尺度 1/65536 在矩阵乘结果转换成 FP16 时防止裸 INT32 点积溢出，再恢复数值尺度。
历史 K/V 不展开为 FP16 临时页；但 scores、P 和中间结果仍经过 GM。
该版本是未融合的计算路径，不宣称所有处理都留在片上。

Decode 写回使用新的原生 Vector kernel：FP16 投影输出、K 中心化、通道除尺度、
最近偶数舍入、饱和及 INT8 scatter 合并为一次启动。FP16 基线也使用同一扩展的 copy，
保证公共优化公平。Prefill 校准与写入仍使用 Torch，并计入耗时。

当前安装的 CANN 在普通 decode、无独立 RoPE 参数的场景拒绝 Q/K/V 全 INT8 的融合 FIA 调用，
原始 probe 错误保存于结果；因此不能通过切换接口 dtype 就复现 NVIDIA 的全整数融合路径。

## 运行

服务器源码 `/root/zhang/pspkv-int8-20261112/source`，扩展为同级 `assets/libint8-writer.so`。
需预先准备模型、镜像和 uv 环境。指定卡必须空闲，脚本不会停止其他任务。

```bash
ROOT=/root/zhang/pspkv-int8-20261112
RUN_DIR="$ROOT/test-$(date +%Y%m%d-%H%M%S)"
PSPKV_INT8_CARD=4 PSPKV_INT8_RESULTS="$RUN_DIR" \
nohup bash "$ROOT/source/run.sh" \
  --input 512 --outputs 64 --batch 1 --rounds 3 --quality \
  > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
tail -f "$RUN_DIR.launch.log"
```

默认使用服务器已有的 Qwen3-0.6B、Qwen3-4B、Qwen2.5-7B。
只测一个模型时增加：

```bash
--models /root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B
```

选择候选用 `--modes baseline int8_fused` 或 `--modes baseline int8_cube`；
默认比较全部三条。`--no-native-writer` 用于 Torch 写回消融，两种精度都关闭原生 writer。
本轮模型实验只校验 batch=1、head_dim=128；多 batch 不在这份表格的验证范围。

结束会直接打印毫秒对照表，保存 `benchmark.json`、`summary.json`、`comparison.csv` 和完整日志。
默认每种模式全形状/全输出预热一次，正式三轮循环轮换顺序，保留所有结果并取均值。
修改 rounds 时建议为 3 的倍数（默认三模式），减少运行顺序偏差。

## 计时和质量

- Prefill：模型处理整个输入并同步，包含 KV 校准、转换、分配和写入。
- TTFT：再加首 token 选择、传回 CPU 及同步。
- Decode：首 token 后剩余输出的生成及最终 CPU 返回；64 输出表示 63 个 decode step。
- Total = TTFT + Decode；不包含加载模型、tokenizer 或 HTTP。
- 模型计算使用 FP16；KV capacity 向上对齐 128，仅用于静态缓存分配，不代表实现了 vLLM 分页分配器。
- 输入已分词并放到 NPU；相同模型的三条路径使用完全相同的 token。关闭 EOS 提前终止。
- payload 是缓存 K/V 数据字节；center/scale 等元数据单列，模型权重和临时工作区不在其中。
- 自由生成逐 token 匹配率和整段一致轮数只作诊断；分叉后匹配率不等于任务准确率。
- `--quality` 在独立调用中强制喂入原文本后续 token，记录 63 个位置的 NLL（含 prefill 的首个预测）。
  质量调用不计入性能均值。这只是一个固定文本窗口，不是完整语料 PPL 或部署质量认证。

所有对照采用同一 FP16 模型、同一进程、同一 NPU、同一输入与输出长度；采用 eager 执行，
不可直接与 NVIDIA 图中的 FlashAttention/vLLM 数字比较绝对速度。

## 原生验证与构建

```bash
PSPKV_INT8_CARD=4 PSPKV_INT8_WORKER=verify.py \
PSPKV_INT8_RESULTS="$ROOT/verify-$(date +%Y%m%d-%H%M%S)" \
bash "$ROOT/source/run.sh"
```

检查包括 FP64 attention 参考、不同 GQA、尾块、缓存容量大于有效长度，以及 writer 的边界 slot 和未写区域。

在现有镜像内通过 uv 环境构建，不安装到共享 vLLM：

```bash
/workspace/pspkv-native-build/.venv/bin/python /int8/native/build.py \
  /assets/libint8-writer.so --source writer.asc
```

本地报告有效性测试：

```bash
.venv/bin/python -m unittest discover -s tests/standalone -p 'test_int8_kv_summary.py' -v
```

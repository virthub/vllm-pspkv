# 本轮逐文件修改

修改前基线为 `14c2fce04375fa18ed1ca4fdf5b2c460ed2324a6`，完整证据见 [报告](REPORT.zh-CN.md)。新增配置均显式启用，旧格式默认语义保持兼容。

| 当前源码 | 修改及原因 |
| --- | --- |
| `vllm/v1/attention/backends/psp_kv_ascend_strategy.py` | 新增 key center、finite codec、channel scale、tail128 参数检查；按请求初始化/清理统计；分配小型 BF16 ring；在长度129前统一刷新短前缀；连接 native writer、Cube reader。中心/尺度按层独立，不能跨层错用。 |
| `vllm/v1/attention/backends/psp_kv_ascend_finite.py` | 有限 E2M1 CPU oracle；RNE、有限饱和、NaN→+0、保留负零；K/V 独立尺度校准，显式 FP32 LUT 避免默认 dtype 改变位解释。 |
| `ascend/native/pspkv_center.h` | 向量减中心/按通道除尺度、必要流水事件，以及原始 BF16 尾窗口保存。 |
| `ascend/native/pspkv_strategy.h` | 标量 finite E2M1，与旧 helper 分离；可选中心/通道尺度；既有默认参数保持。 |
| `ascend/native/pspkv_vector_encode.h` | BF16 tile 向量编码；7 个有限 FP4 midpoint 比较与 Select；按偶数规则处理 tie；两个4-bit值打包为一个 byte；支持中心化、通道尺度。 |
| `ascend/native/pspkv_tiled.h` | FP8 预先缩放/舍入的256项 LUT；FP4 双值查表；缓存 head 的 scale/center；reader 支持32/64行；恢复历史 K 坐标并覆盖 raw BF16 尾窗口。 |
| `ascend/native/pspkv_rope.h` | RoPE 产生原始 BF16 K 后保存 ring，再减中心/量化；保存原始 V；避免把已损失精度的值当 residual。 |
| `ascend/native/pspkv_fp8.asc` | Native 算子注册/参数扩展；finite SIMD prefill、centered尺度/写入、带尾窗口的融合 decode RoPE writer；旧调用省略新参数仍可运行。 |
| `ascend/native/pspkv_cube.asc` | 新质量路径、片内查表与元数据复用；按实际 GQA 行传输 score/P/output；延迟初始化 padding；空split中性结果分段DMA；根据group大小选择64/32行，留足UB保留区。 |
| `ascend/pipeline_runtime.py` | graph replay 前执行一次短前缀刷新；新增可选注册 custom-op RoPE dispatcher，避免 AOT 把 Python 分支固定为 prefill。后者没有实测加速，默认关闭。 |
| `ascend/prepare_compiled_rope.py` | 只改插件中一处注册 callable 的隔离 overlay；校验唯一匹配，保留原 CRLF，并记录前后 hash；不直接改已安装插件。 |
| `ascend/quality_runtime.py` | 先测原始 logits 再 teacher-force；每token NLL/top1写文件；disable 后恢复原函数，防止诊断污染计时。限 Qwen2 单请求。 |
| `ascend/evaluate_cache_quality.py` | 公共文本固定窗口、128/512 decode 质量测试、自由生成与6个检索样本；记录输入IDs、目标IDs、原始分数、文本及源文件hash。 |
| `ascend/cache_quality_audit.py` | 旧 block-scale 格式的捕获诊断；显式拒绝新中心化/channel/finite profile，防止按错误格式输出误差。该同步工具仅诊断时启用。 |
| `ascend/analyze_cache_quality.py` | CPU 分析真实捕获的 attention 误差、softmax KL；比较中心化/缩放，定位元素小误差如何变成分布大误差。 |
| `ascend/check_scale_replay_npu.py` | 捕获图后修改原位尺度，检查 replay 读取新值，定位元数据缓存与同步问题。 |
| `ascend/check_finite_fp4_npu.py` | 全65536 BF16模式、随机值、打散物理页、非连续projection输入的标量/向量一致性与计时。 |
| `ascend/check_centered_writer_npu.py` | E4M3/E5M2 的中心化校准及标量/SIMD writer 逐字节验证。 |
| `ascend/check_channel_fp4_npu.py` | finite/channel/tail组合的attention、原始ring/RoPE写入、图重放scale更新、跨128边界、多GQA形状与writer/attention计时。A2 Div仅允许精确midpoint附近的1ulp歧义，不放宽任意编码误差。 |
| `ascend/run_nvidia_strategies.sh` | 新参数透传、质量客户端和可选注册op overlay挂载；质量结束后才执行性能客户端。 |
| `ascend/serve_initialized_npu.py` | 仅在明确配置诊断目录时安装 quality hook。 |
| `tests/v1/attention/test_psp_kv_ascend_finite.py` | CPU 独立有限E2M1 oracle/边界/非有限值/零尺度测试。 |
| `tests/v1/attention/test_psp_kv_ascend_strategy.py` | fixture清理新环境变量，新增tail profile fail-closed校验。 |

## 需要特别区分

- 本轮未移植 CUDA TMA 或 NVIDIA 原生 FP4 Tensor Core，Cube 仍算 BF16。
- 对已有 cache 采用何种 codec 必须明确，旧数据不能直接切换到 finite decoder。
- tail128 是 BF16/FP4 混合精度，不能标成“所有 token 永久纯 FP4”。
- 没有新增默认 RMSE 搜索、K8/V4 或每32维分组策略；公共对照保留原四精度，质量配置是明确标注的附加选项。
- 有效行DMA、空split和UB分配修改通过正确性验证，但最新计时未显示稳定加速。可选AOT RoPE接线也未显示整模型加速。
- 当前有限FP4的scale来自prompt（短prompt在128前缀处额外刷新一次），不是无限长生成的持续动态重标定；更长生成仍需评测。

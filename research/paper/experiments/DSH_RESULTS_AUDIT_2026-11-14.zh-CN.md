# dsh 第一阶段结果：论文准入审阅

审阅日期：2026-11-14。对象：`research/experiments/osdi-v1/`。
本轮仅核对已有报告、原始JSON/pytest日志、harness、隔离补丁和本地分支源码；
重新计算自由生成一致数，未重跑GPU/NPU，也未修改dsh原始结果或论文结果主表。
逐项记录：[审阅CSV](DSH_RESULTS_AUDIT_2026-11-14.csv)。

## 1. 判断

**有开发与有限正确性证据；没有可直接放入OSDI性能、质量、容量或方法优越性主表的结果。**
这轮实际完成的是G0/G1的部分工作与E09/E11-lite，并非完整实验清单。
环境和少量数值结果可以在补齐来源后用于实现说明/正确性附表；
当前不能写“5090上量化加速”“质量无损”“容量提升”或“优于前人baseline”。

| 结果 | 原始证据 | 准入判断 |
| --- | --- | --- |
| 5090 D v2环境可执行 | torch可用、sm_120列表、设备与.so信息 | 可写环境说明；仍需完整源码/编译身份 |
| 仓库算子测试 | pytest日志128 passed、33 skipped | 可作限定范围的验证记录，不等于系统全正确 |
| 自制检查 | JSON中9 PASS、2 UNSUPPORTED | 只支持相应输入和代码路径；部分名称比实际覆盖更强 |
| enhanced直接reader数值 | 给定重建KV下误差较小 | 可作参考路径算子正确性，非量化任务质量 |
| Basic端到端8token | 打4个隔离补丁后有输出、重复请求相同 | 仅smoke；原生/PSP未验证等价，不能作为完整系统通过 |
| Enhanced端到端 | 出现混合语言乱码，报告仍全部PASS | 不准入可用路径；布局问题需先修复 |
| direct vs staging时间 | 比较路径布局不同且部分结果错误 | 不准入性能表，不应算speedup |
| E11-lite | 16条短prompt的自由生成文本一致率 | 诊断材料，不是NLL/PPL或任务准确率 |
| f、INT8混合、容量、NPU、前人baseline | 本轮无对应实测主结果 | 尚未支持论文核心贡献 |

## 2. 版本差异是当前最重要的前提

dsh报告选择了`ascend`的`14c2fce`工作区副本，再加4个Python接线补丁。
该路径的CUDA attention确有`<<<grid,1,...>>>`参考实现。
所以报告对**本轮参考路径**的描述有依据，但不能推广成“整个项目没有高性能CUDA kernel”。

本地缓存`origin/develop=c2fb80a`（2026-11-12）已有：

- `enhanced/paged_attention_enhanced.cu`中的FP8/整数Tensor Core路径。
- `paged_attention_enhanced_int_tc_4warp_kernel`，128线程launch。
- INT8单warp分支及split merge。

源码存在不证明能在目标5090正确高效运行，但它们显然不同于本轮参考实现。
**下一步应先固定并验证目标develop路径，而不是根据旧分支结果直接决定重写全部GPU kernel。**
切换版本要新建快照/结果目录并重编译扩展；不能将本轮128项测试移植成新版测试结果。

## 3. 可保留的具体数值及其边界

### 3.1 正确性记录

以run `20261114T154353` 的E03 JSON为准：

| 检查名 | 记录值 | 实际解释 |
| --- | ---: | --- |
| `E03.attn_basic` FP16 | 4.4232e-5 | 自制harness走dequant+uniform，不是直接basic reader |
| `E03.attn_enhanced` FP16 | 1.8713e-4 | 对参考打包后的KV进行attention；尚未串起正确的enhanced writer |
| `E03.attn_enhanced` mixed BF16 | 0 | 有限样本且输出舍入后相同，不代表模型量化无损 |
| `E04.boundaries` | 1.4205e-4 | BLOCK=16的reader长度覆盖，不是128-token seal策略验证 |
| `E04.recycle` | 1.2171e-4 | 实际重新pack了新缓冲，不能证明原物理内存回收/复用协议 |

这里的`rel_err`定义为`max(abs(actual-ref))/max(abs(ref))`，不是relative L2或NMSE。
mutation改变压缩字节后输出变化，是“这个被测算子读了这些字节”的有用证据，
但不能替代完整引擎逐层dispatch与writer调用审计。
pytest独立覆盖了部分直接basic调用，但harness标签需与具体路径区分。

### 3.2 自由生成一致率

本轮从E11原始JSON重新统计，计数与报告一致：

| 文件标称精度 | max_tokens | 与原生生成文本完全相同 |
| --- | ---: | ---: |
| lossless | 1 | 15/16 |
| E4M3 | 1 | 15/16 |
| lossless | 24 | 6/16 |
| E4M3 | 24 | 3/16 |

这些是文本一致数；文件没有完整token ID与候选logits，不能扩大成严格token/argmax结论。
更不能称为准确率、teacher-forced PPL或语义质量下降比例。
lossless下也有差异，且一个首token就不同，
因此报告“差异只可能来自decode的E4M3误差”“prefill没问题”不成立。
需要先检查权重/输入、mask、位置、batch分组、scale及算子舍入，
对固定历史比较逐步logits/NLL和top-1 margin，再判断是否只是greedy分叉。
不能从这些结果认定一定有硬bug，也不能认定一定只是微小数值差。

E11报告的peak_mib全为0，不表示没有显存使用；很可能查询了非worker进程的CUDA allocator。
不能用该字段写显存节省。

## 4. 当前不能进入论文主表的原因

### 4.1 计时不是可比的性能实验

E05原生的`seconds`同时包含构建引擎与generate；PSP的首次请求时间不含其引擎初始化。
不能拿约7.85秒与0.42秒计算加速。
E09 direct是参考kernel，staging/fp16_uniform还存在布局不匹配；
错误输出的路径无论多快都不是可比baseline。
没有正式配对重复、强原生低精度或最新GPU路径，也没有任务质量约束。

### 4.2 PASS代表脚本未抛异常，不代表算法正确

- `e05_engine_smoke.py`只要generate返回文本就写PASS；乱码同样能PASS。
  捕获ERROR后结尾仍可能return 0，runner再用exit=0判全组PASS。
- `pspkv_kernel_bench.py`即便有VERIFY_FAIL也return 0。
  原始JSON中`fp16_uniform`相对误差约1.25/1.88仍写PASS。
- 交付的kernel_bench脚本后来将标签改为LAYOUT_MISMATCH/TIMING_ONLY，
  但本轮原始JSON仍是旧标签，说明源码与结果不是同一明确快照。
- `dequant_only`的rel_err=0在脚本里是常量，不是实算验证结果。
- `_store_current_kv()`在缺少部分metadata时静默跳过；需加明确断言/调用计数，
  才能确认真实请求所有层确实写入压缩KV。

因此G1只能写“部分算子检查通过；端到端存在未关闭问题”，不能整体标完整通过。

### 4.3 来源尚不足以复现

最新一轮5份manifest全部仍是`PENDING`，`source_commit=unknown`、`dirty_patch_hash=unknown`；
与run_index的PASS不一致。E00中的commit为空，dirty hash是空内容SHA256，
这不代表源代码无修改，只是rsync副本不含.git且没有成功传入身份。
报告正文声称的commit/patch不能自动填回原始记录当作当时已测身份。

`config_hash=cfg-base-v1`是标签，不是真配置哈希；
全部行标成B02/original，但实际用了隔离补丁，且同时运行多个backend/精度。
E11缺manifest、精度环境变量、权重/tokenizer revision和prompt token hash。
需保存真实源码文件树摘要、所有补丁、扩展和harness哈希，以及完整配置和原始命令。
能事后恢复的标为recovered及恢复依据；不能恢复就重测，不能猜。

## 5. 前人baseline的当前状态

交付的是静态兼容性调查，不是KIVI/KVTuner/Kitty的实测结果。
“未列出Qwen3-1.7B preset”不必然等于模型架构不能运行；优先做最小加载/正确性验证，
也可以选择双方已支持的共同模型，降低全部移植到1.7B的成本。

把前人方法改成全量反量化+SDPA后，可以作为算法质量适配，
但不能直接代表该方法原有高性能kernel，更不能用于证明PSP-KV性能更优。
第三方许可证、公开代码和兼容性结论，本轮没有独立联网复核；
可作为后续调查清单，不作为已完成baseline证据。

## 6. 可以怎样写入当前草稿

可加入实现状态说明：

> 在RTX 5090 D v2上，参考CUDA扩展可执行，部分数值检查及Basic短请求在隔离接线修复后跑通。
> Enhanced端到端布局一致性、正式策略接入与在线容量管理尚未验证或未完成。

如果确需放表，放在内部实现/正确性附表，明确分支、补丁、覆盖范围和来源缺口；
不把这批计时放进主性能图，不把自由生成一致率放进质量主表。
本次不自动将这些数字写进`main.tex`，避免给未完成主张制造完成印象。

## 7. 建议交给dsh的下一轮任务

1. 先确认GPU正式目标版本：使用隔离的develop快照或明确选定的提交，
   记录源文件树/补丁/扩展/harness/config哈希，不复用旧分支性能结论。
2. 修harness状态：API执行成功、数值通过、任务质量和性能有效性分开；
   非预期ERROR/VERIFY_FAIL返回非零，UNSUPPORTED另计；manifest与run_index一致。
3. 修布局匹配，让direct、staging、FP16 control都消费同一语义的K/V；
   检查reader确实执行目标Tensor Core分支，而非只看torch的arch列表。
4. 先做lossless逐步teacher-forced logits/NLL对照，覆盖B1和多请求，
   关闭mask/位置/接线问题后再解释FP8误差。
5. 验证新版页写入、尾页、真实物理页复用及scale；真实路径每层计数。
6. 再跑同reader FP16、固定低精度、自适应和原生的8点小矩阵；
   无f实现则明确BLOCKED_IMPLEMENTATION，不用uniform e4m3冒充B04。
7. 独立补NPU、强baseline及真实容量/服务实验；未做项继续列出。

首要工作是版本、接线和证据质量，不是立即展开全量大模型测试或重新发明全部GPU算子。

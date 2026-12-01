# 初稿审阅：当前不足与建议修正

审阅对象：`research/paper/latex/main.tex`（2026-11-14工作区）。
本轮已替换架构和生命周期两处占位图，正文论点未整体重写；以下问题仍需要处理。
按小节/引用标签定位，避免后续图排版导致行号失效。

## 1. 最影响论文成立的系统缺口

### 1.1 在线容量是承重部分，不能用实验补不存在的实现

§4 Returning capacity已承认新Ascend路径按FP16跨度预留。
因此当前能测有效KV字节和reader代价，不能声称已提升实际服务并发。
需要实现物理空间复用与scheduler可见的可分配容量，再测E16/E18/E17。
如果不做，标题、摘要和贡献要缩小到reader/策略或测量研究。

还需修正“只有pool reservation决定接纳量”的说法：
固定预分配pool总量可以不变，但内部压缩空间被allocator重新利用后，仍可装入更多逻辑页。
关键是free list、可复用物理字节、逻辑block容量与admission约束，不是torch reserved或进程显存必须下降。

### 1.2 元数据发布、epoch、COW多数还是目标设计

Introduction/§3–§4写“atomically publish”“带epoch”“返回allocator”，
但新路径目前主要在单stream、单请求eager下验证。
不能把这几个动词仅因为画进架构图便改成完成态。
建议分“当前原型”与“最终协议”，明确转换buffer、reader完成条件、发布顺序和共享页回收。
单stream可以用stream顺序保证局部一致性，不一定需要假设跨请求全局原子提交。

### 1.3 跨平台共享策略尚未完成

Ascend新混合使用重建NMSE，CUDA幅值自适应是另一规则。
目前能声称共同问题/接口和不同实现，不能说相同预算策略已经在两端完成。
必须对齐共同INT8控制，或者明确把它们作为两种policy研究。
不同codec的同一τ也不自动意味着同任务质量，需要独立校准与测试。

### 1.4 f和seal-time本身未建立足够新意

f是标准归一化重建误差的max，尾缓存与按块量化也有先例。
目前最需要证明的是：同有效bits下它的质量/开销是否优于随机回退、单路误差和强方法，
并解释为何页管理机制产生已有系统没有的结果。
相同质量下较低决策开销可能有价值，不要求一定击败昂贵判据的绝对质量。
若只比未经校准的固定scale，论文贡献会被认为是纠错而非新算法。

## 2. 正文中可以直接指出的逻辑问题

| 位置 | 现有表达的问题 | 建议 |
| --- | --- | --- |
| Abstract / Introduction | “Today that decision is made outside”“Today it does not”把运行时精度管理写成无人做过 | 改为针对固定dtype/离线计划等具体方案的限制；正面讨论MiKV、Kitty、Minima-KV |
| Introduction第3项贡献 | “net benefit is positive exactly in the memory-bound region”把带宽受限写成充分必要条件 | 改为测得的收益边界；带宽受限仍可能因转换/launch成本更慢 |
| §2 Why a dtype switch is not enough | B=128/Hkv=8/D=128的16bit页写256KiB，若指K+V则少算一倍 | 单路是256KiB、两路512KiB；INT8两路256KiB。明确是per stream还是combined |
| 同段 | payload减半“if and only if”推出并发2倍 | 限定KV主导、等长、无额外限制的理想上界；权重/workspace/metadata/尾页会降低实际收益 |
| §4 Choosing an action | 候选集合称按payload排序，但K8V16/K16V8和K8V4/K4V8有等大小；还忽略scale差异 | 按真实总字节排序，等大小以误差/实测reader代价tie-break；候选量化成本也要计算 |
| §4 Choosing an action / Failure semantics | hard budget下默认clamp并违反误差预算，与“满足operator预算”主张冲突 | 默认明确拒绝/排队或受支持的spill；允许质量降级时必须显式opt-in并单列，不叫质量受约束 |
| §6 claims表 `Budget is portable` | 右列写“one format forced on both backends loses measurable performance”，这是支持设备差异的证据，不是反证 | 反证可写共享policy不能达到已声明误差/质量预算，或接口需设备特判穿透；性能收益另列假设 |
| §6 claims表 `Capacity follows payload` | payload减半但并发不变不一定否定设计：也可能未进入容量瓶颈 | 固定预算、确认KV/admission受限后，核对新页是否能使用释放空间，再判断 |
| §6 claims表 `Seal-time f is sufficient` | 相同质量但选择成本更低，salience“matches it”未必否定它 | 用质量、真实bits、选择成本的联合目标，预定义非劣/成本门槛 |
| §6 RQ4 | “At equal payload”后比较K16V8与K8V8，前者平均12bit、后者8bit | 改为K16V8 vs K8V16，或在统一预算内匹配混合比例；独立scale元数据也计入 |
| §5代价模型 | C_dec名称易被读成解量化，而正文说是decision；摊销N定义含糊 | 改C_select；明确单页被未来query读取次数，读端解码是逐次成本，不能全部按一次编码摊销 |
| §5 common attention式 | `o <- softmax_online(page) Vpage`容易被理解为各页独立softmax并覆盖输出 | 给全局online max/sum/acc递推或分片稳定merge式，说明跨页共同归一化 |
| §5及§6 | “configs we report”但GPU还没测；“pre-registered”没有冻结协议记录 | 改成计划配置；新实验前保存带时间戳/哈希的协议，不能追溯声称已预注册 |

## 3. 实验和统计还缺什么

1. 同自制reader的FP16控制是必需项，否则无法分离kernel重写与KV量化。
2. baseline需要本机原生低精度和KIVI等前人方法，不能只对原生高精度。
3. GPU真实是bupt-gpu2的RTX 5090 D v2、24455 MiB，不是32GB标准5090。
   主表需写型号/显存/驱动/CUDA。该事实改变可测模型/长度/batch范围。
4. 原生最佳graph路径与受控eager基线应各给一组；不能把关闭原生优化当默认公平。
5. 当前新路径单序列不能代表continuous batching；服务吞吐和SLO要等E19通过。
6. 质量评测需要标准harness。已有HumanEval代码对completion strip的风险、
   MMLU生成式选项与argmax的混称，需要复核后再作为正式表。
7. p>0.05不是等价/非劣；准确率差值要配对区间和预先设定的界。
8. 同prompt长输出checkpoint是一个轨迹的前缀，不是多次独立请求。
9. TTFT不是纯prefill kernel，N个输出只有N−1个后续decode间隔；明确当前脚本列名。
10. 24GiB设备的OOM不能靠只缩短baseline输入来规避，128K是条件性扩展，不是默认必测成功。

## 4. 新颖性与相关工作叙述

[Kitty](https://arxiv.org/abs/2511.18643)与
[Minima-KV](https://arxiv.org/abs/2608.23834)是页级存储/混合读取的近邻，
不能仅用一段“我们时机不同”带过。
需要机制表比较决策单元/时间、共享页处理、真实allocator、dense shadow、
reader代价、连续批处理和故障处理；有源码依据或原文位置，未知项标unknown。

KIVI/QAQ已做K/V分别处理；QServe/InnerQ已讨论执行成本；
“query-free重建误差+两种设备”是差异线索，不自动等于OSDI级贡献。
如果最终新意集中在一致发布与容量回收，就要把这部分设计与证据写实，而非让kernel图承担全部创新。

## 5. 排版与参考文献

- 两张概念图已生成PDF/SVG/PNG并嵌入main.pdf；虚线明确待实现/待验证部分。
- 架构和生命周期是解释图，不应混入预计加速柱状图；结果图等实测再画。
- 当前正文仍有TBD、PENDING、ev标记，不能因为能编译便叫投稿稿。
- 参考文献仍有TBD authors，HqeKV等条目的标题需要与原文核对；作者/年份/venue/版本统一。
- 官方style未加入时fallback只用于预览，不能用其11页判断正式模板一定满足12页正文。
- 内部附录A含实现状态，不作为投稿补充页绕过正文限制；最终按当届规则处理。
- 新图重建命令：`.venv/bin/python research/paper/latex/figures/draw_concepts.py`。
- 论文重新编译：`bash research/paper/latex/build.sh`。

## 6. 建议的修稿顺序

1. 先改逻辑错误：反证方向、等预算比较、容量倍数、错误预算降级及过度概括。
2. 明确最终系统要完成哪些机制，不支持的功能从主张中删除或进入实现计划。
3. 跑E00–E05及核心小矩阵，确定执行路径可信；同步建立baseline兼容性表。
4. 实现/验证容量闭环，再跑服务结果；同时完成f消融和质量标准化。
5. 根据结果重写贡献和摘要；如果结果不支持某项贡献，调整论文而非筛掉数据。

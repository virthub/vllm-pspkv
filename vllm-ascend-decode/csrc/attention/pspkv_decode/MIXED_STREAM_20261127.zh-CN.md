# 混合页Cube：跨页流水与FP16 Q驻留

本轮基于[11月26日有效行优化](MIXED_ROWS_20261126.zh-CN.md)，保留旧动态库和测试目录。
服务器新隔离目录为`/root/zhang/pspkv-mixed-stream-20261127`，源码位于其`source`目录。
现场结果、基线对照和局限见[完整测试报告](MIXED_STREAM_REPORT_20261127.zh-CN.md)。
没有改变KV选择门限、K/V独立scale、Q/P双分量表示或原生FP16 backend。

## 跨页交错执行

旧顺序为`QK0 → PV0 → QK1 → PV1`。新顺序为：

```text
Cube：QK0 → QK1 → PV0 → QK2 → PV1 → … → PVlast
                 ↑
Vector在Cube计算下一页QK时，处理当前页softmax和P编码。
```

这是一步前瞻流水，不是整条attention全片上执行，也没有减少每页四个逻辑交接的数量。
Q/P、score和局部结果的GM桥接仍存在，128-token页粒度及物理M=16保持不变。
现有K预取保留；新增交替V缓冲，避免下一页V覆盖仍待PV消费的当前页V。

`mixed_cube_stream.h`实现新的Cube调度和Vector查询准备；`mixed_cube.asc`调整Vector阶段顺序。
必要的生命周期约束是：

- Vector先将`score_i`读入UB并完成恢复，再发布`Q_{i+1}`。因此下一页可以安全覆盖同一score桥接区。
- Q INT8输入使用`Q8_OFF`，P INT8输入改用已有的`P_OFF`，避免尚未读完的Q被P覆盖。
- 待消费查询的scale统计与当前P统计分别保存；当前页V scale另存，避免被前瞻页元数据覆盖。
- Vector消费当前PV结果后才进入下一页softmax，因此online softmax及输出累加的算术顺序保持不变。
- AIV1按相同顺序平衡交接标志；零长度、空split及非法页也必须完成匹配的调度。
- 严格P误差回退写入当前页控制槽，不使用前瞻页的控制槽。

新路径沿用原2 MiB GM scratch和原page-control分配大小。
每个Cube增加32 KiB交替V L1缓冲，Vector增加1 KiB统计和512 B V scale的UB缓冲。
分配在kernel初始化阶段完成，不在逐页路径增加Python分配或CPU同步。

## FP16查询驻留

`mixed_cube_worker.h`和新流水worker为`mode==0`的FP16页保留独立Q L1缓冲，
同一个sequence/head/split任务内只加载一次。增加4 KiB L1，避免每页重复准备和传输同一FP16 Q。

驻留标志在每个任务、每次kernel调用重新初始化；Graph重放和下一decode步仍会读取新的Q。
INT8页的`Q × K_scale[channel]`随页变化，不跨页错误复用。
Q误差不合格而走FP16算术的INT8页也不使用这个原始Q缓存。

## 显式预设

| 名称 | flags | 内容 |
| --- | ---: | --- |
| `rows_pmax` | 159 | 本轮不启用新功能的同库控制 |
| `stream` | 415 | 上述控制＋跨页交错流水 |
| `resident` | 671 | 上述控制＋FP16 Q驻留 |
| `stream_resident` | 927 | 两项新功能同时启用 |

既有`pipeline=6`仍表示早期L1预取预设，不重新解释为新跨页流水。
所有既有名称和默认值保留。完整模型主对照中新FP16和INT8使用相同的`stream_resident`。

## 验证和复现

新增检查覆盖GQA1/2/7/8、split1/4/8/32、FP16/INT8/自适应、严格零门限、
乱序页、尾部NaN和非法中间页。新预设与非流水参考逐位比较；
Graph使用split=1实际跨多个页，修改Q、长度及页表后重放；另覆盖writer封页和scratch哨兵。
最终实测数值以本轮测试报告和原始JSON为准。

在新的结果目录比较一个32K输入场景：

```bash
cd /root/zhang/pspkv-mixed-stream-20261127/source
bash benchmarks/run_pspkv_mixed_opt.sh \
  --card 2 --run-dir /root/zhang/pspkv-stream-repeat \
  --previous-library /root/zhang/pspkv-mixed-rows-20261126/assets/libpspkv-mixed-cube.so \
  --previous-optimization rows_pmax --optimization stream_resident \
  --shapes 1x32768 --rounds 3
```

512输入的旧版控制使用`--previous-optimization rows`；B8短输入split=1，其余主场景split=8。
脚本保留原生FP16 Graph、旧FP16、旧INT8、新FP16、新INT8五个对照，并检查容量和真实并发。
只使用空闲卡，不终止其他任务，已有结果JSON不会被覆盖。

并行模型初始化的试运行因主机侧时延波动而单独归档至`pilot-parallel`，不纳入正式性能结论。
正式整模型对照改为物理NPU2串行运行。算子微基准与整模型请求分别报告。

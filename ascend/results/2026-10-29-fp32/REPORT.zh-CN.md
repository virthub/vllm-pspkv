# FP32 / FP16 KV 实验：硬件通路验收

本轮实施了计划第一阶段，结果是：**严格FP32 Cube矩阵乘的4项正确性检查通过；当前标准UB→L1接口仍通过GM中转，未通过“不写FP32 KV临时数据”的融合验收。整模型阶段没有启动，尚无FP16 KV提速结论。**

按此前计划，片上交接不能成立时停止该候选，保留证据。这里的结论限定为910B3、dav-2201、CANN9.0.0的已审计标准接口，不是对所有低层实现或其他硬件的不可行性证明。

## 已实现的代码

- `ascend/native/pspkv_fp32_probe.asc`：独立Torch operator namespace `psp_kv_fp32_probe`，FP32输入、输出和累加；调用Matmul并显式设置HF32开关，实测全部使用false。这里只是矩阵乘探针，不是完整attention或已优化的性能基线。
- `ascend/check_fp32_gate_npu.py`：对QK/PV代表形状检查CPU FP64参考及低位敏感样本。Torch的HF32关闭；自定义kernel另显式调用`SetHF32(false)`。
- `ascend/audit_fp32_transport.py`：读取实际安装SDK的dav_c220拷贝实现，记录文件hash、函数和行号，检测GM staging。没有发现标记时返回unknown，不自动认为实现了直连。
- `ascend/run_fp32_gate.sh`：隔离构建、SDK审计及指定空闲NPU上的数值检查；没有验证直连时返回退出码3，不启动模型测试。
- 构建器增加可选`--link-tiling`，原Cube构建规则保持兼容。拼写配置仅增加精确的SDK标识符例外。

## 严格FP32数值结果

NPU4执行前确认无运行进程，其他卡未重置。镜像与uv虚拟环境沿用前轮。检查后容器已退出。

| M/K/N | 输入 | 相对CPU FP64的最大绝对误差 | 结果 |
| --- | --- | ---: | --- |
| 16/128/64 | 随机FP32 | 6.934e-6 | 通过 |
| 16/128/64 | 低位敏感 | 2.328e-10 | 通过 |
| 16/512/128 | 随机FP32 | 4.019e-5 | 通过 |
| 16/512/128 | 低位敏感 | 2.328e-10 | 通过 |

敏感样本包括`(1 + 2^-12) - 1`，检查结果必须精确为`2^-12`；另有`2^-20`级尾数的乘积。随机样本采用与加权乘积绝对值相关的FP32舍入界，不只使用单个绝对阈值。原始结果见`raw/strict-fp32.json`。

这些检查支持本探针正确执行严格FP32计算，不代表完整模型已验证所有算子的计算精度，也没有测出FP32 attention已经带宽受限或高效。

## 片上交接审计结果

安装文件：

```text
/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_data_copy_impl.h
```

在普通拷贝、矩阵布局转换拷贝及两个padding重载的AIV分支中，实际流程均为：

```text
AllocUB：取得GM staging地址
→ copy_ubuf_to_gm / DataCopyPadUB2GMImpl
→ ScmDataCopy消息
→ Cube从GM复制到L1
```

也就是说，下列看起来符合设想的代码仍会引入GM：

```text
读FP16 → UB Cast成FP32 → DataCopy到TSCM → Cube
                            实际展开为FP32写GM，再从GM进入L1
```

这正好违反本轮的必要条件。把GM工作区隐藏在SDK里，或将整个过程放进一个混合kernel，都不能称为无FP32临时写回。源码片段、行号和完整文件SHA256保留在`raw/transport.json`；这是静态SDK实现证据，不是HBM计数器实测。

最初审计只识别普通消息函数名，布局转换版本返回unknown；扩展识别后，普通、转换及padding入口均确认经过GM。初次编译还有C++ const initializer-list错误，修复后的库已通过NPU测试，原失败日志保留于`raw/build-initial.log`。

## 模型和后续范围

主模型仍按用户选择为Qwen3-4B-Instruct-2507，使用同一份BF16 checkpoint转换为FP32；官方配置为36层、32Q/8KV、head dimension128、最大位置262144。[官方配置](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/config.json)

权重未下载，模型后端未切换，FP16 KV writer、融合attention及长上下文/高并发模型评测尚未实现。旧FP8/FP4实验入口未改。不能将本轮4个矩阵乘检查写成模型推理跑通，也不能声称新方案更快。

继续需要另行验证的实现方向：真正可用的低层片上交接，或完全在Vector上执行Cast及FP32 attention以避开Vector/Cube交接。后者是另一个kernel候选，速度和带宽限制均未验证；本轮没有用它替换严格FP32基线，也没有启用HF32。

## 复现

服务器隔离目录为`/root/zhang/pspkv-fp32-20261029`。源码镜像在其`ascend/`，动态库在根目录。只通过uv管理的`/workspace/pspkv-native-build/.venv/bin/python`执行。

```bash
NPU_ID=4 \
FP32_SOURCE_ROOT=/root/zhang/pspkv-fp32-20261029 \
FP32_EXPERIMENT_DIR=/root/zhang/pspkv-fp32-20261029/replay \
bash /root/zhang/pspkv-fp32-20261029/ascend/run_fp32_gate.sh
```

重放前重新确认卡空闲。本轮构建、审计、NPU步骤分别执行，完整runner没有再重复整套构建。预期本SDK下数值检查通过、融合gate返回3。原件中的`.so`不入Git，库与源码hash见manifest。pre-commit及显式`.asc` clang-format检查通过。

# Ascend 自制 decode 插件源码快照

本目录在 `vllm-pspkv` 的 `ascend` 分支中作为普通源码目录保存，包含本地自制
PSP-KV attention、基准测试及证据；不依赖未推送的嵌套仓库提交。

上游基础：`e8ae04b5c29f0d69b9dd729cbe838215e451045e`，来源
`https://github.com/zhang-ming-hui/vllm-ascend-pspkv.git`。
本地修改与实验运行版本请参阅
[合并说明](../ascend/integration/2026-12-01/README.zh-CN.md)及
[自制算子索引](csrc/attention/pspkv_decode/README.zh-CN.md)。

910B3 的 32K 长输入实验通过 `benchmarks/run_pspkv_mixed_cube.sh` 启动固定的
vLLM-Ascend 0.20.2rc1 镜像。`model-fused` 运行使用
`--cube-optimization group4_p_direct_publish`、`--prefill-writer direct` 和
`--decode-writer fused` 复现实测的 Q/score 双缓冲、紧凑 P 直发与 KV 写入路径。
[B1/B8 实测与参数](../research/experiments/ascend-cube-overlap-20261228/README.zh-CN.md)

原嵌套仓库的 Catlass 子模块不作为不可用的 gitlink 上传。如果构建整个插件，
需要在本目录恢复原固定依赖（独立 attention 构建入口不使用此子模块）：

```bash
git clone https://gitcode.com/cann/catlass.git csrc/third_party/catlass
git -C csrc/third_party/catlass checkout --detach 41bf90da655bba3c66d0acd7e00abe33960ecfd6
```

许可证及原上游开发说明保留在本目录。源码合入不等于该插件与根目录
vLLM 0.34.0 已完成运行适配，已有 NPU 实验使用报告中固定的环境。

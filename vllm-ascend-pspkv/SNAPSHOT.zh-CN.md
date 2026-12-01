# Ascend INT8 插件源码快照

本目录作为普通源码目录保存，包含此前的 INT8 KV 后端试验与完整插件来源。
自制 decode、混合精度及后续实验位于同级 `vllm-ascend-decode/`。

上游基础：`e8ae04b5c29f0d69b9dd729cbe838215e451045e`，来源
`https://github.com/zhang-ming-hui/vllm-ascend-pspkv.git`。
具体版本边界和来源清单见
[合并说明](../ascend/integration/2026-12-01/README.zh-CN.md)。

原 Catlass 子模块不作为不可用的 gitlink 上传。构建整个插件若需要该依赖，
请在本目录恢复原固定版本：

```bash
git clone https://gitcode.com/cann/catlass.git csrc/third_party/catlass
git -C csrc/third_party/catlass checkout --detach 41bf90da655bba3c66d0acd7e00abe33960ecfd6
```

许可证及原上游开发说明继续保留。现有实验使用报告中固定的容器环境；
本快照不宣称与根目录 vLLM 0.34.0 已完成运行适配。

# 现场测试状态：已完成，原服务已恢复

2026-10-31 08:28 UTC，正式矩阵全部完成，退出码 0；汇总为 `status=complete`，无失败案例。详见[完整报告](REPORT.zh-CN.md)。

- 固定 128K 输入，输出 512/1024/2048/4096/6144/8192；两轮均值中，8192 输出的完整请求耗时降低 **5.16%**，decode 降低 **9.48%**，两轮 8192 个输出 token 全部一致。
- 固定每条 16K 输入，batch=1/2/4/8，各输出 1024，含 512-token 累计计时点。全部两轮完成，正、负结果均保留。
- TTFT、prefill、转换与 decode 分段相加检查、输入 SHA256、输出长度和源代码哈希校验通过，见 `raw/card1/final-validation.json`。
- 5 项计时统计单元测试及相关 pre-commit 检查通过；NPU 结果来自独立现场运行，不是合成测试数据。

## 资源释放与恢复

用户明确授权暂停部分任务以完成测试。实际仅暂停 NPU1 的独立单卡服务 `vllm-ascend-smoke-npu1`：暂停前运行/等待请求均为 0，容器保留。没有停止其他卡的任务，没有重置 NPU 或重启服务器。

正式测量使用 NPU1，监督脚本在退出后自动启动原服务。08:28:31 UTC 再次验证：服务 `running=true`，HTTP `/health` 返回 **200**，NPU1 上恢复为 VLLMEngineCor，进程 733904，进程占用 31353 MB。见[恢复验证](raw/card1/restoration-verified.txt)。本轮临时测试容器已自动移除。

服务器完整运行目录：

```text
/root/zhang/pspkv-fp32-run-20261029/ttft-card1-20261031-0634
```

脚本源码目录：

```text
/root/zhang/pspkv-fp32-run-20261029/ttft-source-20261031
```

入口和参数见[脚本说明](../../TTFT_BENCHMARK.zh-CN.md)。通用脚本只测试空闲卡；本次授权暂停/恢复的具体命令另保存在 `run-with-service-restore.sh`，不作为无条件停止其他服务的通用入口。

## 此前阻塞的历史记录

- 06:02 UTC：SSH 已恢复，但唯一空闲的 NPU0 在 `torch.npu.set_device(0)` 阶段等待设备 AI CPU 执行器失败，日志为 `TsdOpen failed`、`507033`。未进入模型计时。原始归档为 `raw/smoke-initialization-failed.tar.gz`；退出码 137 来自保存日志后主动停止该测试容器。
- 06:23 UTC：再次最小张量检查仍在初始化阶段超时，90 秒退出；见 `raw/recheck-0624-initialization-failed.tar.gz`。没有重置设备。单凭这些日志不能确定是硬件、设备服务、驱动状态还是容器配置问题。
- 06:33 UTC：用户授权后暂停 NPU1 的单卡测试服务。NPU1 最小张量与模型短测通过，启动正式矩阵。
- 07:53 UTC：128K 首轮完成时曾保留中间文件 `long-output-round1-incomplete.json`，`complete=false` 保持原样；最终完整结果是 `raw/card1/long-output.json` 和 `summary.json`。
- 08:26 UTC：正式矩阵完成并自动恢复原服务；08:28 UTC 健康接口复核通过。

测试期间旧开发容器已被删除，因此启动脚本改为显式挂载驱动与 uv 虚拟环境，并增加最长 90 秒设备自检。TTFT 是预先分词并传入 NPU 后的模型执行时间，包含一次性缓存转换和首 token 回传，排除模型加载、设备初始化与 HTTP/排队时间。

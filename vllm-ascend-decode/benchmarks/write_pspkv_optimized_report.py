# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generate the optimized model report exclusively from completed results."""

import argparse
import json
import os
from pathlib import Path

from summarize_pspkv_models import MODEL_CASES


def write_report(root, report):
    data = json.loads((root / "comparison.json").read_text())
    if data.get("implementation") != "optimized":
        raise ValueError("Only optimized measurements can update the optimized report")
    expected_models = {name for _, name in MODEL_CASES}
    if {row["model"] for row in data["checks"]} != expected_models or len(data["rows"]) != 12:
        raise ValueError("All four models and all three phases are required")
    for check in data["checks"]:
        if check["custom_implementation"] != "optimized_fused_write":
            raise ValueError("Original kernel must not be labelled optimized")
        if not check["timed_writer_calls"] or check["timed_writer_calls"] != check["timed_custom_calls"]:
            raise ValueError("Fused writer and attention coverage must match")
    prefix = Path(os.path.relpath(root.resolve(), report.parent.resolve())).as_posix()
    table = [
        "| 模型 | 阶段 | 原生 FP16 KV ms | INT8/FIA ms | 优化版 INT8 ms | 相对 FP16 | 相对 INT8/FIA |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in data["rows"]:
        phase = {"prefill / TTFT": "prefill/TTFT", "decode (63 steps)": "decode（63 步）", "total": "total"}[
            row["phase"]
        ]
        table.append(
            f"| {row['model']} | {phase} | {row['fp16_ms']:.2f} | {row['int8_fia_ms']:.2f} | "
            f"{row['int8_custom_ms']:.2f} | {row['reduction_vs_fp16_pct']:+.2f}% | "
            f"{row['reduction_vs_int8_fia_pct']:+.2f}% |"
        )
    quality = [
        "| 模型 | 优化版 vs INT8/FIA 完整 token 一致 | 优化版 vs FP16 完整 token 一致 |",
        "| --- | ---: | ---: |",
    ]
    for check in data["checks"]:
        equal = check["int8_fia_custom_equal"]
        native = check["fp16_custom_equal"]
        quality.append(f"| {check['model']} | {sum(equal)}/{len(equal)} | {sum(native)}/{len(native)} |")
    wins = [row for row in data["rows"] if row["phase"] == "total" and row["reduction_vs_fp16_pct"] > 0]
    totals = [row for row in data["rows"] if row["phase"] == "total"]
    points = [
        f"- {row['model']}：完整请求相对 FP16 耗时降低 **{row['reduction_vs_fp16_pct']:+.2f}%**。" for row in totals
    ]
    retry_note = ""
    if (root / "qwen25-15b/int8/init-failed-attempt1.log").exists():
        retry_note = (
            "1.5B INT8 首次初始化异常，未进入正式计时；随后发现自动占卡服务重新占用了 4 号卡。"
            "停止该服务并释放资源后，仅重跑缺少的这一组；失败运行不计入均值，"
            "原始日志保存在 `qwen25-15b/int8/init-failed-attempt1.log`。\n"
        )
    text = f"""# 四模型优化版 INT8 KV 对照（2026-11-13）

本报告已使用优化后的 **精简调度＋融合量化写入** 实现重新现场测试四个模型。
优化方案与 [OPTIMIZATION.zh-CN.md](OPTIMIZATION.zh-CN.md) 相同：
`PspkvC8OptimizedImpl` + `pspkv_ascend_write.scatter` + 完整 paged decode/merge。
本表没有复用首版自制 kernel 的时间，也没有套用先前 1.7B 的 15.22% 到其他模型。
优化前报告保存在 [MODEL_BENCHMARK.original.zh-CN.md](MODEL_BENCHMARK.original.zh-CN.md)。

## 测试条件

- Huawei 910B3，物理卡 4；各模型的所有模式都在同一卡上顺序运行。
- 容器 `quay.io/ascend/vllm-ascend:v0.20.2rc1`，CANN 9.0.0，torch/torch_npu 2.10.0。
- 模型计算 FP16，KV 为原生 FP16 或 INT8；block=128，B=1，输入 512，输出 64。
- 统一 eager、TP=1、KV pool=512 MiB，关闭 prefix caching 和 chunked prefill。
- 每种模式预热 2 次，正式测 4 轮取均值；INT8/FIA 和优化版交替测试顺序。
- greedy、ignore_eos、固定输出长度；同模型各模式核对输入 token 的 SHA256 一致。
- 重新测量本轮 FP16 基线，不与之前不同轮次的时间混合计算提升。
- INT8 参数保持原 C8 未校准静态 scale=0.0625，不改模型权重或原生 attention。

计时使用正常 engine 流式接口，prefill/TTFT 截止首个 CPU 可见 token，包含
请求提交、调度、模型执行及 sampling；后续 decode 为 63 步。
完整请求不包含下载、加载模型、预热、HTTP、分词和文本反编码。
prefill/TTFT 不是单个 GPU kernel 的纯执行时间，不能直接横比 NVIDIA 图片的绝对数值。
原生源码未修改，但共同 eager 条件不代表原生默认 ACL graph 的最快部署配置。

## 性能结果

单位 ms，正百分比表示优化版耗时降低。

{chr(10).join(table)}

本轮四个模型中，{len(wins)} 个模型的优化版完整请求快于本轮 FP16 基线：

{chr(10).join(points)}

优化仅针对 decode 调度及量化写入，prefill 仍走原路径。
prefill/TTFT 的小幅差异不作为 prefill 算法优化收益。
收益主要来自减少量化写入小算子及其调度开销；本短上下文测试没有证明 KV 带宽压缩是主导因素。
四轮均值是本轮实测结果，不保证所有上下文、并发或 graph 配置都有同样收益。
每轮样本和标准差见 [{prefix}/comparison.json]({prefix}/comparison.json)。

## 确认运行了优化版

每份 INT8 原始数据标记 `custom_implementation=optimized_fused_write`，
正式模式名为 `optimized_c8_decode`，同时记录完整 attention 与融合 writer 调用次数。
逐轮校验每个 worker 的两类调用均为 `层数 × 63`；设备状态在计时外检查。
汇总脚本会拒绝原版 kernel 数据、缺少 writer 的结果、输入不一致或计时工作量不一致的结果。
没有只改列名或在部分模型上回退为首版。

## 输出与质量

{chr(10).join(quality)}

与 INT8/FIA 一致证明此次融合没有进一步改变原 C8 输出，不等于量化对 FP16 无损。
当前 scale 尚未正式校准，特别是 1.7B 的重复输出问题仍是部署阻塞；
其他模型的一个固定续写样本也不能代替 NLL、任务集和多样化自由生成评估。
完整样本见 [generation_samples.json]({prefix}/generation_samples.json)。

## 复现与原始文件

```bash
RUN_DIR=/root/zhang/pspkv-decode-models-optimized-$(date +%Y%m%d-%H%M%S)
nohup bash /root/zhang/vllm-ascend-pspkv-decode/benchmarks/run_pspkv_optimized_model_matrix.sh \\
  4 "$RUN_DIR" > "$RUN_DIR.launch.log" 2>&1 < /dev/null &
```

测试最后在终端打印三阶段对照表，生成 `comparison.md/csv/json`、
`generation_samples.json`，每个模型的 `fp16/models.json` 和 `int8/models.json`
保存全部计时、token、输入 hash 和调用次数。
使用新结果目录可完整重测；传入已有目录可跳过已经完成的条目。

本轮服务器结果目录：`/root/zhang/pspkv-decode-models-optimized-20261113`。
仓库内原始结果：[results]({prefix})。
{retry_note}
原版四模型测试入口仍保留默认行为；本次新增入口显式选择优化版。
旧 TTFT/CP 测试与已安装的默认插件不受影响。
"""
    report.write_text(text)
    print(f"Updated optimized report: {report}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    write_report(args.root, args.report)


if __name__ == "__main__":
    main()

"""Render the delivery report from checked raw measurements."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
args = parser.parse_args()
root = args.root
summary = json.loads((root / "main/summary.json").read_text())
assert len(summary["models"]) == 4
assert len(summary["inverse"]) == 2
assert len(summary["quality"]) == 3
assert len(summary["profile"]) >= 14
selected = json.loads((root / "diagnostics/selection.json").read_text())["selected"]
assert selected == "group4_prefetch"
lines = [
    "# 四页 decode producer 优化报告（2026-11-29）",
    "",
    "本轮保留 `group2_direct_exchange=14217119` 作为旧版，新增四页合并和双 V 预取。",
    "选中的 `group4_prefetch=56160159` 保留原 KV/Q/P 误差预算和 paired INT8 编码，",
    "prefill writer 与 native prefill 的实现沿用上一轮。新旧库独立加载于不同进程。",
    "",
    "## 条件与口径",
    "",
    "Worker03，Ascend 910B3 64GB；完整模型性能在 NPU1 同卡串行比较，",
    "算子筛选与质量回归在 NPU4。模型为 Qwen3-1.7B，FP16 权重，28 层，",
    "16 Q / 8 KV heads，D=128，page=128，TP=1，Graph decode。",
    "KV NMSE=5e-5，Q/P NMSE=1e-4；性能任务不启用 logprobs。",
    "每请求 32 输出，prefill 产生首 token，decode 测随后 31 token；",
    "32K 为 3 轮中位数，512 为 5 轮。B1/32K split=5，B8/32K split=8；",
    "B1/512 split=8，B8/512 split=1。KV 池预算为 B1/512 4 GiB、B1/32K 8 GiB、",
    "B8/512 4 GiB、B8/32K 32 GiB。",
    "所有列必须通过并发、无抢占和 INT8 计算路径准入检查。",
    "32K 性能提示为固定重复文本，最后活跃 decode 批次审计的 INT8 页比例约为 99.56%。",
    "自然文本或其他精度混合比例的性能需要独立验证。",
    "",
    "这里的改善均表示耗时减少比例。阶段各自取中位数，因此阶段中位数之和",
    "不一定严格等于 total 中位数；不能将算子改善直接作为 total 改善。",
    "",
    "## 32K 完整模型主对照",
    "",
    "| 批量 | 旧 decode / s | 新 decode / s | decode 减少 | 旧 total / s | 新 total / s | total 减少 | 原生 total / s | 新版比原生慢 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for row in summary["models"]:
    if row["input_tokens"] != 32768:
        continue
    old, new, native = (row[k] for k in ("old", "new", "native"))
    lines.append(
        f"| B{row['batch']} | {old['decode_seconds']:.6f} | {new['decode_seconds']:.6f} | {row['decode_reduction_pct']:.2f}% | {old['total_seconds']:.6f} | {new['total_seconds']:.6f} | {row['total_reduction_pct']:.2f}% | {native['total_seconds']:.6f} | {row['total_slower_than_native_pct']:.2f}% |"
    )
lines += [
    "",
    "## 同版 FP16 与 prefill",
    "",
    "同版 FP16 control 在 host dispatch 中明确回到两页 `MixedGroupedCube<14217119>`。",
    "四页路径只合并 INT8 矩阵，不能把这一列称为“四页 FP16”。",
    "",
    "| 批量 | 新 INT8 decode / s | 同版自定义 FP16 decode / s | 原生 decode / s | 新 INT8 prefill / s | 原生 prefill / s |",
    "|---|---:|---:|---:|---:|---:|",
]
for row in summary["models"]:
    if row["input_tokens"] != 32768:
        continue
    fp16 = json.loads(
        (root / f"main/model-optimized_fp16-{row['batch']}x32768.json").read_text()
    )["summary_median"]
    new, native = row["new"], row["native"]
    lines.append(
        f"| B{row['batch']} | {new['decode_seconds']:.6f} | {fp16['decode_seconds']:.6f} | {native['decode_seconds']:.6f} | {new['prefill_seconds']:.6f} | {native['prefill_seconds']:.6f} |"
    )
lines += [
    "",
    "## 逆序复测",
    "",
    "主矩阵之后，分别按新版 INT8、旧版 INT8、原生的顺序重新初始化模型，",
    "保持 KV 池、split、Graph、32 输出和三轮参数不变。",
    "",
    "| 批量 | 旧 decode / s | 新 decode / s | decode 减少 | 旧 total / s | 新 total / s | total 减少 | 原生 total / s |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for row in summary["inverse"]:
    old, new, native = (row[k] for k in ("old", "new", "native"))
    lines.append(
        f"| B{row['batch']} | {old['decode_seconds']:.6f} | {new['decode_seconds']:.6f} | {row['decode_reduction_pct']:.2f}% | {old['total_seconds']:.6f} | {new['total_seconds']:.6f} | {row['total_reduction_pct']:.2f}% | {native['total_seconds']:.6f} |"
    )
lines += [
    "",
    "## 算子与 producer",
    "",
    "下表是模型匹配 split 的最终算子筛选结果，单位 ms，来自未追踪 Graph 测速。",
    "",
    "| 批量 | 旧 attention | 新 attention | 耗时减少 |",
    "|---|---:|---:|---:|",
]
for batch, splits in ((1, 5), (8, 8)):
    rows = json.loads((root / f"diagnostics/screen-r2-s{splits}.json").read_text())[
        "records"
    ]
    row = next(r for r in rows if r["batch"] == batch)
    old = row["ms"]["selected_int8_pair_qk_pv_group2_direct_exchange"]
    new = row["ms"]["selected_int8_pair_qk_pv_group4_prefetch"]
    lines.append(f"| B{batch} | {old:.6f} | {new:.6f} | {100 * (1 - new / old):.2f}% |")
lines += [
    "",
    "下面单列 eager profiler 的 producer kernel，单位 µs，每路三次样本均值。",
    "profiler 用于归因，完整模型与上面的 Graph 时间均未追踪；merge 单独保存在原始 CSV。",
    "",
    "| 批量 | 旧 INT8 producer | 新 INT8 producer | 同版自定义 FP16 producer | 原生 producer |",
    "|---|---:|---:|---:|---:|",
]
for batch in (1, 8):
    values = []
    for mode in (
        "selected_int8_pair_qk_pv_group2_direct_exchange",
        "selected_int8_pair_qk_pv_group4_prefetch",
        "same_cube_fp16_group4_prefetch",
        "stock_fia_fp16",
    ):
        rows = [
            r
            for r in summary["profile"]
            if r["batch"] == batch
            and r["mode"] == mode
            and "MergeDecode" not in r["name"]
        ]
        assert len(rows) == 1, (batch, mode, rows)
        values.append(rows[0]["Duration(us)"])
    lines.append(f"| B{batch} | " + " | ".join(f"{x:.3f}" for x in values) + " |")
lines += [
    "",
    "四页完整 INT8 组的源码级 QK/PV Mmad 调用由每四页四次减为两次，",
    "组级握手也减少，但物理 M=16，处理同样历史长度的物理 MAC 总量没有减少。",
    "选中版本裁剪 QK 对角块，QK 写回少于旧的两页矩形版本；其 P 块对角打包更大。",
    "因此不能声称所有 GM 流量或所有 Fixpipe 调用都减半。矩形四页写回选项也通过验证，",
    "但实测稍慢。四页双 V 预取通过借用已消费的 K bank 容纳 A1，L1 总量为 512 KiB。",
    "CANN 此目标的公开 Fixpipe L0C→UB 路径仍不支持；本轮继续使用 GM 交换。",
    "",
    "## 短输入与适用范围",
    "",
    "以下 512 数据与当前长输入 preset 做对照，未执行短输入逆序审计。",
    "它不能替代上一轮对短输入 `group2` 的独立建议。",
    "",
    "| 批量 | 旧 decode / s | 新 decode / s | 旧 total / s | 新 total / s | 原生 total / s |",
    "|---|---:|---:|---:|---:|---:|",
]
for row in summary["models"]:
    if row["input_tokens"] != 512:
        continue
    old, new, native = (row[k] for k in ("old", "new", "native"))
    lines.append(
        f"| B{row['batch']} | {old['decode_seconds']:.6f} | {new['decode_seconds']:.6f} | {old['total_seconds']:.6f} | {new['total_seconds']:.6f} | {native['total_seconds']:.6f} |"
    )
lines += [
    "",
    "两种 512 场景的 decode 均略慢于旧版，继续保留旧配置。",
    "4K 质量任务开启了 logprobs：自然文本的新版 decode 比旧版慢约 1.6%，",
    "算术慢约 3.1%；这是诊断观察，不是正式性能对照。页数较少或混合 FP16 页较多时，",
    "四页不一定能合并，缓冲和打包开销可能抵消收益。建议仅在已测 32K 配置采用",
    "`group4_prefetch`，其他输入继续使用已验证配置；没有修改全局默认。",
    "四页 scratch 为每层 10 MiB，较旧版增加 4 MiB，28 层增加 112 MiB。",
    "",
    "## 生成与概率回归",
    "",
    "自然文本 4K、算术 4K、检索 32K；各新旧 INT8 与原生三路，每路两轮，192 输出。",
    "原始 JSON 记录全部 192 个生成 token 的 NLL，其中 prefill 首 token 之后为 191 个。",
    "此次检查全部 192 个记录，新旧 token 与 NLL 都完全一致。",
    "",
    "| 任务 | 新旧 token 全等 | 新旧记录 NLL 全等 | 与原生首次不同的生成 token |",
    "|---|---|---|---|",
]
for row in summary["quality"]:
    diff = row["first_different_token_from_native"]
    lines.append(
        f"| {row['task']} | 2/2 | 2/2 | {diff[0] if diff[0] is not None else '192 token 内相同'} |"
    )
lines += [
    "",
    "自然文本的第 19 token 差异在旧版已经存在；这些回归只能证明本轮保留旧版数值行为，",
    "不能证明与原生质量等价，也不属于语料 PPL 或通用任务评估。",
    "",
    "## 校验与失败记录",
    "",
    "- 最终 R2：5,504 项主 NPU 检查，720 组逐位对照，48 组动态重放，",
    "  全部 48 组污染旧 control 且确认未读写；封页、尾页和四页 INT8 scratch 边界通过。",
    "- 56 项相关 CPU unittest、修改 Python 的 Ruff/format 与 shell 语法检查通过。",
    "  未运行全仓测试；pytest 的全局 conftest 缺少 uvloop，因此协议测试用独立 unittest 入口执行。",
    "- R1 首次快速检查在计数断言中止：严格零预算允许 FP16 回退，而四页只合并 INT8。",
    "  修改断言后通过。未执行的 FP16 大块 LoadData 模板产生重复次数截断告警，",
    "  R2 通过编译期类型分支移除该无效分支；完整数值与性能验证均基于 R2。",
    "- NPU0 的首次原生质量对照启动退出 137，未产生生成结果；未发现主机内存不足证据，",
    "  确切原因未确认。切换 NPU4 后九路质量任务全部完成。失败日志保留，未计入有效比较。",
    "",
    "剩余主要差距仍在自定义 producer 的跨核协调、Scalar 控制和 GM 交换。",
    "更大的分组需要重新设计 L0B/行布局与混合页处理；直接把页数翻倍会碰到片上容量限制。",
    "当前结果支持继续优化这条流水，尚未证明可以超过原生 FP16。",
    "",
    "## 交付与复现",
    "",
    "- 最终库 SHA256：`99667f9da23a66ecfe1c720af24ceb87d7edbfbab40d9c1af71f831b2c849f70`。",
    "- 独立旧库 SHA256：`2b2013e016ddbf226698ae521805a2e91aa9a955c4b4869bf96e4fe59b139c37`。",
    "- 运行目录：`/root/zhang/pspkv-quad-20261129`，完整模型位于其 `main-primary1` 子目录。",
    "- [实现与参数](MIXED_QUAD_20261129.zh-CN.md)、[完整原始结果](results/mixed-quad-20261129/)、",
    "  [机器汇总](results/mixed-quad-20261129/main/summary.json)。",
    "- `source-sha256.json` 和 `source-final.tar.gz` 覆盖 40 个交付源文件，",
    "  已核对远端与本地完全相同；原始失败与成功记录、运行脚本及 SHA256SUMS 一并保留。",
    "  任务自建的 NPU1/4 worker 在结束后释放，没有停止其他任务。",
    "",
]
(root.parents[1] / "MIXED_QUAD_REPORT_20261129.zh-CN.md").write_text("\n".join(lines))
print("Rendered report from complete checked measurements.")

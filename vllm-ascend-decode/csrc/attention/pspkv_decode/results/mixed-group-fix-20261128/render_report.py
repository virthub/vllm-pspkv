"""Render measured model, operator and probability comparisons."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(str(x) for x in row) + " |" for row in rows]
    )


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    experiment = summary["experiment"]
    selected = experiment["new_preset"]
    adopted = summary["stable_long_total_gain_established"] and summary["quality_gate_passed"]
    native_comparison = (
        "32K新版total相对原生FP16的耗时增幅："
        + "、".join(
            f"B{r['batch']} {r['total_slower_than_native_pct']:+.2f}%" for r in summary["matrix"] if r["input"] == 32768
        )
        + "。正值表示仍慢于原生。"
    )
    sections = [
        "# 两页 attention 合并写回实测",
        "本轮以归档group2库为旧基线，最终完整模型候选为`" + selected + "`。"
        "候选将合并QK/PV结果发布与已有relay、批量编码组合，保留原Q/P编码、逐页scale、误差门限和softmax顺序。"
        "改善列正值表示耗时降低，负值表示回退；“慢于原生”列表示耗时增幅。",
        (
            "长输入在主矩阵和逆序复测中均达到预设改善门限，输出概率回归通过。"
            "候选可用于本轮验证的长输入配置；全局默认保持原配置。"
            if adopted
            else "本轮未同时满足长输入重复性与输出概率准入门限，候选继续保持实验选项。"
        ),
        native_comparison,
        "## 完整模型",
        "Qwen3-1.7B，Ascend 910B3，TP1、FP16权重，28层、16Q/8KV head、D128、page128。"
        "NPU3同卡串行比较原生FP16、归档旧/新自制FP16和旧/新INT8。"
        "两路自制均为direct writer、native prefill及ACL Graph decode；"
        "KV NMSE=5e-5，Q/P NMSE=1e-4。质量任务先结束，随后才开始正式模型性能矩阵。",
        "输入512/32768，输出32，greedy、ignore EOS、预热1轮；正式3轮，B8/512为5轮。"
        "B1短/B1长/B8短/B8长split分别8/5/1/8，池4/8/4/32GiB。"
        "total不含加载、编译、预热、tokenize、HTTP或事后审计；"
        "prefill为全批首token屏障，decode为随后31步。阶段中位数不能精确相加。单位秒。",
        table(
            ["场景", "旧INT8 total", "新INT8 total", "total降低", "decode降低", "原生total", "新版慢于原生"],
            [
                [
                    f"B{r['batch']}/{r['input']}",
                    f"{r['old_total_seconds']:.6f}",
                    f"{r['new_total_seconds']:.6f}",
                    f"{r['total_reduction_pct']:+.2f}%",
                    f"{r['decode_reduction_pct']:+.2f}%",
                    f"{r['native_total_seconds']:.6f}",
                    f"{r['total_slower_than_native_pct']:+.2f}%",
                ]
                for r in summary["matrix"]
            ],
        ),
        "B1/512旧版控制异常偏慢，表中37%的改善未在补测中复现，短输入继续保留group2。"
        "B1/512相对原生的优势在此前版本中已存在，不能全部归因于本轮优化。"
        "不把不同请求的prefill波动算作decode内核收益。",
        table(
            ["32K场景", "原生decode", "旧INT8 decode", "新自制FP16 decode", "新INT8 decode"],
            [
                [
                    f"B{r['batch']}",
                    *[
                        f"{r[k]:.6f}"
                        for k in (
                            "native_decode_seconds",
                            "old_decode_seconds",
                            "fp16_decode_seconds",
                            "new_decode_seconds",
                        )
                    ],
                ]
                for r in summary["matrix"]
                if r["input"] == 32768
            ],
        ),
        "## 逆序复测",
        "长输入按新版INT8、旧版INT8顺序，各3轮；独立报告，不与主矩阵挑选较快样本拼接。"
        "重复性门限为两种顺序的total均至少降低0.5%，decode均至少降低1%。",
    ]
    with (ROOT / "main/audit-summary.csv").open() as stream:
        audits = list(csv.DictReader(stream))
    rows = []
    for batch in (1, 8):
        cases = {r["variant"]: r for r in audits if int(r["batch"]) == batch}
        old, new = cases["previous_int8"], cases["optimized_int8"]
        rows.append(
            [
                batch,
                f"{float(old['decode_seconds']):.6f}",
                f"{float(new['decode_seconds']):.6f}",
                f"{100 * (1 - float(new['decode_seconds']) / float(old['decode_seconds'])):+.2f}%",
                f"{float(old['total_seconds']):.6f}",
                f"{float(new['total_seconds']):.6f}",
                f"{100 * (1 - float(new['total_seconds']) / float(old['total_seconds'])):+.2f}%",
                f"{float(new['decode_min_seconds']):.6f}–{float(new['decode_max_seconds']):.6f}",
            ]
        )
    sections.append(
        table(["B", "旧decode", "新decode", "decode降低", "旧total", "新total", "total降低", "新decode范围"], rows)
    )
    sections.extend(
        [
            "B1/512主矩阵的旧INT8耗时异常偏高，补做新版、旧版顺序的5轮对照。"
            "下表独立报告，主矩阵全部样本保留；不将首轮短输入的大差值直接认定为本轮收益。",
            table(
                ["B1/512补测", "total", "decode", "decode样本范围"],
                [
                    [
                        r["variant"],
                        f"{r['total_seconds']:.6f}",
                        f"{r['decode_seconds']:.6f}",
                        f"{min(r['decode_samples_seconds']):.6f}–{max(r['decode_samples_seconds']):.6f}",
                    ]
                    for r in summary["short_audit"]
                ],
            ),
        ]
    )
    sections.extend(
        [
            "## 算子与设备采样",
            "同一最终库，固定随机KV，KV门限4.5e-5、Q/P门限1e-4，5轮×10次Graph replay。单位毫秒。"
            "算子FP16控制使用选定KV的重建值，完整模型FP16控制保留原始KV。",
        ]
    )
    rows = []
    for batch, splits in ((1, 5), (8, 8)):
        data = json.loads((ROOT / f"main/screen-r3-s{splits}.json").read_text())
        case = next(r for r in data["records"] if r["batch"] == batch)
        for family in ("same_cube_fp16", "selected_int8_pair_qk_pv"):
            old, new = case["ms"][family + "_group2"], case["ms"][family + "_" + selected]
            rows.append([batch, family, f"{old:.6f}", f"{new:.6f}", f"{100 * (1 - new / old):+.2f}%"])
    sections.append(table(["B", "路径", "group2", selected, "耗时降低"], rows))
    profiles = json.loads((ROOT / "main/profile-summary.json").read_text())
    rows = []
    for r in profiles:
        if "MixedGroupedCube" in r["name"] or "FusedInferAttentionScore" in r["name"]:
            rows.append([r["batch"], r["mode"], f"{r['Duration(us)']:.2f}", f"{100 * r['aic_mac_ratio']:.2f}%"])
    sections.extend(
        [
            "设备采样为同卡独立eager调用，每kernel3次取均值，与Graph及完整模型分别测量。"
            "不能乘以层数和步数外推完整模型收益，活跃比例也不是峰值利用率。",
            table(["B", "路径", "producer/FIA µs", "AIC MAC活跃"], rows),
            "QK矩形发布多写交叉区；PV紧凑发布不改变有效字节数。两者减少源码中的Fixpipe调用，未统计底层指令或实际HBM流量；"
            "未减少物理MAC，也没有消除GM桥接。当前CANN的dav_c220 Fixpipe实现不支持直接L0C到UB，"
            "当前结果不代表已经采用这种交换方式。",
            "## 输出与概率回归",
            "NPU4独立质量任务：自然文本4K、算术4K、检索32K，每路2轮、192输出。"
            "开启生成token logprobs，比较与旧INT8相同生成上下文下随后191个token的NLL。"
            "新版相对旧版的准入要求为token全等、NLL有限、平均NLL差绝对值≤1e-4、逐token平均绝对差≤1e-3。"
            "原生列展示已有差异；生成上下文不同时不比较后续NLL。",
            table(
                ["任务", "路径", "与原生token相同", "与旧INT8 token相同", "最大平均NLL差", "最大逐token平均绝对差"],
                [
                    [
                        r["task"],
                        r["variant"],
                        f"{r['equal_native_rounds']}/{r['rounds']}",
                        f"{r['equal_old_rounds']}/{r['rounds']}",
                        r["max_abs_mean_nll_delta"],
                        r["max_mean_abs_token_nll_delta"],
                    ]
                    for r in summary["quality"]
                ],
            ),
            "自然文本的新旧INT8输出及生成NLL完全一致，但两者从第19个生成token起与原生续写不同。"
            "本轮保留了旧版数值行为，不能据此声称与原生质量等价。"
            "这些是固定提示回归，不是完整语料PPL或通用任务评估。性能矩阵不启用logprobs。",
            "## 验证与失败尝试",
            f"最终版本通过{summary['validation_checks']}项主NPU验证、{summary['focused_exact_checks']}项对同库group2的逐位对照、"
            f"{summary['replay_mutations']}项动态重放，其中{summary['poisoned_page_control_cases']}项污染旧control。"
            "另覆盖writer封页/尾页和scratch边界。56项相关CPU测试、修改Python的Ruff和shell语法检查通过；未运行全仓测试。",
            "倒数编码第一版数值检查失败；两次Newton修正后定向数值与重放通过，但算子回退，"
            "已从最终代码移除。第二版通用检查还在旧编码逐位一致断言处中止，"
            "最终版本恢复原编码和原断言。失败版本的源码、库哈希与日志保留，不计入最终通过数量。",
            "## 数据与复现",
            "实现见[合并写回说明](MIXED_GROUP_FIX_20261128.zh-CN.md)，"
            "[实验目录](results/mixed-group-fix-20261128/README.zh-CN.md)、"
            "[汇总JSON](results/mixed-group-fix-20261128/summary.json)、"
            "[主矩阵](results/mixed-group-fix-20261128/main/model-summary.csv)、"
            "[逆序](results/mixed-group-fix-20261128/main/audit-summary.csv)、"
            "[概率回归](results/mixed-group-fix-20261128/quality/quality-summary.csv)。",
        ]
    )
    destination = ROOT.parents[1] / "MIXED_GROUP_FIX_REPORT_20261128.zh-CN.md"
    destination.write_text("\n\n".join(sections) + "\n")
    print(destination)


if __name__ == "__main__":
    main()

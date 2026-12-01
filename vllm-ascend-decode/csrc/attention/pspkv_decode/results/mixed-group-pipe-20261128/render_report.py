"""Render the completed pipeline experiment without mixing measurement groups."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    )


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    experiment = summary["experiment"]
    selected = experiment["new_preset"]
    sections = [
        "# 两页 attention 控制传输和批量编码实测",
        "本轮以归档group2为旧基线，测试复用query relay和批量Q/P编码。"
        "最终完整模型候选为`" + selected + "`。各场景的正值表示耗时降低；负值表示回退。"
        "算子筛选、主模型和逆序复测分别报告。",
        "完整请求的改善未稳定复现，长输入仍慢于原生FP16。"
        "本轮实现保留为实验选项，建议继续维持原有group2配置。"
        "算子层约4%–5%的改善不足以证明完整模型有稳定提速。",
        "## 完整模型主对照",
        "Qwen3-1.7B，Ascend 910B3，TP=1，FP16权重，28层，16 Q head、8 KV head，D=128。"
        "NPU3同卡串行比较原生FP16、旧/新自制FP16和旧/新INT8。"
        "新旧自制路径均采用direct writer和native prefill，decode使用ACL Graph。"
        "KV NMSE=5e-5，Q/P NMSE=1e-4；未改变量化选择和FP16尾页。",
        "输入512/32768，输出32token，greedy、ignore EOS，预热1轮；正式3轮，B8/512为5轮。"
        "B1短/B1长/B8短/B8长的split分别8/5/1/8，KV池4/8/4/32GiB。"
        "total为请求墙钟，不含加载、编译、预热、tokenize和HTTP；"
        "prefill为全批首token屏障，decode为随后31步。各指标独立取中位数，不能精确相加。单位秒。",
        table(
            ["场景", "旧INT8 total", "新INT8 total", "total降低", "decode降低", "原生total", "新INT8慢于原生"],
            [
                [
                    f"B{row['batch']}/{row['input']}",
                    f"{row['old_total_seconds']:.6f}",
                    f"{row['new_total_seconds']:.6f}",
                    f"{row['total_reduction_pct']:+.2f}%",
                    f"{row['decode_reduction_pct']:+.2f}%",
                    f"{row['native_total_seconds']:.6f}",
                    f"{row['total_slower_than_native_pct']:+.2f}%",
                ]
                for row in summary["matrix"]
            ],
        ),
        "短输入的历史原生优势也存在于旧版和自制FP16，不能全部归因于本轮修改。"
        "主矩阵保留所有场景和正式轮次，不把prefill波动算作decode优化的收益。"
        "路径计数描述最后活跃decode batch，不是整请求累计量。",
        "32K的decode对照：",
        table(
            ["B", "原生", "旧INT8", "新自制FP16", "新INT8"],
            [
                [
                    row["batch"],
                    *[
                        f"{row[key]:.6f}"
                        for key in (
                            "native_decode_seconds",
                            "old_decode_seconds",
                            "fp16_decode_seconds",
                            "new_decode_seconds",
                        )
                    ],
                ]
                for row in summary["matrix"]
                if row["input"] == 32768
            ],
        ),
        "## 长输入逆序复测",
        "先新版、后旧版，各3轮，保持库、preset、Graph、精度和资源参数不变。与主矩阵独立记录。",
    ]
    with (ROOT / "main/audit-summary.csv").open() as stream:
        audit = list(csv.DictReader(stream))
    inverse_rows = []
    for batch in (1, 8):
        variants = {row["variant"]: row for row in audit if int(row["batch"]) == batch}
        old, new = variants["previous_int8"], variants["optimized_int8"]
        inverse_rows.append(
            [
                batch,
                f"{float(old['decode_seconds']):.6f}",
                f"{float(new['decode_seconds']):.6f}",
                f"{100 * (1 - float(new['decode_seconds']) / float(old['decode_seconds'])):+.2f}%",
                f"{float(old['total_seconds']):.6f}",
                f"{float(new['total_seconds']):.6f}",
                f"{100 * (1 - float(new['total_seconds']) / float(old['total_seconds'])):+.2f}%",
            ]
        )
    sections.append(table(["B", "旧decode", "新decode", "decode降低", "旧total", "新total", "total降低"], inverse_rows))
    b8 = {row["variant"]: row for row in audit if int(row["batch"]) == 8}
    old, new = b8["previous_int8"], b8["optimized_int8"]
    sections.append(
        "B1逆序total略有回退；B8逆序decode未复现主矩阵的改善。"
        f"B8新版decode样本为{float(new['decode_min_seconds']):.6f}–{float(new['decode_max_seconds']):.6f}s，"
        f"旧版为{float(old['decode_min_seconds']):.6f}–{float(old['decode_max_seconds']):.6f}s。"
        "完整请求的小幅差值不足以支持通用替换。"
    )
    sections.extend(
        [
            "## 算子消融",
            "同一最终库中的group2与候选比较，固定随机KV，KV门限4.5e-5、Q/P门限1e-4；"
            "每配置5轮、每轮10次Graph replay。"
            "以下选择与完整模型相同的B1 split=5、B8 split=8，单位毫秒。"
            "128K及其他preset的正负结果全部保留在micro-summary.csv。",
        ]
    )
    micro_rows = []
    for batch, splits in ((1, 5), (8, 8)):
        data = json.loads((ROOT / f"main/screen-r{experiment['accepted_revision']}-s{splits}.json").read_text())
        case = next(case for case in data["records"] if case["batch"] == batch and case["input_tokens"] == 32768)
        for family in ("same_cube_fp16", "selected_int8_pair_qk_pv"):
            old, new = case["ms"][family + "_group2"], case["ms"][family + "_" + selected]
            micro_rows.append([batch, family, f"{old:.6f}", f"{new:.6f}", f"{100 * (1 - new / old):+.2f}%"])
    sections.append(table(["B", "计算路径", "group2", selected, "耗时降低"], micro_rows))
    profile_rows = []
    for row in json.loads((ROOT / "main/profile-summary.json").read_text()):
        if "MixedGroupedCube" not in row["name"] and "FusedInferAttentionScore" not in row["name"]:
            continue
        profile_rows.append(
            [
                row["batch"],
                row["mode"],
                f"{row['Duration(us)']:.2f}",
                f"{100 * row['aic_mac_ratio']:.2f}%",
                f"{100 * row['aiv_vec_ratio']:.2f}%",
            ]
        )
    sections.extend(
        [
            "设备采样使用同卡、同一最终库的独立eager请求，每kernel3次；以下为producer或原生FIA的均值。"
            "它与未插桩Graph墙钟分开测量，不能乘以层数和步数直接推算完整模型收益。"
            "活跃比例是设备采样周期比例，不是整卡峰值利用率或HBM带宽达成率。",
            table(["B", "路径", "producer/FIA µs", "AIC MAC活跃", "AIV Vector活跃"], profile_rows),
        ]
    )
    sections.extend(
        [
            "编码合并保持逐页scale和guard，去掉的是重复指令调度；relay优化删除重复Q控制写入。"
            "Q/P、score、PV的GM桥接仍存在，没有减少物理MAC或扩大KV分配容量。"
            "选择的preset保留原Cube完成屏障，其他精细同步与打包消融保持实验选项。",
            "## 剩余差距与后续优先级",
            "在完整模型主对照中，B1/32K的同版自制FP16 decode为0.416292s，原生为0.289409s；"
            "B8/32K分别为2.315232s与1.394626s，仍慢约44%和66%。"
            "因此，大部分差距在自制FP16与INT8共用的attention实现中已经存在。"
            "独立设备采样也显示，自制FP16 producer耗时仍约为原生FIA的2–3倍。",
            "后续应优先重排QK、softmax、PV的数据交换，减少score和PV结果经GM中转，"
            "扩大有效计算块并降低Cube/Vector交接次数。"
            "需先用逐阶段计时定位可移除的等待，再验证910B支持的片上交换与缓冲容量；"
            "本轮尚未实现这些结构调整，也未测得其整体收益。"
            "单独优化Q/P编码和64B控制信息，在当前实测中不足以弥补主要差距。",
            "## 输出回归和验证范围",
            "NPU4独立运行固定提示回归，不与NPU3拼接性能。每路2轮、192输出；表格统计逐token相同的轮数。",
            table(
                ["任务", "输入", "路径", "与原生一致", "与旧INT8一致"],
                [
                    [
                        row["task"],
                        experiment["quality_inputs"][row["task"]],
                        row["variant"],
                        f"{row['equal_native_rounds']}/{row['rounds']}",
                        f"{row['equal_old_rounds']}/{row['rounds']}",
                    ]
                    for row in summary["quality"]
                ],
            ),
            f"最终库通过{summary['validation_checks']}项主NPU验证、{summary['focused_exact_checks']}项对同库group2分支的逐位对照，"
            f"以及{summary['replay_mutations']}项动态重放；其中{summary['poisoned_page_control_cases']}项将旧control填成0xFF，"
            "确认常规PV推断下它保持未读写，输出与有效LSE仍逐位一致。另覆盖封页、尾页与scratch边界。"
            "56项相关CPU单元测试、修改Python的Ruff和shell语法检查通过；未运行全仓测试。",
            "固定提示一致性和设备误差检查不代替完整语料PPL或通用任务评估。"
            "最初的无条件屏障删除及不对齐Vector元数据版本均被拒绝，失败库、源码和日志保留。",
            "## 复现与原始数据",
            "实现与preset见[修改说明](MIXED_GROUP_PIPE_20261128.zh-CN.md)。"
            "原始配置及快照见[实验目录](results/mixed-group-pipe-20261128/README.zh-CN.md)，"
            "[主矩阵CSV](results/mixed-group-pipe-20261128/main/model-summary.csv)、"
            "[逆序CSV](results/mixed-group-pipe-20261128/main/audit-summary.csv)、"
            "[算子CSV](results/mixed-group-pipe-20261128/main/micro-summary.csv)及"
            "[汇总JSON](results/mixed-group-pipe-20261128/summary.json)。",
        ]
    )
    destination = ROOT.parents[1] / "MIXED_GROUP_PIPE_REPORT_20261128.zh-CN.md"
    destination.write_text("\n\n".join(sections) + "\n")
    print(destination)


if __name__ == "__main__":
    main()

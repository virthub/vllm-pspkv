# ruff: noqa: E501
"""Render report exclusively from this experiment's saved JSON."""

import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / "results/mixed-deep-20261127"


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def reduction(a, b):
    return f"{100 * (1 - b / a):+.2f}%"


def main():
    variants = ("native", "previous_fp16", "optimized_fp16", "previous_int8", "optimized_int8")
    shapes = ((1, 512), (1, 32768), (8, 512), (8, 32768))
    model = {
        (b, length, v): read(ROOT / "model" / f"model-{v}-{b}x{length}.json") for b, length in shapes for v in variants
    }

    def metric(b, length, v, key):
        return model[b, length, v]["summary_median"][key + "_seconds"]

    for value in model.values():
        assert value["validation"]["eligible_for_speedup"], value["validation"]
    env = read(ROOT / "results/environment.json")
    verification = read(ROOT / "results/verify-deep.json")
    stage = read(ROOT / "stage-summary.json")
    audit = read(ROOT / "audit/audit-summary.json")
    rows = []
    for b, length in shapes:
        values = [metric(b, length, v, "decode") for v in variants]
        rows.append([b, length, *[f"{x:.6f}" for x in values], reduction(values[3], values[4])])
    sections = [
        "# 混合 INT8 decode：深流水与阶段计时实测",
        "在 Ascend 910B3 物理 NPU2 现场编译测试。新预设 `deep` / 3999 与归档上一版 `dual_resident` / 1951 对照。\n修改和同步协议见[实现说明](MIXED_DEEP_20261127.zh-CN.md)。旧动态库、旧测试目录保留；未终止其他任务。",
        "## 测试条件",
        "- Qwen3-1.7B，FP16 模型，28 层，16 Q head / 8 KV head，GQA=2，D=128。\n"
        "- 原生 FP16 ACL Graph、旧自制 FP16/INT8、新自制 FP16/INT8 五路；同卡串行。\n"
        "- 原生不加载自制库；没有给原生增加或去除融合。\n"
        "- KV NMSE 5e-5，Q/P NMSE 1e-4，独立 K/V scale 与单/双分量选择不变。\n"
        "- 输出 32 token，预热 1 轮；B8/512 正式 5 轮，其他正式 3 轮，各指标中位数。\n"
        "- B8/512 split=1，其他 split=8；KV 池分别 4/8/4/32 GiB，同一场景各路径一致。\n"
        "- 输出首 token、真实 batch、无抢占、INT8 实际启用与 device status 都有有效性记录。\n"
        "- TTFT 取批内最早 CPU 可见首 token；prefill 是全批首 token barrier，包含调度而非纯设备 prefill；decode 是全批后续 31 token 的墙钟时间。\n"
        "- total 不含模型加载、tokenize、HTTP；各指标独立中位数，不能直接相加。\n"
        "- 本轮不修改 prefill，prefill 小幅变化不可归因于 decode 流水。\n"
        "- 当前分配器仍保留 FP16 跨度，不声称实际 KV 池容量翻倍。",
        f"旧库 SHA256：`{env['library_sha256']['libpspkv-mixed-cube-previous.so']}`。\n"
        f"新库 SHA256：`{env['library_sha256']['libpspkv-mixed-cube.so']}`。",
        "## 完整模型 decode 对照",
        "单位秒。最后一列是新 INT8 相对旧 INT8 耗时降低；原生对照同样为 Graph。",
        table(["B", "输入", "原生 FP16", "旧自制 FP16", "新自制 FP16", "旧 INT8", "新 INT8", "INT8 耗时降低"], rows),
        "## TTFT、prefill 与完整请求",
        "单位秒，保留真实请求测量，未用常数修正 total。",
    ]
    sections.insert(
        2,
        f"固定 split 和精度门限，B1/32K 的 INT8 decode 耗时降低 {reduction(metric(1, 32768, 'previous_int8', 'decode'), metric(1, 32768, 'optimized_int8', 'decode'))}，B8/32K 降低 {reduction(metric(8, 32768, 'previous_int8', 'decode'), metric(8, 32768, 'optimized_int8', 'decode'))}。\n"
        f"逆序复测分别降低 {reduction(audit['1']['previous_int8']['decode_seconds'], audit['1']['optimized_int8']['decode_seconds'])} / {reduction(audit['8']['previous_int8']['decode_seconds'], audit['8']['optimized_int8']['decode_seconds'])}。\n长输入仍慢于同版自制 FP16 和原生 FIA；本轮没有达到长输入量化净加速目标。",
    )
    rows = []
    for b, length in shapes:
        values = [
            metric(b, length, v, k) for k in ("ttft", "prefill", "total") for v in ("previous_int8", "optimized_int8")
        ]
        rows.append([b, length, *[f"{x:.6f}" for x in values], reduction(values[-2], values[-1])])
    sections.append(
        table(
            ["B", "输入", "旧 TTFT", "新 TTFT", "旧 prefill", "新 prefill", "旧 total", "新 total", "total 降低"], rows
        )
    )
    sections += [
        "## 32K 完整模型逆序复测",
        "同一 NPU2，输入32768/输出32；每个 batch 按新版INT8→旧版INT8运行，各预热1轮、正式3轮。split、池大小、精度门限与首轮一致。\n此表独立报告，不与首轮拼接取最好值；仅比较同一次逆序测试内的旧/新路径。单位秒。",
    ]
    rows = []
    for batch in (1, 8):
        old = audit[str(batch)]["previous_int8"]
        new = audit[str(batch)]["optimized_int8"]
        rows.append(
            [
                batch,
                f"{old['decode_seconds']:.6f}",
                f"{new['decode_seconds']:.6f}",
                reduction(old["decode_seconds"], new["decode_seconds"]),
                f"{old['total_seconds']:.6f}",
                f"{new['total_seconds']:.6f}",
                reduction(old["total_seconds"], new["total_seconds"]),
                f"{old['decode_min_seconds']:.6f}–{old['decode_max_seconds']:.6f}",
                f"{new['decode_min_seconds']:.6f}–{new['decode_max_seconds']:.6f}",
            ]
        )
    sections.append(
        table(
            [
                "B",
                "旧decode",
                "新decode",
                "decode降低",
                "旧total",
                "新total",
                "total降低",
                "旧decode范围",
                "新decode范围",
            ],
            rows,
        )
    )
    sections += [
        "## 实际精度路径",
        "INT8 页比例与 QK/PV tile 计数来自最后一个活跃 decode batch，不是整请求累计计数；未将 FP16 回退伪装成量化加速。",
    ]
    rows = []
    for b, length in shapes:
        data = model[b, length, "optimized_int8"]["validation"]["quantization"]
        rows.append(
            [
                b,
                length,
                data["status"],
                f"{100 * data['int8_page_fraction']:.2f}%",
                data["int8_qk_tiles"],
                data["int8_pv_tiles"],
            ]
        )
    sections.append(
        table(["B", "输入", "状态", "活跃页头 INT8 占比（含 FP16 尾页）", "INT8 QK tiles", "INT8 PV tiles"], rows)
    )
    sections += [
        "## 量化新增净差",
        "同版 INT8 − FP16 的差额包含编码、恢复、relay、调度和测量波动，不是单个反量化函数的独立计时。",
    ]
    rows = []
    for b, length in shapes:
        pf, nf, pi, ni = [metric(b, length, v, "decode") for v in variants[1:]]
        rows.append(
            [
                b,
                length,
                f"{1000 * (pi - pf):.3f}",
                f"{1000 * (ni - nf):.3f}",
                f"{100 * (ni / nf - 1):+.2f}%",
                reduction(metric(b, length, "native", "decode"), ni),
            ]
        )
    sections.append(
        table(
            [
                "B",
                "输入",
                "旧 INT8−FP16 / ms",
                "新 INT8−FP16 / ms",
                "新 INT8 慢于同版 FP16",
                "新 INT8 相对原生耗时降低",
            ],
            rows,
        )
    )
    sections += [
        "## 不带插桩的 attention-only 对照",
        "随机输入，KV-head=8、GQA=2、split=8，KV NMSE 4.5e-5；五轮×每轮十次 Graph replay，中位数，单位毫秒。\n该表同一新库中的两种预设控制编译差异；完整模型表使用真正归档旧库。算子 FP16 与原生 FIA 读取相同选中 KV 重建的 FP16 值，以隔离计算/布局成本；完整模型 FP16 则是真正未量化 KV。128K 仅是 attention-only，不是本轮完整模型请求。",
    ]
    rows = []
    fast = read(ROOT / "results/kernel-deep.json")
    for case in fast["records"]:
        m = case["ms"]
        a = m["selected_int8_pair_qk_pv_dual_resident"]
        b = m["selected_int8_pair_qk_pv_deep"]
        rows.append(
            [
                case["batch"],
                case["input_tokens"],
                f"{a:.4f}",
                f"{b:.4f}",
                reduction(a, b),
                f"{m['same_cube_fp16_deep']:.4f}",
                f"{m['stock_fia_fp16']:.4f}",
            ]
        )
    sections.append(table(["B", "输入", "旧预设 INT8", "深流水 INT8", "耗时降低", "深流水 FP16", "原生 FIA"], rows))
    sections.append(
        "短输入算子表使用 split=8，而 B8/512 完整模型使用 split=1；前者每个分片通常0/1页，后者有4/5页，可运行更深流水。两张表不跨设置拼接收益。B1/512 完整模型 split=8 也缺少多页重叠条件，其小幅差异包含波动和编译影响。"
    )
    sections += [
        "## 无阶段插桩 kernel 的设备 profiling",
        "B1/32K 随机输入，eager 下每 kernel 采样三次取平均；Graph 为另一组未启用 profiler 的墙钟中位数。\n活跃周期比例不是整卡占用或峰值吞吐率；MTE2 活跃比例不是 HBM 带宽达成率。不同单元不能简单相加为端到端分摊。",
    ]
    profiling = read(ROOT / "model/profile-summary.json")
    wall = read(ROOT / "model/kernel-profile.json")["records"][0]["ms"]
    rows = []
    for name in [
        "same_cube_fp16_dual_resident",
        "same_cube_fp16_deep",
        "selected_int8_pair_qk_pv_dual_resident",
        "selected_int8_pair_qk_pv_deep",
        "stock_fia_fp16",
    ]:
        result = next(
            r
            for r in profiling
            if r["mode"] == name and ("MixedCube" in r["name"] or r["name"] == "FusedInferAttentionScore")
        )
        rows.append(
            [
                name,
                f"{result['mean_duration_us']:.3f}",
                f"{wall[name]:.4f}",
                f"{result['aic_mac_ratio'] * 100:.2f}%",
                f"{result['aic_mte2_ratio'] * 100:.2f}%",
                f"{result['aiv_vec_ratio'] * 100:.2f}%",
            ]
        )
    sections.append(
        table(["路径", "producer / us", "Graph / ms", "AIC MAC 活跃", "AIC MTE2 活跃", "AIV Vector 活跃"], rows)
    )
    sections.append(
        f"B1/32K 随机输入在这批配套 Graph 测时中，旧/新 INT8 分别约{wall['selected_int8_pair_qk_pv_dual_resident']:.4f}/{wall['selected_int8_pair_qk_pv_deep']:.4f} ms，差距不足0.1%；另一次算子矩阵中为0.83%。该随机负载的收益幅度较小、存在批次波动，不据此宣称稳定的通用提速。完整模型使用实际逐层 Q/K/V，两个数据集分别保留。"
    )
    sections += [
        "## 带插桩的阶段定位",
        "**诊断内核有额外完成屏障和 Scalar 计数，会扰动流水，下面的比例不是无插桩真实请求时间占比。不同 actor 的时间并行，不能相加。**\nB1/32K，统计每个 actor 全部 core 的阶段总时间 / 同 actor 的记录区间。QK 包含随后的预取；q_prepare 包含页表/scale、Q 编码与控制写入，不是纯量化指令时间。",
    ]
    stage_index = {r["variant"]: r for r in stage["records"] if r["batch"] == 1}
    rows = []
    for role, names in [
        ("aiv1", ["q_prepare", "relay", "wait_score", "wait_pv"]),
        ("aic", ["wait_q", "qk_and_prefetch", "wait_p", "pv"]),
        ("aiv0", ["softmax", "p_encode", "p_publish", "wait_pv", "pv_restore"]),
    ]:
        for name in names:
            values = []
            for preset in ["dual_trace", "deep_trace"]:
                item = next(
                    r
                    for r in stage_index["selected_int8_pair_qk_pv_" + preset]["actors"]
                    if r["role"] == role and r["stage"] == name
                )
                values.extend([f"{item['per_call_us']:.3f}", f"{item['fraction_of_actor_span_pct']:.1f}%"])
            rows.append([role, name, *values])
    sections.append(
        table(["Actor", "阶段", "旧每次 / us", "旧 actor 区间占比", "新每次 / us", "新 actor 区间占比"], rows)
    )
    for preset in ["dual_trace", "deep_trace"]:
        r = stage_index["selected_int8_pair_qk_pv_" + preset]["q_i_plus_2_pv_i_overlap"]
        sections.append(
            f"`{preset}`：Q_(i+2) 与 PV_i 的有效采样 {r['samples']} 对，其中 {r['nonzero']} 对存在重叠，平均覆盖 Q 准备区间 {r['mean_query_duration_fraction_pct']:.2f}%。只覆盖每核第一个 job 前八页，且有插桩扰动。"
        )
    sections += [
        "![B1/32K 诊断时间线](results/mixed-deep-20261127/timeline-b1-ctx32768.svg)",
        "## 正确性与输出检查",
        f"NPU 主验证 {len(verification['checks'])} 项通过；另有 writer seal/tail、格式转换、Graph 输入就地更新、scratch 哨兵与严格精度回退等检查；见原始 JSON。\n本地 CPU 单元测试 44 项通过，修改文件 Ruff 与 shell 语法检查通过，未运行整仓测试。",
    ]
    equality = {}
    for b, length in shapes:
        native = model[b, length, "native"]["records"]
        equality[f"{b}x{length}"] = {
            v: all(r["tokens"] == native[0]["tokens"] for r in model[b, length, v]["records"]) for v in variants
        }
    sections.append(
        "性能请求全部轮次与原生的 token 一致性：\n\n"
        + table(["场景", *variants], [[case, *[str(result[v]) for v in variants]] for case, result in equality.items()])
    )
    quality = []
    for folder, input_length in [("model", 135), ("quality-long", 4096)]:
        for task in ("arithmetic", "retrieval"):
            controls = {
                v: read(ROOT / folder / f"quality-{task}-{v}.json")
                for v in ("native", "previous_int8", "optimized_int8")
            }
            ref = controls["native"]["records"][0]["tokens"]
            old = controls["previous_int8"]["records"][0]["tokens"]
            assert all(rec["tokens"] == old for rec in controls["optimized_int8"]["records"]), (
                folder,
                task,
                "new/old quality regression",
            )
            for v, r in controls.items():
                assert r["validation"]["eligible_for_speedup"]
                quality.append(
                    [
                        input_length,
                        task,
                        v,
                        len(r["records"]),
                        all(rec["tokens"] == ref for rec in r["records"]),
                        all(rec["tokens"] == old for rec in r["records"]),
                        r["records"][0]["repetition_4gram"],
                        repr(r["records"][0]["text"][0][:72]),
                    ]
                )
    sections.append(
        table(
            ["输入", "任务", "路径", "正式轮次", "192 token 与原生一致", "与旧 INT8 一致", "重复 4-gram", "输出前缀"],
            quality,
        )
    )
    sections.append(
        "135 输入在 NPU2 上测试；另于空闲 NPU3 进行同卡原生/旧INT8/新INT8的 4K/192 对照，不将两张卡的性能拼接。4K 每个分片有4页以上，能覆盖真实深流水；135 输入在 split=8 时通常不能覆盖这个提前准备阶段。\n这些是固定输入与精度门限的回归检查，不能替代 PPL/NLL、长文 QA 或通用质量评测；重复模板性能提示本身不用于质量结论。"
    )
    sections += [
        "## 两页矩阵布局实验",
        "独立库与独立 operator，在空闲 NPU3 上进行两路同卡比较，不与 NPU2 数据跨卡拼接；不接入生产路由。只计时预编码 QK/PV；Q/P 编码、softmax、P 打包、页表和跨核握手均未计入，不与完整 attention 混作同一指标。",
    ]
    pair = ROOT / "pair-final/pair-layout.json"
    if pair.exists():
        assert (pair.parent / "exit-code").read_text().strip() == "0"
        p = read(pair)
        assert len(p["records"]) == 18
        sections.append(
            table(
                ["Jobs", "每页有效行", "类型", "单页 / us", "两页 / us", "乘积阶段耗时降低"],
                [
                    [
                        r["jobs"],
                        r["rows_per_page"],
                        r["dtype"],
                        f"{r['ms']['one_page'] * 1000:.3f}",
                        f"{r['ms']['two_pages'] * 1000:.3f}",
                        f"{r['reduction_pct']:+.2f}%",
                    ]
                    for r in p["records"]
                ],
            )
        )
        sections.append(
            "两路都对 K/V 各执行两次独立页 DMA，不用一次连续 KV 搬运偏向合并版本。输入物理页仍为 dense 合成 fixture，未模拟随机页表/混合格式/尾页，不能替代生产 paged attention。两路物理 MAC 相同；合并 P 的输入字节翻倍，且表中不含 P 打包。不能据此声称 M=16 空行问题已解决，或未经实现就将乘积阶段收益外推到模型。"
        )
    sections.append(
        "原型首次实验未显式声明 AIC task 类型，发生 AIV/MPU 启动错误；第二次在异步更新打包 P 后 replay 的检查中失败。同一动态库在完成输入更新后通过复测，最终工具显式等待测试输入就绪，并分别校验打包 Q/P。失败日志保留且不作为性能数据；正式深流水库不包含这个独立原型或其测试输入同步。"
    )
    sections += [
        "## 剩余瓶颈与采用范围",
        "- 深流水减少部分串行等待，长输入收益有限。短输入计算页数少，新增调度/编译差异可能带来回退，因此保持显式预设。\n"
        "- Q 编码与 relay 的时间还在。GM 操作不等于一定发生 HBM 往返，本轮未测 L2 命中与实际 HBM 字节。优先考虑让 AIV0 直接读取不可变 V scale，减少 AIV1 读入后再写 GM relay 的一次中转，并保留 replay 元数据一致性检查。该改动本轮未实现。\n"
        "- 简单两页拼接无法减少物理 MAC，仍需衡量有效行布局、P 打包、scale 维持各页独立与跨核交接。完整多页融合内核还未接入。小 GQA 的独立请求不共享 KV，拼 batch 不能免费填满 M；可另研究同一 KV 的多 token query 或按有效 M 选择 Vector/Cube 路径。\n"
        "- 原生 FIA 在长上下文仍明显更快；本轮不是达到原生速度的完成声明。\n"
        "- 继续用同版自制 FP16 与 INT8 对照区分公共 attention 成本和量化净开销。不要把对旧自制版本的提升说成量化相对原生的净收益。",
        "## 原始数据与复现",
        "- [主验证与无插桩算子数据](results/mixed-deep-20261127/results/)\n"
        "- [完整模型与短提示质量数据](results/mixed-deep-20261127/model/)\n"
        "- [4K/192 质量数据](results/mixed-deep-20261127/quality-long/)\n"
        "- [逆序复测](results/mixed-deep-20261127/audit/)\n"
        "- [阶段 JSON](results/mixed-deep-20261127/stage-summary.json) · [阶段 CSV](results/mixed-deep-20261127/stage-summary.csv)\n"
        "- [源码补丁](results/mixed-deep-20261127/changes.patch) · [CPU 检查记录](results/mixed-deep-20261127/cpu-checks.json)\n"
        "- [复现与修改说明](MIXED_DEEP_20261127.zh-CN.md)\n\n"
        "完整控制器退出码、动态库和源码 SHA256 随结果保留；测试结束释放本轮自己创建的 worker。",
    ]
    (BASE / "MIXED_DEEP_REPORT_20261127.zh-CN.md").write_text("\n\n".join(sections) + "\n")
    (ROOT / "quality-equality.json").write_text(
        json.dumps(dict(performance=equality, quality=quality), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

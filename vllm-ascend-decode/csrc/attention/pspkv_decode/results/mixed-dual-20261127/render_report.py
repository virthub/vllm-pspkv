# ruff: noqa: E501
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / "results/mixed-dual-20261127"


def read(path):
    return json.loads(path.read_text())


def model(folder, variant, batch, length):
    return read(ROOT / folder / f"model-{variant}-{batch}x{length}.json")


def metric(folder, variant, batch, length, field):
    return model(folder, variant, batch, length)["summary_median"][field + "_seconds"]


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def reduction(old, new):
    return f"{100 * (1 - new / old):+.2f}%"


def main():
    shapes = ((1, 512), (1, 32768), (8, 512), (8, 32768))
    variants = (
        "native",
        "previous_fp16",
        "optimized_fp16",
        "previous_int8",
        "optimized_int8",
    )
    env = read(ROOT / "environment.json")
    verification = read(ROOT / "verification-summary.json")
    sections = [
        "# 混合INT8 decode：双Vector协作与均衡split实测",
        (
            "本轮在Ascend 910B3物理NPU2现场编译和测试。AIV1承担Q准备，AIV0承担score恢复、softmax/P编码及输出累加。\n"
            "实现、同步协议和复现见[修改说明](MIXED_DUAL_20261127.zh-CN.md)。旧源码、旧动态库和旧测试目录保留；未停止其他任务。"
        ),
        "## 比较条件",
        (
            "- Qwen3-1.7B，FP16模型计算，28层，16 Q head / 8 KV head，GQA=2，D=128。\n"
            "- 原生FP16 Graph、上一版自制FP16/INT8、新版自制FP16/INT8五个控制，同一物理卡串行运行。\n"
            "- 原生不加载自制动态库。旧预设927，新预设1951；每一版的FP16/INT8使用相同预设。\n"
            "- KV NMSE门限5e-5，Q/P门限1e-4；精度选择、独立K/V scale、双分量表示保持不变。\n"
            "- 输出32 token，预热1轮；B8/512正式5轮，其余正式3轮，各指标取中位数。\n"
            "- 主表B8短输入split=1，其余split=8；单独补测split=5，所有控制同时改变该参数。\n"
            "- KV池依次4/8/4/32 GiB，同一场景各路径相同；检查实际batch、首token、容量及无抢占。\n"
            "- 分配器仍保留FP16跨度，本轮不声称实际KV池容量翻倍。\n"
            "- TTFT为CPU可见首token，prefill为全部首token的barrier，decode为其后的后缀。\n"
            "  Total不含加载模型、tokenize及HTTP。各指标分别取中位数，中位数之和未必等于total中位数。\n"
            "- 未改prefill算法，其时延变化包含运行波动；不将其小幅变化归因于本轮decode流水。"
        ),
        (
            f"旧库SHA256：`{env['library_sha256']['libpspkv-mixed-cube-previous.so']}`。\n"
            f"新库SHA256：`{env['library_sha256']['libpspkv-mixed-cube.so']}`。"
        ),
        "## 主矩阵：完整模型decode",
        "单位秒。最后一列是新INT8相对旧INT8的耗时降低。所有路径均为Graph。",
    ]
    old_b1 = metric("model", "previous_int8", 1, 32768, "decode")
    new_b1 = metric("model", "optimized_int8", 1, 32768, "decode")
    old_b8 = metric("model", "previous_int8", 8, 32768, "decode")
    new_b8 = metric("model", "optimized_int8", 8, 32768, "decode")
    split_old = metric("tuned", "previous_int8", 1, 32768, "decode")
    split_new = metric("tuned", "optimized_int8", 1, 32768, "decode")
    sections.insert(
        2,
        f"固定主表split设置，32K输入的INT8完整模型decode，B1降低{reduction(old_b1, new_b1)}，B8降低{reduction(old_b8, new_b8)}。\n"
        "同版FP16也有小幅改善，INT8相对FP16的净时间差缩小，但长输入仍慢于原生与同版自制FP16。\n"
        "短输入INT8基本持平，B8短输入FP16有小幅回退，因此不将新预设设为全场景默认。\n\n"
        f"B1再采用均衡split=5，新INT8 decode为{split_new:.6f}秒，比旧版split=8降低{reduction(old_b1, split_new)}；\n"
        f"旧版自身从split=8调整到5也能降低{reduction(old_b1, split_old)}。两项组合收益不能全部归因于双Vector或KV量化。",
    )
    rows = []
    for batch, length in shapes:
        vals = [metric("model", v, batch, length, "decode") for v in variants]
        rows.append([batch, length, *[f"{x:.6f}" for x in vals], reduction(vals[3], vals[4])])
    sections.append(
        table(
            [
                "B",
                "输入",
                "原生FP16",
                "旧自制FP16",
                "新自制FP16",
                "旧INT8",
                "新INT8",
                "INT8降低",
            ],
            rows,
        )
    )
    sections += [
        "## INT8的TTFT、prefill与完整请求",
        "单位秒；此表保持原始实测值，不用固定prefill常数改写total。",
    ]
    rows = []
    for batch, length in shapes:
        old = model("model", "previous_int8", batch, length)["summary_median"]
        new = model("model", "optimized_int8", batch, length)["summary_median"]
        vals = [val[field + "_seconds"] for field in ("ttft", "prefill", "total") for val in (old, new)]
        rows.append(
            [
                batch,
                length,
                *[f"{x:.6f}" for x in vals],
                reduction(old["total_seconds"], new["total_seconds"]),
            ]
        )
    sections.append(
        table(
            [
                "B",
                "输入",
                "旧TTFT",
                "新TTFT",
                "旧prefill",
                "新prefill",
                "旧total",
                "新total",
                "total降低",
            ],
            rows,
        )
    )
    sections += [
        "## 区分公共attention成本与量化新增成本",
        (
            "以下差额是同版本、同预设INT8与FP16完整decode的净差，包含编码、恢复、relay、调度差异和测量波动；\n"
            "不是某个反量化函数的独立计时。短请求的小差额尤其不能视为确定的量化净收益。"
        ),
    ]
    rows = []
    for batch, length in shapes:
        old_f, new_f, old_i, new_i = [metric("model", v, batch, length, "decode") for v in variants[1:]]
        rows.append(
            [
                batch,
                length,
                f"{1000 * (old_i - old_f):.3f}",
                f"{1000 * (new_i - new_f):.3f}",
                f"{100 * (new_i / new_f - 1):+.2f}%",
            ]
        )
    sections.append(
        table(
            [
                "B",
                "输入",
                "旧INT8−旧FP16 / ms",
                "新INT8−新FP16 / ms",
                "新INT8慢于同版FP16",
            ],
            rows,
        )
    )
    sections += [
        "## split=5完整模型补测",
        "B1/32K，输出32，全部五路使用split=5，单位秒。该组与主表分开，避免只调整量化路径的参数。",
    ]
    rows = []
    for variant in variants:
        d = model("tuned", variant, 1, 32768)["summary_median"]
        rows.append(
            [
                variant,
                *[f"{d[k + '_seconds']:.6f}" for k in ("ttft", "prefill", "decode", "total")],
            ]
        )
    sections.append(table(["路径", "TTFT", "Prefill barrier", "Decode", "Total"], rows))
    sections += [
        "## 4K/8K边界补测",
        "B1、split=8、32输出，3轮中位数，单位秒。只测离散长度，不据此宣称统一长度阈值。",
    ]
    rows = []
    for length in (4096, 8192):
        ds = [model("boundary", v, 1, length)["summary_median"] for v in ("native", "optimized_fp16", "optimized_int8")]
        rows.append(
            [
                length,
                *[f"{d['decode_seconds']:.6f}" for d in ds],
                *[f"{d['total_seconds']:.6f}" for d in ds],
                reduction(ds[0]["total_seconds"], ds[2]["total_seconds"]),
            ]
        )
    sections.append(
        table(
            [
                "输入",
                "原生decode",
                "新FP16 decode",
                "新INT8 decode",
                "原生total",
                "新FP16 total",
                "新INT8 total",
                "INT8 total降低",
            ],
            rows,
        )
    )
    sections += [
        "### 4K逆序五轮复测",
        "首轮原生4K比上一轮偏慢，另按INT8→原生→自制FP16顺序各测5轮；所有原始结果保留。单位秒。",
    ]
    rows = []
    for variant in ("native", "optimized_fp16", "optimized_int8"):
        data = model("boundary-audit", variant, 1, 4096)
        ds = data["summary_median"]
        lower = min(r["decode_seconds"] for r in data["records"])
        upper = max(r["decode_seconds"] for r in data["records"])
        rows.append(
            [
                variant,
                *[f"{ds[k + '_seconds']:.6f}" for k in ("ttft", "prefill", "decode", "total")],
                f"{lower:.6f}–{upper:.6f}",
            ]
        )
    sections.append(table(["路径", "TTFT", "Prefill", "Decode", "Total", "Decode范围"], rows))
    native = metric("boundary-audit", "native", 1, 4096, "total")
    quant = metric("boundary-audit", "optimized_int8", 1, 4096, "total")
    sections.append(
        f"逆序复测的INT8完整请求相对原生耗时降低为{reduction(native, quant)}。两组结果不拼接取最好值，也未估计统计置信区间。\n"
        "原生时延在两组及前一轮之间有可见波动。这里仅报告当前配置下的观察，同版自制FP16仍更快，不能作为量化净加速的证明。"
    )
    sections += [
        "## 算子消融",
        (
            "随机KV，seed=513，8 KV head、GQA=2、split=8，KV门限4.5e-5，Q/P门限1e-4，Graph 5轮、每轮10次。\n"
            "所有列来自同一新库。FP16控制由相同压缩KV重建，用来隔离计算/布局成本；完整模型FP16则是真正未量化KV。\n"
            "128K仅为算子测试，不是本轮完整模型请求。单位毫秒。"
        ),
    ]
    rows = []
    for r in read(ROOT / "kernel-dual.json")["records"]:
        ms = r["ms"]
        vals = [ms["same_cube_fp16_" + n] for n in ("stream_resident", "dual_resident")]
        vals += [ms["selected_int8_pair_qk_pv_" + n] for n in ("stream_resident", "dual_resident")]
        rows.append(
            [
                r["batch"],
                r["input_tokens"],
                *[f"{x:.5f}" for x in vals],
                reduction(vals[2], vals[3]),
                f"{ms['stock_fia_fp16']:.5f}",
            ]
        )
    sections.append(
        table(
            [
                "B",
                "输入",
                "927 FP16",
                "1951 FP16",
                "927 INT8",
                "1951 INT8",
                "INT8降低",
                "原生FIA",
            ],
            rows,
        )
    )
    sections.append(
        "关闭Q驻留的1439也保留为消融。个别随机场景INT8稍快，但主矩阵统一1951，以保持旧新版的Q驻留配置一致，完整JSON保留所有值。"
    )
    sections += [
        "## GQA=7算子补测",
        "4 KV head、28 Q head，测试更高的有效行占比；仍为随机tile，并非完整Qwen2.5-7B模型。单位毫秒。",
    ]
    rows = []
    for path in sorted((ROOT / "tuned").glob("kernel-gqa7-*.json")):
        for r in read(path)["records"]:
            ms = r["ms"]
            vals = [
                ms[prefix + n]
                for prefix in ("same_cube_fp16_", "selected_int8_pair_qk_pv_")
                for n in ("stream_resident", "dual_resident")
            ]
            rows.append(
                [
                    r["batch"],
                    r["splits"],
                    *[f"{x:.5f}" for x in vals],
                    reduction(vals[2], vals[3]),
                    f"{ms['stock_fia_fp16']:.5f}",
                ]
            )
    sections.append(
        table(
            [
                "B",
                "split",
                "927 FP16",
                "1951 FP16",
                "927 INT8",
                "1951 INT8",
                "INT8降低",
                "原生FIA",
            ],
            rows,
        )
    )
    sections += [
        "## 设备profiling",
        "B1/32K，随机KV。eager采样每kernel 3次取平均，Graph为另外未采样的墙钟中位数。两者不能直接相减拆出launch开销。\n此处927是新库中的旧特化；完整模型的旧控制则加载归档动态库。",
    ]
    profiles = read(ROOT / "model/profile-summary.json")
    timing = read(ROOT / "model/kernel-profile.json")["records"][0]["ms"]
    rows = []
    for name in (
        "same_cube_fp16_stream_resident",
        "same_cube_fp16_dual_resident",
        "selected_int8_pair_qk_pv_stream_resident",
        "selected_int8_pair_qk_pv_dual_resident",
        "stock_fia_fp16",
    ):
        selected = [r for r in profiles if r["mode"] == name]
        producer = next(r for r in selected if "MixedCube" in r["name"] or r["name"] == "FusedInferAttentionScore")
        merge = next((r for r in selected if "MergeDecode" in r["name"]), None)
        rows.append(
            [
                name,
                f"{producer['mean_duration_us']:.3f}",
                f"{merge['mean_duration_us']:.3f}" if merge else "内部完成",
                f"{timing[name]:.6f}",
                f"{100 * producer['aic_mac_ratio']:.2f}%",
                f"{100 * producer['aic_mte2_ratio']:.2f}%",
                f"{100 * producer['aiv_vec_ratio']:.2f}%",
            ]
        )
    sections.append(
        table(
            [
                "路径",
                "producer / μs",
                "merge / μs",
                "Graph / ms",
                "AIC MAC活跃",
                "AIC MTE2活跃",
                "AIV Vector活跃",
            ],
            rows,
        )
    )
    sections.append(
        "这些是采样算子的活跃周期比例，不是整卡核心占用或峰值算力达成率；MTE2比例也不是HBM带宽达成率。\n各单元可以重叠，比例及活跃时间不能相加成为端到端时间分摊。原生FIA无需达到100% MAC活跃也能更快。"
    )
    previous = next(
        r for r in profiles if r["mode"] == "selected_int8_pair_qk_pv_stream_resident" and "MixedCube" in r["name"]
    )
    current = next(
        r for r in profiles if r["mode"] == "selected_int8_pair_qk_pv_dual_resident" and "MixedCube" in r["name"]
    )
    sections.append(
        f"INT8的AIV MTE2平均活跃时间由{previous['aiv_mte2_time(us)']:.2f}升到{current['aiv_mte2_time(us)']:.2f}微秒，"
        f"MTE3由{previous['aiv_mte3_time(us)']:.2f}升到{current['aiv_mte3_time(us)']:.2f}微秒。\n"
        "Relay确实增加了搬运开销；本轮收益来自更好的重叠，不能表述为GM总传输量进一步下降。"
    )
    sections += [
        "## 实现成本与剩余限制",
        (
            "- AIV1现在承担真实Q算术；AIV0保持原softmax顺序。Q/P精度保护仍在，不用放宽门限换速度。\n"
            "- 两个704-byte relay每core占1408 B，总28,160 B，位于既有2 MiB scratch空余区域，没有新增热路径host分配。\n"
            "- Relay增加GM读写：INT8页传128 B header和512 B V scale，另在job最后传64 B诊断。\n"
            "  没有测量其HBM实际字节或L2命中率，不能将每次GM操作都等同于HBM往返。\n"
            "- 每页四个逻辑交接仍在；当前AIV1等PV完成后才进入下一轮，更深的准备/计算流水尚未实现。\n"
            "- 物理M=16未改变，GQA=2时FP16只有2行、双分量INT8只有4行有效。简单拼四页会产生跨页无用乘积，\n"
            "  总物理乘法数可以与旧填充基线相当，但若导出完整score会由8 KiB增到32 KiB，需对子块和P布局另作设计。\n"
            "  本轮未实现多页矩阵kernel，不能声称已解决填充浪费；静态核算见layout-cost.json。\n"
            "- 新预设为显式选项，默认值不变；短输入无收益或回退的结果保留，不能将长输入结果外推到所有负载。"
        ),
        "## 正确性和生成检查",
        (
            f"{verification['cpu_checks']}项独立CPU检查、{verification['npu_checks']}组NPU主检查、{verification['writer_head_checks']}组writer head tile检查通过。\n"
            "覆盖GQA1/2/7/8、split1/4/8/32、FP16/INT8/自适应、严格零门限、非法页及NaN尾部。\n"
            "新路径与原算术参考逐位核对；Graph重放修改Q、length、block table，并检查封页、页重用和scratch哨兵。\n"
            "Python Ruff/格式及shell语法检查通过，未运行整仓pytest。"
        ),
        (
            f"性能配置共{verification['performance_configs']}组，与各自原生逐token相同：`{verification['all_performance_outputs_equal']}`。\n"
            "另用135输入/192输出的算术与检索，各路径各2轮。以下为整段输出与原生完全相同的轮数。"
        ),
    ]
    rows = []
    for q in read(ROOT / "quality-summary.json"):
        rows.append(
            [
                q["task"],
                q["variant"],
                f"{sum(q['equal_native'])}/{len(q['equal_native'])}",
                str(q["repetition_4gram"]),
            ]
        )
    sections.append(table(["任务", "路径", "192 token全等轮数", "重复4-gram"], rows))
    sections.append(
        "这些有限提示和固定输出长度不足以替代PPL/NLL、长文QA或通用任务质量评估；强制续写和重复提示使原生也有高重复率。"
    )
    sections += [
        "## 产物与复现",
        (
            "- [完整主矩阵](results/mixed-dual-20261127/model/COMPARISON.md)及[CSV](results/mixed-dual-20261127/model/model-summary.csv)\n"
            "- [split=5对照](results/mixed-dual-20261127/tuned/COMPARISON.md)、[4K/8K边界](results/mixed-dual-20261127/boundary/COMPARISON.md)\n"
            "- [4K逆序五轮复测](results/mixed-dual-20261127/boundary-audit/COMPARISON.md)\n"
            "- [算子JSON](results/mixed-dual-20261127/kernel-dual.json)、[算子CSV](results/mixed-dual-20261127/kernel-summary.csv)\n"
            "- [NPU正确性](results/mixed-dual-20261127/verify-dual.json)、[CPU检查](results/mixed-dual-20261127/cpu-validation.json)\n"
            "- [设备采样](results/mixed-dual-20261127/model/profile-summary.json)、[生成检查](results/mixed-dual-20261127/quality-summary.json)\n"
            "- [源码差异](results/mixed-dual-20261127/changes.patch)、[变更哈希](results/mixed-dual-20261127/changes-manifest.json)\n"
            "- [验证汇总](results/mixed-dual-20261127/verification-summary.json)、[分析脚本](results/mixed-dual-20261127/analyze.py)"
        ),
        (
            "服务器目录：`/root/zhang/pspkv-mixed-dual-20261127`，源码在`source`，新旧库在`assets`。\n"
            "原始运行分别位于`model/results`、`tuned/results`和`boundary/results`。评审副本保存于源码文档的results目录。\n"
            "所有本轮controller正常退出，自有worker已停止；结束时状态见[资源快照](results/mixed-dual-20261127/final-resource.txt)。"
        ),
    ]
    (BASE / "MIXED_DUAL_REPORT_20261127.zh-CN.md").write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()

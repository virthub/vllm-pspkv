"""Summarize measured results; keep operator, model and quality scopes separate."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("--quality-root", type=Path)
args = parser.parse_args()
root = args.root
quality_root = args.quality_root or root / "quality"

for path in (*root.glob("model-*.json"), *root.glob("audit-*.json")):
    data = json.loads(path.read_text())
    assert data["validation"]["eligible_for_speedup"], (path, data["validation"])
    assert data["graph"] and data["output_tokens"] == 32


def read(path):
    return json.loads(path.read_text())


def percent(new, old):
    return 100 * (1 - new / old)


models = []
for batch, length in ((1, 512), (1, 32768), (8, 512), (8, 32768)):
    suffix = f"{batch}x{length}"
    paths = {
        v: root / f"model-{v}-{suffix}.json"
        for v in ("native", "previous_int8", "optimized_int8")
    }
    if not all(p.exists() for p in paths.values()):
        continue
    data = {k: read(p) for k, p in paths.items()}
    for d in data.values():
        assert d["validation"]["eligible_for_speedup"], d["validation"]
    old, new, native = (
        data[v]["summary_median"] for v in ("previous_int8", "optimized_int8", "native")
    )
    for d in data.values():
        assert (d["batch"], d["input_tokens"], d["output_tokens"]) == (
            batch,
            length,
            32,
        )
        assert (
            d["graph"] and d["kv_nmse"] == 5e-5 and d["q_nmse"] == d["p_nmse"] == 1e-4
        )
        assert d["kv_bytes"] == data["native"]["kv_bytes"]
    a, b = data["previous_int8"]["records"], data["optimized_int8"]["records"]
    assert len(a) == len(b)
    equal = all(x["tokens"] == y["tokens"] for x, y in zip(a, b))
    assert equal, suffix
    row = dict(
        batch=batch,
        input_tokens=length,
        old=old,
        new=new,
        native=native,
        decode_reduction_pct=percent(new["decode_seconds"], old["decode_seconds"]),
        total_reduction_pct=percent(new["total_seconds"], old["total_seconds"]),
        total_slower_than_native_pct=100
        * (new["total_seconds"] / native["total_seconds"] - 1),
        decode_slower_than_native_pct=100
        * (new["decode_seconds"] / native["decode_seconds"] - 1),
        generated_tokens_equal_to_old=equal,
        old_total_range=[min(r["total_seconds"] for r in a), max(r["total_seconds"] for r in a)],
        new_total_range=[min(r["total_seconds"] for r in b), max(r["total_seconds"] for r in b)],
        old_prefill_range=[min(r["prefill_seconds"] for r in a), max(r["prefill_seconds"] for r in a)],
        new_prefill_range=[min(r["prefill_seconds"] for r in b), max(r["prefill_seconds"] for r in b)],
        old_decode_range=[
            min(r["decode_seconds"] for r in a),
            max(r["decode_seconds"] for r in a),
        ],
        new_decode_range=[
            min(r["decode_seconds"] for r in b),
            max(r["decode_seconds"] for r in b),
        ],
    )
    models.append(row)

inverse = []
for batch in (1, 8):
    paths = {
        v: root / f"audit-{v}-{batch}x32768.json"
        for v in ("native", "previous_int8", "optimized_int8")
    }
    if not all(p.exists() for p in paths.values()):
        continue
    d = {v: read(p) for v, p in paths.items()}
    for x in d.values():
        assert x["validation"]["eligible_for_speedup"]
    old, new, native = (
        d[v]["summary_median"] for v in ("previous_int8", "optimized_int8", "native")
    )
    assert all(
        x["tokens"] == y["tokens"]
        for x, y in zip(d["previous_int8"]["records"], d["optimized_int8"]["records"])
    )
    inverse.append(
        dict(
            batch=batch,
            old=old,
            new=new,
            native=native,
            decode_reduction_pct=percent(new["decode_seconds"], old["decode_seconds"]),
            total_reduction_pct=percent(new["total_seconds"], old["total_seconds"]),
            total_slower_than_native_pct=100
            * (new["total_seconds"] / native["total_seconds"] - 1),
        )
    )

quality = []
for task in ("natural", "arithmetic", "retrieval"):
    paths = {
        v: quality_root / f"quality-{task}-{v}.json"
        for v in ("native", "previous_int8", "optimized_int8")
    }
    if not all(p.exists() for p in paths.values()):
        continue
    data = {v: read(p) for v, p in paths.items()}
    old, new, native = (data[v] for v in ("previous_int8", "optimized_int8", "native"))
    assert len(old["records"]) == len(new["records"]) == len(native["records"]) == 2
    assert old["prompt_sha256"] == new["prompt_sha256"] == native["prompt_sha256"]
    for d in data.values():
        assert d["validation"]["eligible_for_speedup"]
        assert d["decode_logprobs"] and d["output_tokens"] == 192
        assert all(
            math.isfinite(value)
            for record in d["records"]
            for output in record["decode_nll"]
            for value in output["token_nll"]
        )
    tokens_equal = all(
        a["tokens"] == b["tokens"] for a, b in zip(old["records"], new["records"])
    )
    nll_equal = all(
        a["decode_nll"] == b["decode_nll"]
        for a, b in zip(old["records"], new["records"])
    )
    assert tokens_equal and nll_equal, (task, tokens_equal, nll_equal)
    for r in new["records"]:
        assert len(r["tokens"]) == 1 and len(r["tokens"][0]) == 192
        assert len(r["decode_nll"]) == 1 and len(r["decode_nll"][0]["token_nll"]) == 192
    first_diffs = []
    for a, b in zip(native["records"], new["records"]):
        first_diffs.append(
            next(
                (
                    i + 1
                    for i, (x, y) in enumerate(zip(a["tokens"][0], b["tokens"][0]))
                    if x != y
                ),
                None,
            )
        )
    quality.append(
        dict(
            task=task,
            rounds=2,
            output_tokens=192,
            recorded_nll_tokens_per_round=192,
            post_prefill_nll_tokens_per_round=191,
            tokens_equal_to_old=tokens_equal,
            recorded_nll_equal_to_old=nll_equal,
            first_different_token_from_native=first_diffs,
            old_mean_nll=[r["decode_nll"][0]["mean_nll"] for r in old["records"]],
            new_mean_nll=[r["decode_nll"][0]["mean_nll"] for r in new["records"]],
        )
    )

profile = []
metrics = (
    "Duration(us)",
    "aic_mac_time(us)",
    "aic_scalar_time(us)",
    "aic_mte1_time(us)",
    "aic_mte2_time(us)",
    "aic_fixpipe_time(us)",
    "aiv_vec_time(us)",
    "aiv_scalar_time(us)",
    "aiv_mte2_time(us)",
    "aiv_mte3_time(us)",
)
for path in sorted(
    root.glob("profiles-b*/b*-ctx32768/*/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
):
    rows = list(csv.DictReader(path.open()))
    for name in sorted(set(r["Name"] for r in rows)):
        matched = [r for r in rows if r["Name"] == name]
        item = dict(
            batch=int(path.parts[-5].split("-")[0][1:]),
            mode=path.parts[-4],
            name=name,
            samples=len(matched),
        )
        for key in metrics:
            values = [
                float(r[key]) for r in matched if r.get(key) not in (None, "", "N/A")
            ]
            if values:
                item[key] = statistics.mean(values)
        profile.append(item)

summary = dict(models=models, inverse=inverse, quality=quality, profile=profile)
(root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(
    json.dumps(
        dict(
            models=[
                {
                    k: v
                    for k, v in r.items()
                    if k
                    in (
                        "batch",
                        "input_tokens",
                        "decode_reduction_pct",
                        "total_reduction_pct",
                        "total_slower_than_native_pct",
                    )
                }
                for r in models
            ],
            inverse=inverse,
            quality=quality,
        ),
        indent=2,
    )
)

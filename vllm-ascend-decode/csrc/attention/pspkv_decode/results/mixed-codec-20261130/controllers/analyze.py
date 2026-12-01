"""Summarize completed, admitted runs; keep quality-only timings separate."""

import argparse
import json
import math
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def first_difference(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b), None)


def models(folder):
    result = []
    for prefix in ("model", "audit"):
        for shape in ("1x32768", "8x32768"):
            names = ("native", "previous_int8", "optimized_int8")
            data = {n: read(folder / f"{prefix}-{n}-{shape}.json") for n in names}
            if not all(data.values()):
                continue
            assert all(x["validation"]["eligible_for_speedup"] for x in data.values())
            assert len({x["prompt_sha256"] for x in data.values()}) == 1
            assert len({(x["batch"], x["input_tokens"], x["output_tokens"]) for x in data.values()}) == 1
            assert all(x["graph"] and not x["decode_logprobs"] for x in data.values())
            old, new, native = (data[n]["summary_median"] for n in ("previous_int8", "optimized_int8", "native"))
            same = {}
            for n in ("previous_int8", "optimized_int8"):
                same[n] = all(
                    a["tokens"] == b["tokens"] for a, b in zip(data[n]["records"], data["native"]["records"], strict=True)
                )
            result.append(dict(
                order=prefix,
                shape=shape,
                seconds={n: data[n]["summary_median"] for n in names},
                decode_reduction_pct=100 * (1 - new["decode_seconds"] / old["decode_seconds"]),
                total_reduction_pct=100 * (1 - new["total_seconds"] / old["total_seconds"]),
                decode_contribution_at_old_prefill_pct=100 * (old["decode_seconds"] - new["decode_seconds"]) / old["total_seconds"],
                native_decode_gap_pct=100 * (new["decode_seconds"] / native["decode_seconds"] - 1),
                native_total_gap_pct=100 * (new["total_seconds"] / native["total_seconds"] - 1),
                same_tokens_as_native=same,
                libraries={n: data[n]["library_sha256"] for n in names},
                splits={n: data[n]["splits"] for n in names},
            ))
    return result


def quality(folder):
    result = []
    for task in ("natural", "arithmetic", "retrieval"):
        for kind in ("teacher", "quality"):
            names = ("native", "previous_int8", "optimized_int8")
            data = {n: read(folder / f"{kind}-{task}-{n}.json") for n in names}
            if not all(data.values()):
                continue
            assert len({x["prompt_sha256"] for x in data.values()}) == 1
            if kind == "teacher":
                assert all(x["teacher_force"]["verified"] and x["teacher_force"]["logits_unmodified"] for x in data.values())
                assert all(x["runtime_admission"]["eligible_for_speedup"] for x in data.values())
                assert all(not x["validation"]["eligible_for_speedup"] for x in data.values())
                assert len({x["teacher_force"]["targets_file_sha256"] for x in data.values()}) == 1
            else:
                assert all(x["validation"]["eligible_for_speedup"] for x in data.values())
            rounds = []
            for old, new, native in zip(*(data[n]["records"] for n in ("previous_int8", "optimized_int8", "native")), strict=True):
                same_context = old["tokens"] == new["tokens"]
                row = dict(
                    round=old["round"],
                    new_same_tokens_as_previous=same_context,
                    previous_first_difference_vs_native=first_difference(old["tokens"][0], native["tokens"][0]),
                    new_first_difference_vs_native=first_difference(new["tokens"][0], native["tokens"][0]),
                    new_first_difference_vs_previous=first_difference(new["tokens"][0], old["tokens"][0]),
                )
                if kind == "teacher" or same_context:
                    delta = [b - a for a, b in zip(old["decode_nll"][0]["token_nll"], new["decode_nll"][0]["token_nll"], strict=True)]
                    assert all(math.isfinite(x) for x in delta)
                    row.update(
                        mean_target_nll_delta=statistics.mean(delta),
                        mean_abs_target_nll_delta=statistics.mean(abs(x) for x in delta),
                        max_target_nll_regression=max(delta),
                        max_abs_target_nll_delta=max(abs(x) for x in delta),
                    )
                    if kind == "teacher":
                        gate = data["optimized_int8"]["teacher_force"]
                        row["predeclared_teacher_gate_passed"] = (
                            row["mean_target_nll_delta"] <= gate["max_mean_nll_regression"]
                            and row["max_target_nll_regression"] <= gate["max_token_nll_regression"]
                        )
                if kind == "quality":
                    row["text_prefix"] = {n: data[n]["records"][old["round"]]["text"][0][:80] for n in names}
                rounds.append(row)
            result.append(dict(task=task, kind=kind, input_tokens=data["native"]["input_tokens"], rounds=rounds))
    return result


def kernels(folder):
    result = []
    for path in sorted(folder.glob("screen-r*-b*.json")):
        for row in read(path)["records"]:
            ms = row["ms"]
            baseline = ms["selected_int8_pair_qk_pv_group4_exchange_banks_events_value"]
            result.append(dict(
                file=path.name, batch=row["batch"], splits=row["splits"], ms=ms,
                reduction_pct={name: 100 * (1 - value / baseline) for name, value in ms.items()},
            ))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = dict(
        models={p.parent.name: models(p) for p in args.root.glob("*/results") if any(p.glob("model-*.json"))},
        quality={p.parent.name: quality(p) for p in args.root.glob("*/results") if any(p.glob("teacher-*.json"))},
        kernels=kernels(args.root / "results"),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for folder, rows in result["models"].items():
        for row in rows:
            print("MODEL", folder, row["order"], row["shape"], {k: round(row[k], 4) for k in ("decode_reduction_pct", "total_reduction_pct", "native_total_gap_pct")} )
    for folder, rows in result["quality"].items():
        for row in rows:
            print("QUALITY", folder, row["task"], row["kind"], [{k: v for k, v in x.items() if k != "text_prefix"} for x in row["rounds"]])


if __name__ == "__main__":
    main()

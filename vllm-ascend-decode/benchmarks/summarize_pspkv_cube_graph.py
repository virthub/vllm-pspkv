# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Print model and operator comparisons; never mix their time denominators."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--operators", action="store_true")
    args = parser.parse_args()
    models = {}
    for path in sorted(args.results.glob("model-*-b*-*.json")):
        data = json.loads(path.read_text())
        if "summary_median" not in data:
            continue
        shape = data["model"], data["batch"], data["input_tokens"], data["output_tokens"]
        mode = path.name.split("-b", 1)[0].removeprefix("model-")
        models.setdefault(shape, {})[mode] = (data, path)
    rows = []
    print("MODEL TIMES (seconds); positive percentage = latency reduction")
    print(
        "Model | B | Input | Out | Mode | TTFT | Prefill* | Decode* | Total | "
        "Total vs native graph | Tokens equal to C8 eager"
    )
    print("* B>1: prefill ends at the last request's first token; decode is the prefill-free suffix.")
    for (model, batch, context, output), methods in sorted(models.items()):
        baseline = methods.get("native-graph")
        control = methods.get("vector-eager")
        for mode, (data, path) in methods.items():
            metric = data["summary_median"]
            if baseline and baseline[0]["prompt_sha256"] != data["prompt_sha256"]:
                raise ValueError(f"Prompt mismatch in {path}")
            reduction = (
                100 * (1 - metric["total_seconds"] / baseline[0]["summary_median"]["total_seconds"])
                if baseline
                else None
            )
            equal = None
            if control and mode.startswith(("cube-", "vector-")):
                reference = control[0]["records"][0]["tokens"]
                equal = all(record["tokens"] == reference for record in data["records"])
            row = dict(
                model=model,
                batch=batch,
                input_tokens=context,
                output_tokens=output,
                mode=mode,
                **metric,
                total_reduction_pct_vs_native_graph=reduction,
                tokens_equal_to_c8_eager=equal,
                source=str(path),
            )
            rows.append(row)
            delta = "—" if reduction is None else f"{reduction:+.2f}%"
            print(
                f"{Path(model).name} | {batch} | {context} | {output} | {mode} | {metric['ttft_seconds']:.4f} | "
                f"{metric['prefill_seconds']:.4f} | {metric['decode_seconds']:.4f} | "
                f"{metric['total_seconds']:.4f} | {delta} | {equal}"
            )
    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for path in sorted(args.results.glob("matrix*.json")) if args.operators else []:
        data = json.loads(path.read_text())
        if data.get("kind") != "attention_only":
            continue
        print(f"\nATTENTION ONLY: {path.name} (milliseconds)")
        print("B | Context | Splits | Vector graph | Cube graph | FIA FP16 graph | Cube vs vector | Cube vs FIA")
        for r in data["performance"]:
            m = r["ms"]
            print(
                f"{r['batch']} | {r['context']} | {r['splits']} | {m['vector_graph']:.4f} | "
                f"{m['cube_graph']:.4f} | {m['fia_fp16_graph']:.4f} | "
                f"{r['cube_vs_vector_graph_pct']:+.2f}% | {r['cube_vs_fia_fp16_graph_pct']:+.2f}%"
            )


if __name__ == "__main__":
    main()

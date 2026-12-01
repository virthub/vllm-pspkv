# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize per-batch prefill/full NPU level-1 traces.

The profiler emits Step-level aggregate rows for this eager workload, so the
decode step is obtained by subtracting prefill from full and dividing by the
known number of decode steps.  Every derived number is written to JSON and a
Markdown table for inspection; no claim about causality is made here.
"""

import argparse
import csv
import json
from pathlib import Path

# Qwen3-1.7B geometry.  Keeping this explicit makes the KV byte estimate
# auditable and prevents silently borrowing a geometry from another model.
LAYERS = 28
KV_HEADS = 8
HEAD_DIM = 128
ATTN_TOKENS = (
    "pageddecode",
    "mergedecode",
    "fusedinfer",
    "flashinfer",
    "fia",
    "attention",
)


def latest_output(trace_dir: Path) -> Path | None:
    step = sorted(trace_dir.rglob("step_trace_time.csv"), key=lambda p: p.stat().st_mtime)
    return step[-1].parent if step else None


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], name: str) -> float:
    value = row.get(name, "")
    return float(value) if value not in (None, "", "N/A") else 0.0


def step_metrics(output: Path) -> dict[str, float]:
    rows = read_rows(output / "step_trace_time.csv")
    if not rows:
        raise RuntimeError(f"empty step trace: {output}")
    # A trace can contain several Step rows; summing keeps the same semantics
    # as the aggregate row used for a single request.
    keys = (
        "Computing",
        "Communication(Not Overlapped)",
        "Overlapped",
        "Communication",
        "Free",
        "Stage",
        "Bubble",
        "Preparing",
    )
    return {key: sum(number(row, key) for row in rows) for key in keys}


def kernel_metrics(output: Path) -> dict[str, object]:
    path = output / "kernel_details.csv"
    rows = read_rows(path) if path.exists() else []
    total = 0.0
    mte2 = 0.0
    vec = 0.0
    attn = 0.0
    attn_mte2 = 0.0
    attn_vec = 0.0
    attn_count = 0
    attn_primary_count = 0
    by_name: dict[str, float] = {}
    for row in rows:
        duration = number(row, "Duration(us)")
        total += duration
        # FIA runs on MIX_AIC while the custom decode kernel is often on the
        # vector core.  Sum both memory pipes; using only aiv undercounts FIA.
        mte2 += number(row, "aic_mte2_time(us)") + number(row, "aiv_mte2_time(us)")
        vec += number(row, "aiv_vec_time(us)") + number(row, "aic_mac_time(us)")
        name = row.get("Name", "")
        by_name[name] = by_name.get(name, 0.0) + duration
        if any(token in name.lower() for token in ATTN_TOKENS):
            attn += duration
            attn_mte2 += number(row, "aic_mte2_time(us)") + number(row, "aiv_mte2_time(us)")
            attn_vec += number(row, "aiv_vec_time(us)")
            attn_count += 1
            lower = name.lower()
            # PagedDecode/MergeDecode are two launches per layer and step;
            # only the primary attention launch is used to infer step count.
            if "pageddecode" in lower or (
                "mergedecode" not in lower
                and any(token in lower for token in ("fusedinfer", "flashinfer", "fia", "attention"))
            ):
                attn_primary_count += 1
    return {
        "kernel_us": total,
        "kernel_mte2_us": mte2,
        "kernel_vec_us": vec,
        "attention_us": attn,
        "attention_mte2_us": attn_mte2,
        "attention_vec_us": attn_vec,
        "attention_count": attn_count,
        "attention_primary_count": attn_primary_count,
        "top_kernels": sorted(by_name.items(), key=lambda item: item[1], reverse=True)[:12],
    }


def analyze(trace_root: Path, profile_path: Path, decode_steps: int) -> dict[str, object]:
    profile = json.loads(profile_path.read_text())
    cases = {(c["precision"], int(c["batch"]), c["tag"]): c for c in profile["cases"]}
    rows = []
    for precision in sorted({key[0] for key in cases}):
        batches = sorted({key[1] for key in cases if key[0] == precision})
        for batch in batches:
            prefill_case = cases.get((precision, batch, "prefill"))
            full_case = cases.get((precision, batch, "full"))
            if not prefill_case or not full_case:
                continue
            prefill_dir = trace_root / precision / f"batch-{batch}" / "prefill"
            full_dir = trace_root / precision / f"batch-{batch}" / "full"
            prefill_output = latest_output(prefill_dir)
            full_output = latest_output(full_dir)
            if not prefill_output or not full_output:
                rows.append(dict(precision=precision, batch=batch, error="missing trace"))
                continue
            prefill = step_metrics(prefill_output)
            full = step_metrics(full_output)
            prefill_kernel = kernel_metrics(prefill_output)
            full_kernel = kernel_metrics(full_output)
            # Aggregate traces include prefill in both traces.  The attention
            # kernel count is a more reliable step count than engine_steps:
            # chunked prefill can add a prefill step, and vLLM may emit one
            # extra terminal engine step.  Each layer contributes one
            # attention launch per decode step.
            observed_steps = round(
                (int(full_kernel["attention_primary_count"]) - int(prefill_kernel["attention_primary_count"])) / LAYERS
            )
            steps = observed_steps if observed_steps > 0 else decode_steps
            step = {
                key: (full[key] - prefill[key]) / steps / 1000.0
                for key in ("Stage", "Computing", "Free", "Communication(Not Overlapped)")
            }
            kernel = {
                key: (float(full_kernel[key]) - float(prefill_kernel[key])) / steps / 1000.0
                for key in (
                    "kernel_us",
                    "kernel_mte2_us",
                    "kernel_vec_us",
                    "attention_us",
                    "attention_mte2_us",
                    "attention_vec_us",
                )
            }
            # Sequence length is 512 at the first decode step; this is a
            # conservative fixed-context estimate, stated in the output.
            context = 512
            kv_bytes = batch * LAYERS * 2 * KV_HEADS * HEAD_DIM * (1 if precision == "int8" else 2) * context
            mte2_ms = kernel["attention_mte2_us"]
            bandwidth_gbs = kv_bytes / (mte2_ms * 1e-3) / 1e9 if mte2_ms > 0 else None
            rows.append(
                dict(
                    precision=precision,
                    batch=batch,
                    decode_steps=steps,
                    observed_decode_steps=observed_steps,
                    prefill_ms=prefill["Stage"] / 1000.0,
                    full_ms=full["Stage"] / 1000.0,
                    decode_step_ms=step["Stage"],
                    decode_computing_ms=step["Computing"],
                    decode_free_ms=step["Free"],
                    decode_comm_not_overlapped_ms=step["Communication(Not Overlapped)"],
                    attention_ms_per_step=kernel["attention_us"],
                    attention_mte2_ms_per_step=kernel["attention_mte2_us"],
                    attention_mte2_ms=kernel["attention_mte2_us"],
                    attention_vector_ms_per_step=kernel["attention_vec_us"],
                    attention_share=(kernel["attention_us"] / step["Stage"] if step["Stage"] else None),
                    attention_mte2_share=(kernel["attention_mte2_us"] / step["Stage"] if step["Stage"] else None),
                    kernel_busy_ms_per_step=kernel["kernel_us"],
                    estimated_kv_bytes_per_step=kv_bytes,
                    estimated_attention_bandwidth_gbs=bandwidth_gbs,
                    top_kernels=full_kernel["top_kernels"],
                    prefill_trace=str(prefill_output),
                    full_trace=str(full_output),
                )
            )
    return dict(
        source_profile=str(profile_path),
        trace_root=str(trace_root),
        model="Qwen3-1.7B",
        geometry=dict(layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, context_for_bytes=512),
        decode_steps=decode_steps,
        cases=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--decode-steps", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.trace_root, args.profile, args.decode_steps)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()

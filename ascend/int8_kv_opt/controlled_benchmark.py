# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Factorial KV comparison: vary precision within one shared execution mode."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import benchmark
import graph_benchmark
import runtime
import torch
from controlled_protocol import validate_controls
from summarize import summarize
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[benchmark.DEFAULT_MODELS[2]])
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--outputs", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--execution", choices=("eager", "graph"), default="eager")
    parser.add_argument("--output-dir", type=Path, default=Path("/results"))
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    if min(args.input, args.outputs, args.batch, args.rounds) < 1 or args.input < 2:
        parser.error("Positive dimensions and input >=2 required")
    if args.execution == "graph" and args.outputs < 8:
        parser.error("Graph warmup requires outputs >=8")
    if args.quality and args.outputs < 2:
        parser.error("Quality requires outputs >=2")
    # All common optimizations are frozen; only the KV representation changes.
    args.no_native_writer = False
    args.fused_prefill = True
    args.overlap_prefill = False
    args.profile_steps = 0
    args.modes = ["baseline", "int8_fused"]
    controls = dict(
        execution=args.execution,
        physical_card=os.environ.get("ASCEND_VISIBLE_DEVICES"),
        model_dtype="float16",
        attention_backend="FIA",
        cache_class="Int8Layer",
        cache_layout="BNSD_static",
        capacity_alignment=128,
        decode_writer="same_native_template",
        cpu_threads=4,
        seed=20261112,
        prefill_overlap=False,
        profile_steps=0,
        sampling="greedy_fixed_output",
        timed_setup="same_legacy_model_boundary",
        graph_setup_in_total=True,
    )
    torch.set_num_threads(4)
    torch.manual_seed(20261112)
    torch.npu.set_device(0)
    torch.ops.load_library("/assets/libint8-writer.so")
    torch.ops.load_library("/assets/libint8-prefill64.so")
    if args.execution == "graph":
        torch.ops.load_library("/assets/libint8-graph.so")
    AttentionInterface.register("pspkv_int8_experiment", runtime.attention)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        complete=False,
        controlled_comparison=True,
        controls=controls,
        allowed_differences=[
            "KV_dtype",
            "K_center_and_KV_scales",
            "quantized_write_and_FIA_antiquant",
        ],
        arguments=vars(args) | {"output_dir": str(args.output_dir)},
        cases=[],
        models=[],
        quality=[],
    )
    path = args.output_dir / "benchmark.json"
    text = Path("/run32/text.txt").read_text()
    runner = benchmark.run if args.execution == "eager" else graph_benchmark.run_graph
    for model_path in args.models:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        raw = tokenizer.encode(text, add_special_tokens=False)
        repeated = raw * ((args.input + args.outputs + len(raw) - 1) // len(raw))
        ids = repeated[: args.input]
        model = (
            AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch.float16,
                attn_implementation="pspkv_int8_experiment",
            )
            .eval()
            .npu()
        )
        if any(p.dtype != torch.float16 for p in model.parameters()):
            raise ValueError("Model parameters changed precision")
        identity = dict(
            path=model_path,
            model_type=model.config.model_type,
            layers=model.config.num_hidden_layers,
            heads=model.config.num_attention_heads,
            kv_heads=model.config.num_key_value_heads,
            prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        )
        report["models"].append(identity)
        print(json.dumps(dict(event="loaded", **identity)), flush=True)
        with torch.inference_mode():
            for mode in args.modes:
                runner(model, ids, mode, args)
            for repeat in range(args.rounds):
                for mode in args.modes if repeat % 2 == 0 else reversed(args.modes):
                    row = runner(model, ids, mode, args)
                    row.update(
                        model=model_path,
                        round=repeat,
                        controls=controls.copy(),
                        kv_precision_bits=16 if mode == "baseline" else 8,
                    )
                    row.setdefault("decode_execution", "eager")
                    report["cases"].append(row)
                    validate_controls(report)
                    path.write_text(json.dumps(report, indent=2))
                    print(
                        json.dumps(
                            {
                                k: v
                                for k, v in row.items()
                                if k not in ("token_ids", "nll")
                            }
                        ),
                        flush=True,
                    )
            if args.quality:
                for mode in args.modes:
                    row = benchmark.run(
                        model,
                        ids,
                        mode,
                        args,
                        forced=repeated[args.input : args.input + args.outputs],
                    )
                    report["quality"].append(
                        dict(
                            model=model_path,
                            mode=mode,
                            corpus_nll=row["nll"],
                            tokens=len(row["nll"]),
                        )
                    )
        del model, tokenizer
        gc.collect()
        torch.npu.empty_cache()
    validate_controls(report)
    report["complete"] = True
    path.write_text(json.dumps(report, indent=2))
    print("\nCONTROLLED COMPARISON: " + args.execution.upper(), flush=True)
    print("Only KV dtype and required quantization operations differ.", flush=True)
    summarize(path)


if __name__ == "__main__":
    main()

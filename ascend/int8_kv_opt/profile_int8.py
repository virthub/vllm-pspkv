# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Capture NPU-only Level1 traces for FP16 vs INT8 KV at batch=1.

Two traces per mode are enough to split prefill from decode:
  - prefill: outputs=1 (one prefill, no decode)
  - full:    outputs=1+decode_steps (one prefill, N decode steps)
The cache capacity is identical in both runs because it is aligned to 128.
"""

import argparse
import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace

import benchmark
import runtime
import torch
import torch_npu
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer


def make_args(input_len: int, outputs: int) -> SimpleNamespace:
    return SimpleNamespace(
        input=input_len,
        outputs=outputs,
        batch=1,
        no_native_writer=False,
        fused_prefill=True,
        overlap_prefill=False,
        profile_steps=0,
    )


def profiler_ctx(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1
    )
    return torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=config,
        record_shapes=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(path)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--max-outputs", type=int, default=64,
                        help="Only used for tokenization padding")
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--modes", nargs="+", default=["baseline", "int8_fused"])
    parser.add_argument("--output-dir", type=Path, default=Path("/results/profile"))
    args = parser.parse_args()
    if args.input < 2 or args.decode_steps < 1:
        parser.error("input >= 2 and decode-steps >= 1 required")

    torch.set_num_threads(4)
    torch.manual_seed(20261112)
    torch.npu.set_device(0)
    torch.ops.load_library("/assets/libint8-writer.so")
    torch.ops.load_library("/assets/libint8-prefill64.so")
    AttentionInterface.register("pspkv_int8_experiment", runtime.attention)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    text = Path("/run32/text.txt").read_text()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    raw = tokenizer.encode(text, add_special_tokens=False)
    repeated = raw * ((args.input + args.max_outputs + len(raw) - 1) // len(raw))
    ids = repeated[: args.input]

    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.float16,
            attn_implementation="pspkv_int8_experiment",
        )
        .eval()
        .npu()
    )
    if any(p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError("Model parameters changed precision")

    full_outputs = 1 + args.decode_steps
    report = {
        "model": args.model,
        "input": args.input,
        "decode_steps": args.decode_steps,
        "modes": args.modes,
        "cases": [],
    }
    path = args.output_dir / "profile.json"
    with torch.inference_mode():
        for mode in args.modes:
            # Warm up lazy init / dispatcher before capturing.
            benchmark.run(model, ids, mode, make_args(args.input, 1))
            for tag, outputs in (("prefill", 1), ("full", full_outputs)):
                trace = args.output_dir / f"{mode}-{tag}"
                torch.npu.synchronize()
                start = time.perf_counter()
                with profiler_ctx(trace):
                    row = benchmark.run(
                        model, ids, mode, make_args(args.input, outputs)
                    )
                torch.npu.synchronize()
                row.update(
                    mode=mode,
                    phase=tag,
                    trace_dir=str(trace),
                    wall_seconds=time.perf_counter() - start,
                )
                report["cases"].append(row)
                path.write_text(json.dumps(report, indent=2))
                printable = {
                    k: v for k, v in row.items() if k not in ("token_ids", "nll")
                }
                print(json.dumps(printable), flush=True)
                gc.collect()
                torch.npu.empty_cache()
    print(json.dumps({"event": "profile_done", "json": str(path)}), flush=True)


if __name__ == "__main__":
    main()

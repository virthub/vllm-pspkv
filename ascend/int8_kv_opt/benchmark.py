# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Controlled FP16 model / INT8 KV full-request experiment (HF static batch)."""

import argparse
import gc
import hashlib
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import runtime
import torch
import torch_npu
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache

MODES = (
    "baseline",
    "int8_fused",
    "int8_cube",
    "int8_cube_opt",
    "int8_cube_dispatch",
    "int8_folded",
)
DEFAULT_MODELS = (
    "/root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B",
    "/root/.cache/modelscope/hub/models/Qwen/Qwen3-4B",
    "/root/.cache/modelscope/hub/models/Qwen/Qwen2___5-7B",
)


def run(model, ids, mode, args, forced=None):
    capacity = ((args.input + args.outputs + 127) // 128) * 128
    rt = SimpleNamespace(
        mode=mode,
        phase="prefill",
        native_writer=not args.no_native_writer,
        fused_prefill=args.fused_prefill,
        overlap_prefill=args.overlap_prefill,
        profile_steps=args.profile_steps if forced is None else 0,
        decode_step=0,
        profile_events=[],
        capacity=capacity,
        mask=torch.ones(args.input, args.input, device="npu", dtype=torch.bool).triu(1),
        positions=torch.arange(capacity, device="npu"),
        mm_scale=torch_npu.npu_trans_quant_param(
            torch.full((1,), 1 / 65536.0, device="npu")
        ),
    )
    rt.cache = Cache(
        layers=[runtime.Int8Layer(rt) for _ in range(model.config.num_hidden_layers)]
    )
    runtime.ACTIVE = rt
    prompt = torch.tensor([ids] * args.batch, device="npu", dtype=torch.long)
    generated = []
    nll = []
    torch.npu.synchronize()
    start = time.perf_counter()
    result = model(
        input_ids=prompt, past_key_values=rt.cache, use_cache=True, logits_to_keep=1
    )
    if hasattr(rt, "quant_stream"):
        torch.npu.current_stream().wait_stream(rt.quant_stream)
    torch.npu.synchronize()
    prefill = time.perf_counter() - start
    token = result.logits[:, -1].argmax(-1, keepdim=True)
    first = token.cpu().tolist()
    torch.npu.synchronize()
    ttft = time.perf_counter() - start
    generated.append(token)
    rt.phase = "decode"
    for step in range(1, args.outputs):
        rt.decode_step = step
        if forced is not None:
            target = forced[step - 1]
            logp = result.logits[:, -1].float().log_softmax(-1)
            nll.append(-logp[:, target].mean().item())
            token = torch.full_like(token, target)
        result = model(
            input_ids=token, past_key_values=rt.cache, use_cache=True, logits_to_keep=1
        )
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token)
    tokens = torch.cat(generated, dim=1).cpu().tolist()
    torch.npu.synchronize()
    total = time.perf_counter() - start
    stored = sum(
        layer.keys.numel() * layer.keys.element_size()
        + layer.values.numel() * layer.values.element_size()
        for layer in rt.cache.layers
    )
    metadata = sum(
        sum(
            t.numel() * t.element_size()
            for t in (layer.center, layer.ks, layer.vs, layer.ks_half, layer.vs_half)
            if t is not None
        )
        for layer in rt.cache.layers
    )
    row = dict(
        mode=mode,
        input_tokens=args.input,
        output_tokens=args.outputs,
        batch=args.batch,
        prefill_seconds=prefill,
        ttft_seconds=ttft,
        decode_seconds=total - ttft,
        total_seconds=total,
        token_ids=tokens,
        first_token_ids=first,
        kv_payload_bytes=stored,
        metadata_bytes=metadata,
        nll=nll,
        capacity=capacity,
    )
    if rt.profile_events:
        row["profile"] = {}
        for label in ("kv_write", "attention"):
            records = [r for r in rt.profile_events if r[0] == label]
            row["profile"][label] = dict(
                samples=len(records),
                mean_event_ms=statistics.mean(
                    a.elapsed_time(b) for _, a, b, _ in records
                ),
                mean_host_enqueue_ms=statistics.mean(t for _, _, _, t in records),
            )
    runtime.ACTIVE = None
    for layer in rt.cache.layers:
        layer.rt = None
    rt.cache = None
    del rt, result
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--input", type=int, default=512)
    parser.add_argument("--outputs", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--quality", action="store_true")
    parser.add_argument("--no-native-writer", action="store_true")
    parser.add_argument("--fused-prefill", action="store_true")
    parser.add_argument("--overlap-prefill", action="store_true")
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="Diagnostic only: events perturb timing; use 0 for comparisons",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/results"))
    args = parser.parse_args()
    if min(args.input, args.outputs, args.batch, args.rounds) < 1:
        parser.error("positive request sizes required")
    if args.input < 2:
        parser.error("prefill requires input >=2")
    if args.quality and args.outputs < 2:
        parser.error("quality requires at least two output tokens")
    torch.set_num_threads(4)
    torch.manual_seed(20261112)
    torch.npu.set_device(0)
    if not args.no_native_writer:
        torch.ops.load_library("/assets/libint8-writer.so")
    if "int8_cube_opt" in args.modes:
        torch.ops.load_library("/assets/libint8-ops.so")
    if args.fused_prefill:
        torch.ops.load_library("/assets/libint8-prefill64.so")
    if "int8_cube_dispatch" in args.modes:
        torch.ops.load_library("/assets/libint8-dispatch.so")
    if "int8_folded" in args.modes:
        torch.ops.load_library("/assets/libint8-folded.so")
    AttentionInterface.register("pspkv_int8_experiment", runtime.attention)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        complete=False,
        compute_dtype="float16",
        static_batch=True,
        nvidia_reference="c2fb80a",
        cases=[],
        models=[],
        arguments=vars(args) | {"output_dir": str(args.output_dir)},
    )
    path = args.output_dir / "benchmark.json"
    text = Path("/run32/text.txt").read_text()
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
            raise ValueError("All model parameters must remain FP16")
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
                run(model, ids, mode, args)
            for repeat in range(args.rounds):
                shift = repeat % len(args.modes)
                order = list(args.modes[shift:]) + list(args.modes[:shift])
                for mode in order:
                    row = run(model, ids, mode, args)
                    row.update(model=model_path, round=repeat)
                    report["cases"].append(row)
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
                    row = run(
                        model,
                        ids,
                        mode,
                        args,
                        forced=repeated[args.input : args.input + args.outputs],
                    )
                    report.setdefault("quality", []).append(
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
    report["complete"] = True
    path.write_text(json.dumps(report, indent=2))
    from summarize import summarize

    summarize(path)


if __name__ == "__main__":
    main()

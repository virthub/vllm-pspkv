# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Untouched HF SDPA/DynamicCache baseline versus two INT8 execution paths."""

import time

import benchmark
import graph_benchmark
import runtime
import torch
from transformers.cache_utils import DynamicCache

EAGER_RUN = benchmark.run


def native(model, ids, args, forced=None):
    runtime.ACTIVE = None
    model.set_attn_implementation("sdpa")
    if model.config._attn_implementation != "sdpa":
        raise AssertionError("Native baseline must use the framework SDPA path")
    cache = DynamicCache(config=model.config)
    prompt = torch.tensor([ids] * args.batch, device="npu", dtype=torch.long)
    generated, nll = [], []
    torch.npu.synchronize()
    start = time.perf_counter()
    result = model(
        input_ids=prompt, past_key_values=cache, use_cache=True, logits_to_keep=1
    )
    torch.npu.synchronize()
    prefill = time.perf_counter() - start
    token = result.logits[:, -1].argmax(-1, keepdim=True)
    first = token.cpu().tolist()
    torch.npu.synchronize()
    ttft = time.perf_counter() - start
    generated.append(token)
    for step in range(1, args.outputs):
        if forced is not None:
            target = forced[step - 1]
            nll.append(
                -result.logits[:, -1].float().log_softmax(-1)[:, target].mean().item()
            )
            token = torch.full_like(token, target)
        result = model(
            input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token)
    tokens = torch.cat(generated, dim=1).cpu().tolist()
    torch.npu.synchronize()
    total = time.perf_counter() - start
    payload = sum(
        layer.keys.numel() * layer.keys.element_size()
        + layer.values.numel() * layer.values.element_size()
        for layer in cache.layers
    )
    assert cache.get_seq_length() == args.input + args.outputs - 1
    return dict(
        mode="baseline",
        input_tokens=args.input,
        output_tokens=args.outputs,
        batch=args.batch,
        prefill_seconds=prefill,
        ttft_seconds=ttft,
        decode_seconds=total - ttft,
        total_seconds=total,
        token_ids=tokens,
        first_token_ids=first,
        nll=nll,
        kv_payload_bytes=payload,
        logical_kv_bytes=payload,
        metadata_bytes=0,
        cache_policy="hf_dynamic",
        attention_implementation="sdpa",
        decode_execution="native_eager",
        custom_writer=False,
        capacity=args.input + args.outputs - 1,
    )


def compare(model, ids, mode, args, forced=None):
    if mode == "baseline":
        return native(model, ids, args, forced)
    model.set_attn_implementation("pspkv_int8_experiment")
    if mode == "int8_graph":
        row = graph_benchmark.run_graph(model, ids, "int8_fused", args, forced)
    else:
        row = EAGER_RUN(model, ids, "int8_fused", args, forced)
    row["mode"] = mode
    row["cache_policy"] = "pspkv_static"
    row["logical_kv_bytes"] = (
        row["kv_payload_bytes"] // row["capacity"] * (args.input + args.outputs - 1)
    )
    return row


if __name__ == "__main__":
    torch.ops.load_library("/assets/libint8-graph.so")
    benchmark.MODES = ("baseline", "int8_fused", "int8_graph")
    benchmark.run = compare
    benchmark.main()

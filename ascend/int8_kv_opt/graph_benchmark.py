# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Same full-model comparison, with per-request decode graph setup counted.

Both FP16 and INT8 use identical graph capture/replay and dynamic GPU cache
positions. Prefill/calibration stay measured. Quality NLL uses the eager path.
"""

import time
from types import SimpleNamespace

import benchmark
import runtime
import torch
import torch_npu
from transformers.cache_utils import Cache

EAGER_RUN = benchmark.run


def run_graph(model, ids, mode, args, forced=None):
    if forced is not None:
        return EAGER_RUN(model, ids, mode, args, forced)
    if mode not in ("baseline", "int8_fused") or args.outputs < 8:
        raise ValueError(
            "Graph experiment requires baseline/int8_fused and outputs >=8"
        )
    if args.profile_steps or args.overlap_prefill:
        raise ValueError("Use a separate diagnostic for profiling/prefill overlap")
    if args.no_native_writer:
        raise ValueError("Graph replay requires the native dynamic-position writer")
    capacity = ((args.input + args.outputs + 127) // 128) * 128
    rt = SimpleNamespace(
        mode=mode,
        phase="prefill",
        native_writer=not args.no_native_writer,
        fused_prefill=args.fused_prefill,
        capacity=capacity,
        positions=torch.arange(capacity, device="npu"),
        mask=torch.ones(args.input, args.input, device="npu", dtype=torch.bool).triu(1),
        mm_scale=torch_npu.npu_trans_quant_param(
            torch.full((1,), 1 / 65536.0, device="npu")
        ),
    )
    rt.cache = Cache(
        layers=[runtime.Int8Layer(rt) for _ in range(model.config.num_hidden_layers)]
    )
    runtime.ACTIVE = rt
    prompt = torch.tensor([ids] * args.batch, device="npu", dtype=torch.long)
    torch.npu.synchronize()
    start = time.perf_counter()
    result = model(
        input_ids=prompt, past_key_values=rt.cache, use_cache=True, logits_to_keep=1
    )
    torch.npu.synchronize()
    prefill = time.perf_counter() - start
    first = result.logits[:, -1].argmax(-1, keepdim=True)
    first_cpu = first.cpu().tolist()
    torch.npu.synchronize()
    ttft = time.perf_counter() - start
    rt.phase, rt.graph_decode = "decode", True
    rt.graph_position = torch.full((1,), args.input, device="npu", dtype=torch.int32)
    rt.graph_indices = torch.arange(capacity, device="npu", dtype=torch.int32)
    rt.graph_mask = torch.empty(
        args.batch, 1, 1, capacity, device="npu", dtype=torch.bool
    )
    rt.graph_dummy = torch.zeros(model.config.num_key_value_heads * 128, device="npu")
    token = first.clone()
    output = torch.empty(args.batch, args.outputs, device="npu", dtype=torch.long)
    output[:, :1] = first
    for layer in rt.cache.layers:
        layer.keys[:, :, args.input :].zero_()
        layer.values[:, :, args.input :].zero_()

    def step():
        torch.gt(
            rt.graph_indices.view(1, 1, 1, -1).expand_as(rt.graph_mask),
            rt.graph_position,
            out=rt.graph_mask,
        )
        next_result = model(
            input_ids=token,
            position_ids=rt.graph_position.long().view(1, 1),
            attention_mask=rt.graph_mask,
            past_key_values=rt.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        next_token = next_result.logits[:, -1].argmax(-1, keepdim=True)
        index = (
            (rt.graph_position - args.input + 1).long().view(1, 1).expand(args.batch, 1)
        )
        output.scatter_(1, index, next_token)
        token.copy_(next_token)
        rt.graph_position.add_(1)

    def reset():
        rt.graph_position.fill_(args.input)
        token.copy_(first)
        output[:, :1] = first

    setup_start = time.perf_counter()
    for _ in range(3):
        step()
    torch.npu.synchronize()
    reset()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        step()
    torch.npu.synchronize()
    reset()
    torch.npu.synchronize()
    setup = time.perf_counter() - setup_start
    for _ in range(1, args.outputs):
        graph.replay()
    tokens = output.cpu().tolist()
    torch.npu.synchronize()
    total = time.perf_counter() - start
    final_position = rt.graph_position.item()
    if final_position != args.input + args.outputs - 1:
        raise AssertionError(f"Graph KV position did not advance: {final_position}")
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
        first_token_ids=first_cpu,
        nll=[],
        kv_payload_bytes=sum(
            layer.keys.numel() * layer.keys.element_size() * 2
            for layer in rt.cache.layers
        ),
        metadata_bytes=sum(
            t.numel() * t.element_size()
            for layer in rt.cache.layers
            for t in (layer.center, layer.ks, layer.vs, layer.ks_half, layer.vs_half)
            if t is not None
        ),
        capacity=capacity,
        decode_execution="npu_graph",
        graph_setup_seconds=setup,
        graph_setup_included_in_decode=True,
    )
    runtime.ACTIVE = None
    del graph
    for layer in rt.cache.layers:
        layer.rt = None
    rt.cache = None
    return row


if __name__ == "__main__":
    torch.ops.load_library("/assets/libint8-graph.so")
    benchmark.run = run_graph
    benchmark.main()

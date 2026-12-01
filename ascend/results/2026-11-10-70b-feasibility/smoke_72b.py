"""Minimal 72B TP=4 smoke test on 4 free 910B3 cards.

Measures: model load time, batch-1/batch-8 end-to-end latency + token
throughput for a fixed 32-token output. This is a feasibility probe, not a
performance benchmark (enforce_eager=True, short context).
"""
import json
import os
import time

from vllm import LLM, SamplingParams

MODEL = "/models/HaiRuo-72B-General-V1.0.0.0"
TP = 4
MAX_MODEL_LEN = 4096
MAX_NUM_SEQS = 8
OUTPUT_TOKENS = 32

t0 = time.time()
llm = LLM(
    model=MODEL,
    tokenizer=MODEL,
    tensor_parallel_size=TP,
    max_model_len=MAX_MODEL_LEN,
    max_num_seqs=MAX_NUM_SEQS,
    gpu_memory_utilization=0.90,
    enforce_eager=True,
    trust_remote_code=True,
    dtype="float16",
)
load_s = time.time() - t0
print(f"LOAD_SECONDS {load_s:.3f}", flush=True)

base = "人工智能是计算机科学的一个分支，它研究如何让机器表现出智能行为。"
long_prompt = base * 40  # ~500-700 tokens

sp = SamplingParams(max_tokens=OUTPUT_TOKENS, temperature=0.0, ignore_eos=True)
sp_warm = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)

# Warmup: one short request so lazy init does not pollute the measurement.
t = time.time()
llm.generate([base], sp_warm)
print(f"WARMUP_SECONDS {time.time() - t:.3f}", flush=True)

results = {}
for name, prompts in (("batch1", [long_prompt]), ("batch8", [long_prompt] * 8)):
    t = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    results[name] = {
        "requests": len(prompts),
        "wall_s": round(dt, 3),
        "output_tokens": ntok,
        "req_per_s": round(len(prompts) / dt, 3),
        "out_tok_per_s": round(ntok / dt, 3),
    }
    print(f"RESULT {name} {json.dumps(results[name])}", flush=True)
    print(f"SAMPLE {name} {outs[0].outputs[0].text[:120]!r}", flush=True)

try:
    import torch
    import torch_npu  # noqa: F401

    free, total = torch.npu.mem_get_info()
    print(f"NPU0_MEM_GB free={free/1e9:.2f} total={total/1e9:.2f}", flush=True)
except Exception as exc:  # pragma: no cover - diagnostic only
    print(f"MEM_QUERY_FAILED {exc}", flush=True)

print("ALL_DONE", flush=True)

"""Minimal multi-card smoke for a large model on the Ascend node.

Usage: python smoke_generic.py <model_dir> <tp> <max_model_len>
Measures load time and batch-1 / batch-8 latency for a 32-token output.
"""
import json
import sys
import time

from vllm import LLM, SamplingParams

MODEL = sys.argv[1]
TP = int(sys.argv[2])
MAX_MODEL_LEN = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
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
    dtype="bfloat16",
)
print(f"LOAD_SECONDS {time.time() - t0:.3f}", flush=True)

base = "人工智能是计算机科学的一个分支，它研究如何让机器表现出智能行为。"
long_prompt = base * 40

sp = SamplingParams(max_tokens=OUTPUT_TOKENS, temperature=0.0, ignore_eos=True)
sp_warm = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)

t = time.time()
llm.generate([base], sp_warm)
print(f"WARMUP_SECONDS {time.time() - t:.3f}", flush=True)

for name, prompts in (("batch1", [long_prompt]), ("batch8", [long_prompt] * 8)):
    t = time.time()
    outs = llm.generate(prompts, sp)
    dt = time.time() - t
    ntok = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"RESULT {name} " + json.dumps({
        "requests": len(prompts),
        "wall_s": round(dt, 3),
        "output_tokens": ntok,
        "req_per_s": round(len(prompts) / dt, 3),
        "out_tok_per_s": round(ntok / dt, 3),
    }), flush=True)

print("ALL_DONE", flush=True)

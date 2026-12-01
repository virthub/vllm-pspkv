"""Single-mode benchmark worker; run one baseline or INT8 process at a time."""

import argparse
import json
import os
import sys
import time

# Plugin-source test path: install the INT8 attention patch before vLLM
# constructs the platform.  The module is mounted next to this script in the
# container's /workspace/code.
if os.environ.get("VLLM_ASCEND_INT8_KV") == "1":
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    sys.path.insert(0, os.path.dirname(_here))
    from attention_int8_kv import install as install_int8_kv

    install_int8_kv()

from vllm import LLM, SamplingParams


def build_prompt_ids(tokenizer, target_len):
    base = tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    if not base:
        base = [1]
    ids = []
    while len(ids) < target_len:
        ids.extend(base)
    return ids[:target_len]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt-len", type=int, default=512)
    p.add_argument("--output-lens", default="1,64")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--max-model-len", type=int, default=0)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    lengths = [int(x) for x in args.output_lens.split(",")]
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        dtype="float16",
        kv_cache_dtype="auto",
        max_model_len=args.max_model_len or (args.prompt_len + max(64, max(lengths)) + 8),
        gpu_memory_utilization=0.9,
        tensor_parallel_size=1,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
        enable_prefix_caching=False,
    )
    tokenizer = llm.get_tokenizer()
    prompt_ids = build_prompt_ids(tokenizer, args.prompt_len)
    out = {"tag": args.tag, "prompt_len": args.prompt_len, "by_len": {}}
    for n in lengths:
        sp = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True, seed=0)
        for _ in range(args.warmup):
            llm.generate([{"prompt_token_ids": prompt_ids}] * args.batch, sp, use_tqdm=False)
        walls = []
        text = ""
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            outs = llm.generate([{"prompt_token_ids": prompt_ids}] * args.batch, sp, use_tqdm=False)
            walls.append(time.perf_counter() - t0)
            text = outs[0].outputs[0].text
        out["by_len"][str(n)] = {"wall_s": sum(walls) / len(walls), "text_head": text[:64]}
    print("BENCH_WORKER " + json.dumps(out))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Profile vLLM-Ascend graph inference: Qwen3-1.7B, B=1, 512-in/32-out."""
import argparse, json, os, time
from pathlib import Path
import torch, torch_npu

def ids_of_len(tok, n):
    base = tok.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False)
    if not base:
        base = [1]
    out = []
    while len(out) < n:
        out.extend(base)
    return out[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Qwen3-1.7B")
    ap.add_argument("--output", required=True)
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=32)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--warmups", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    torch.set_num_threads(4)
    max_len = args.input_len + args.output_len + 8
    llm = LLM(model=args.model, dtype="float16", enforce_eager=args.eager,
              max_model_len=max_len, max_num_seqs=1, block_size=128,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              kv_cache_memory_bytes=2 * 1024 * 1024 * 1024,
              tensor_parallel_size=1, disable_log_stats=False)
    tok = llm.get_tokenizer()
    prompt = ids_of_len(tok, args.input_len)
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.output_len,
                            ignore_eos=True, seed=0, output_kind=RequestOutputKind.FINAL_ONLY)
    def run(tag):
        t0 = time.perf_counter()
        r = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)
        torch.npu.synchronize()
        dt = time.perf_counter() - t0
        ids = list(r[0].outputs[0].token_ids)
        print(f"RUN {tag} wall_ms={dt*1000:.3f} out_tokens={len(ids)} text={r[0].outputs[0].text[:80]!r}", flush=True)
        return dt, ids
    for i in range(args.warmups):
        run(f"warmup{i}")
    trace = out / "graph" if not args.eager else out / "eager"
    trace.mkdir(parents=True, exist_ok=True)
    config = torch_npu.profiler._ExperimentalConfig(profiler_level=torch_npu.profiler.ProfilerLevel.Level1)
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=config, record_shapes=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(trace)),
    ):
        dt, ids = run("profile")
    (out / "result.json").write_text(json.dumps(dict(model=args.model, eager=args.eager,
        input_len=args.input_len, output_len=args.output_len, wall_ms=dt*1000,
        tokens=ids, trace=str(trace)), indent=2) + "\n")
    print("TRACE", trace, flush=True)

if __name__ == "__main__":
    main()

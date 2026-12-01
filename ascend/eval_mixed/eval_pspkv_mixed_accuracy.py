#!/usr/bin/env python3
"""Evaluate native FP16 vs PSP-KV mixed FP16/INT8 on generation tasks."""
import argparse, json, os, random, re, subprocess, sys, tempfile, time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

def load_jsonl(path):
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "rt") as f:
            return [json.loads(line) for line in f]
    with open(path) as f:
        return [json.loads(line) for line in f]

def load_mmlu(path):
    rows = load_jsonl(path)
    for r in rows:
        r["options"] = list(r["options"])
    return rows

def load_gsm8k(path):
    return [dict(id=str(i), question=r["question"], answer=r["answer"]) for i, r in enumerate(load_jsonl(path))]

def load_humaneval(path):
    return [dict(id=r["task_id"], prompt=r["prompt"], test=r["test"], entry_point=r["entry_point"]) for r in load_jsonl(path)]

def mmlu_prompt(r):
    opts = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(r["options"]))
    return (f"The following is a multiple choice question.\n\nQuestion:\n{r['question']}\n\n"
            f"Options:\n{opts}\n\nAnswer with the option letter only.\nAnswer:")

def gsm8k_prompt(r):
    few = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        "Answer: There are 15 trees originally. After planting, there are 21 trees. So they planted 21 - 15 = 6 trees.\n#### 6\n\n"
        "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
        "Answer: There are 3 cars. 2 more arrive. 3 + 2 = 5.\n#### 5\n\n"
        "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?\n"
        "Answer: Together they had 32 + 42 = 74 chocolates. They ate 35. 74 - 35 = 39.\n#### 39\n\n"
        "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?\n"
        "Answer: Jason had 20. He has 12 now. 20 - 12 = 8. He gave Denny 8 lollipops.\n#### 8\n\n"
    )
    return few + f"Question: {r['question']}\nAnswer:"

def humaneval_prompt(r):
    return r["prompt"]

def parse_mmlu(text):
    m = re.search(r"\b([A-J])\b", text.strip().upper())
    return m.group(1) if m else ""

def parse_gsm8k(text):
    m = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if not m:
        nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text.replace(",", ""))
        if not nums:
            return None
        return nums[-1]
    return m[-1].replace(",", "")

def run_humaneval(prompt, completion, test, entry_point):
    completion = completion.strip()
    if completion.startswith("```"):
        completion = re.sub(r"^```[a-zA-Z]*\n?", "", completion)
        completion = re.sub(r"\n?```$", "", completion)
    program = prompt + completion + "\n\n" + test + f"\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=8)
        return p.returncode == 0, p.stderr[-500:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Qwen3-1.7B")
    ap.add_argument("--library", default="/assets/libpspkv-mixed.so")
    ap.add_argument("--plugin-root", default="/plugin")
    ap.add_argument("--dataset", required=True, choices=["mmlupro", "gsm8k", "humaneval"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", required=True, choices=["native_fp16", "mixed_fp16", "fullpage_int8", "adaptive_1e-4", "adaptive_1e-5"])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    if args.dataset == "mmlupro":
        rows = load_mmlu(args.data)
        prompt_fn, parse_fn = mmlu_prompt, parse_mmlu
        max_tokens = args.max_tokens or 16
    elif args.dataset == "gsm8k":
        rows = load_gsm8k(args.data)
        prompt_fn, parse_fn = gsm8k_prompt, parse_gsm8k
        max_tokens = args.max_tokens or 192
    else:
        rows = load_humaneval(args.data)
        prompt_fn, parse_fn = humaneval_prompt, None
        max_tokens = args.max_tokens or 384

    rng = random.Random(args.seed)
    if len(rows) > args.limit:
        rows = rng.sample(rows, args.limit)

    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    torch.set_num_threads(4)
    llm = LLM(model=args.model, dtype="float16", enforce_eager=True,
              max_model_len=args.max_model_len, max_num_seqs=1, block_size=128,
              enable_prefix_caching=False, enable_chunked_prefill=False,
              kv_cache_memory_bytes=2 * 1024 * 1024 * 1024,
              tensor_parallel_size=1, disable_log_stats=True)
    tokenizer = llm.get_tokenizer()

    if args.mode != "native_fp16":
        # Mixed attention requires a completed native request to materialize
        # the stock FP16 cache/state before layers are reconfigured.
        warm_ids = tokenizer.encode("Hello", add_special_tokens=False)[:16]
        warm_params = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, seed=0)
        llm.generate([{"prompt_token_ids": warm_ids}], warm_params, use_tqdm=False)
        sys.path.insert(0, args.plugin_root + "/benchmarks")
        from bench_pspkv_mixed_vllm import setup, configure
        root = args.plugin_root
        llm.apply_model(lambda model: setup(model, root, args.library))
        n = llm.apply_model(lambda model: configure(model, args.mode, args.max_model_len))
        print(f"CONFIGURED_LAYERS {n} mode={args.mode}", flush=True)

    stop = ["\nQuestion:" if args.dataset == "gsm8k" else "\n\n\n"]
    if args.dataset == "humaneval":
        stop = ["\nclass ", "\ndef ", "\nif __name__", "\n#"]
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens,
                            stop=stop, seed=0, output_kind=RequestOutputKind.FINAL_ONLY)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    if out_path.exists():
        old = json.loads(out_path.read_text())
        samples = old.get("samples", [])
    done = {s["id"] for s in samples}
    for i, row in enumerate(rows):
        if row["id"] in done:
            continue
        prompt = prompt_fn(row)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > args.max_model_len - max_tokens - 8:
            ids = ids[-(args.max_model_len - max_tokens - 8):]
        t0 = time.time()
        text, err, finish, ntok = "", "", "", 0
        try:
            outs = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
            o = outs[0].outputs[0]
            text = o.text
            finish = o.finish_reason
            ntok = len(o.token_ids)
            err = ""
        except Exception as e:
            text, err = "", repr(e)
        rec = dict(id=row["id"], prompt=prompt, output=text, error=err, finish_reason=finish, n_tokens=ntok, seconds=time.time() - t0)
        if args.dataset == "mmlupro":
            pred = parse_fn(text)
            rec.update(pred=pred, gold=row["answer"], correct=(pred == row["answer"]))
        elif args.dataset == "gsm8k":
            pred = parse_fn(text)
            gold = parse_gsm8k(row["answer"])
            rec.update(pred=pred, gold=gold, correct=(pred == gold))
        else:
            ok, msg = run_humaneval(row["prompt"], text, row["test"], row["entry_point"])
            rec.update(correct=ok, stderr=msg)
        samples.append(rec)
        if args.audit and args.mode != "native_fp16" and i == 0:
            from bench_pspkv_mixed_vllm import snapshot
            audits = llm.apply_model(lambda model: snapshot(model, restore=False))
            print("PRECISION_AUDIT", json.dumps([a["totals"] for a in audits]), flush=True)
        print(f"SAMPLE {i+1}/{len(rows)} id={row['id']} correct={rec.get('correct')} sec={rec['seconds']:.1f}", flush=True)
        out_path.write_text(json.dumps(dict(model=args.model, mode=args.mode, dataset=args.dataset,
                                            limit=args.limit, max_tokens=max_tokens, samples=samples), indent=2))
    total = len(samples)
    correct = sum(1 for s in samples if s.get("correct"))
    print(f"ACCURACY {args.dataset} {args.mode} {correct}/{total} = {correct/total:.4f}", flush=True)

if __name__ == "__main__":
    main()

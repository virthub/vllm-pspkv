#!/usr/bin/env python3
"""E-sweep confirmation corpus: 32 diverse prompts x 64 greedy tokens,
adaptive E=0.01 vs E=0.02 vs FlashAttention. Reports per-prompt decode ppl,
token agreement with FA, and the observed fp4-K group ratio."""
import math
import os
import sys

_REPO_ROOT = "/root/workspace/vllm-pspkv"
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from vllm import LLM, SamplingParams  # noqa: E402

MODEL = os.environ.get("PSPKV_EVAL_MODEL", "Qwen/Qwen3-0.6B")
DTYPE = os.environ.get("PSPKV_EVAL_DTYPE", "float16")
TOKENS = 64

PROMPTS = [
    "The history of the printing press begins in the fifteenth century, when a goldsmith from Mainz named Johannes Gutenberg developed movable type.",
    "Photosynthesis converts sunlight into chemical energy inside chloroplasts, where chlorophyll absorbs photons and drives the Calvin cycle.",
    "To bake a sourdough loaf, first mix flour, water, and salt with an active starter, then let the dough ferment overnight at room temperature.",
    "The quick brown fox jumps over the lazy dog near the river bank while the sun rises slowly over the distant hills.",
    "In computer science, a hash table maps keys to buckets using a hash function, and collisions are resolved by chaining or open addressing.",
    "The Roman Empire reached its greatest extent under Trajan in the year 117, spanning from Britain to Mesopotamia.",
    "Quantum entanglement describes a state where two particles share correlations that cannot be explained by classical physics alone.",
    "A well-designed API should be predictable, consistent, and easy to misuse only with great effort, according to modern software design principles.",
    "The Amazon rainforest produces roughly six percent of the world's oxygen and hosts more than ten percent of all known species.",
    "Mount Everest rises 8,849 meters above sea level on the border between Nepal and the Tibet Autonomous Region of China.",
    "The Industrial Revolution began in Britain around 1760, transforming textile production through mechanization and steam power.",
    "Climate models project that global average temperatures will continue rising unless greenhouse gas emissions are sharply reduced.",
    "Shakespeare wrote his plays for the Globe Theatre in London, where audiences stood in the pit and nobles sat in galleries.",
    "A binary search repeatedly halves the search interval, achieving logarithmic time complexity on sorted data.",
    "The human brain contains roughly eighty-six billion neurons connected by trillions of synapses that transmit electrochemical signals.",
    "Ancient Egyptians built the pyramids using limestone blocks, ramps, and a workforce organized by the state bureaucracy.",
    "Neural networks learn by adjusting connection weights through backpropagation, which computes gradients with respect to a loss function.",
    "The Treaty of Versailles in 1919 imposed heavy reparations on Germany and redrew the map of Europe after the First World War.",
    "Coffee cultivation thrives at high altitudes in tropical regions, where beans mature slowly and develop complex flavor profiles.",
    "The speed of light in a vacuum is approximately 299,792,458 meters per second, the fastest speed permitted by the theory of relativity.",
    "Ocean currents redistribute heat around the planet, with the Gulf Stream warming western Europe and the Humboldt current cooling Peru.",
    "The Renaissance began in Florence during the fourteenth century, reviving classical learning and fostering artists like Leonardo da Vinci.",
    "Machine learning models can fail silently when deployed on data that differs from their training distribution, so monitoring matters.",
    "The periodic table organizes elements by atomic number, grouping together those with similar chemical properties and electron configurations.",
    "Beethoven composed his Ninth Symphony while completely deaf, premiering it in Vienna in 1824 to thunderous applause.",
    "A compiler translates source code into machine instructions through parsing, type checking, optimization, and code generation.",
    "The Great Barrier Reef stretches over 2,300 kilometers along Australia's northeast coast and supports thousands of marine species.",
    "Democracy in ancient Athens allowed free male citizens to vote in the assembly, though women and slaves were excluded.",
    "Deep learning accelerators use specialized hardware to multiply large matrices efficiently, trading flexibility for throughput.",
    "The Nile River flooded predictably each year, depositing fertile silt that sustained Egyptian agriculture for millennia.",
    "Rust prevents data races at compile time through its ownership system, while still allowing safe concurrent execution.",
    "The Silk Road connected China with the Mediterranean, carrying silk, spices, and ideas across thousands of kilometers of desert and mountains.",
]


def build(backend: str, e: str | None) -> LLM:
    if e is None:
        os.environ["PSPKV_ADAPTIVE_PRECISION"] = "0"
    else:
        os.environ["PSPKV_ADAPTIVE_PRECISION"] = "1"
        os.environ["PSPKV_ADAPTIVE_E"] = e
    return LLM(
        model=MODEL,
        attention_backend=backend,
        block_size=128,
        enforce_eager=True,
        max_model_len=512,
        gpu_memory_utilization=0.6,
        dtype=DTYPE,
        enable_prefix_caching=False,
    )


def run_corpus(llm: LLM):
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(
        max_tokens=TOKENS, temperature=0, ignore_eos=True, logprobs=1
    )
    ppls, tokens = [], []
    for prompt in PROMPTS:
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        out = llm.generate([ids], params, use_tqdm=False)[0].outputs[0]
        lps = [next(iter(m.values())).logprob for m in (out.logprobs or []) if m]
        ppls.append(math.exp(-sum(lps) / len(lps)) if lps else float("nan"))
        tokens.append(out.token_ids)
    return ppls, tokens


def fa_path_probe(llm: LLM, fa_tokens: list[list[int]]) -> tuple[float, float]:
    """Step-by-step probe along FA's own greedy path: the fraction of steps
    where the model's argmax agrees with FA's token, and the mean top-1
    log-probability on the agreeing steps (logprobs=1 needs no full-vocab
    distribution)."""
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(max_tokens=1, temperature=0, logprobs=1)
    matches, matched_lps = 0, []
    total = 0
    for prompt, fa_seq in zip(PROMPTS, fa_tokens):
        ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        for step, tok in enumerate(fa_seq):
            out = llm.generate(
                [ids + fa_seq[:step]], params, use_tqdm=False
            )[0].outputs[0]
            if not (out.logprobs or []):
                continue
            total += 1
            (top_tok, entry), = out.logprobs[0].items()
            if top_tok == tok:
                matches += 1
                matched_lps.append(entry.logprob)
    agree = matches / total if total else float("nan")
    mean_lp = sum(matched_lps) / len(matched_lps) if matched_lps else float("nan")
    return agree, math.exp(-mean_lp) if matched_lps else float("nan")


def fp4_ratio(llm: LLM) -> float:
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    if not hasattr(runner, "psp_kv_stats"):
        return float("nan")
    try:
        stats = runner.psp_kv_stats(0)
    except Exception:  # noqa: BLE001
        return float("nan")
    k_counts = stats.get("k_fmt_counts", {})
    total = sum(k_counts.values())
    return k_counts.get("3", 0) / total if total else float("nan")


def main() -> int:
    import torch  # noqa: PLC0415

    print(f"model: {MODEL}  dtype: {DTYPE}  prompts: {len(PROMPTS)} x {TOKENS}")
    fa = build("FLASH_ATTN", None)
    fa_ppl, fa_tokens = run_corpus(fa)
    print(f"FA baseline ppl: {sum(fa_ppl)/len(fa_ppl):.4f}")
    del fa
    torch.cuda.empty_cache()

    for e in ("0.01", "0.02"):
        llm = build("PSP_KV", e)
        ppls, tokens = run_corpus(llm)
        agree, path_ppl = fa_path_probe(llm, fa_tokens)
        ratio = fp4_ratio(llm)
        print(
            f"E={e}: own-path ppl {sum(ppls)/len(ppls):.4f}  "
            f"fa-path agree {agree*100:.2f}%  fa-path ppl {path_ppl:.4f}  "
            f"fp4-K block ratio {ratio*100:.2f}%"
        )
        del llm
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

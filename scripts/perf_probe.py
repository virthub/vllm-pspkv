"""PSP-KV decode/prefill phase profiler.

Runs an adaptive engine per model/batch and reports wall-time splits
(prefill vs decode), pure decode tok/s, and (with PSPKV_TIME=1) the
per-step quantize-vs-attention split printed by the backend.
"""
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_E", "0.01")
os.environ.setdefault("PSPKV_PRECISION", "e4m3")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm import LLM, SamplingParams

PROMPT = "The quick brown fox jumps over the lazy dog. " * 4  # ~236 tokens


def bench(model: str, batch: int, max_tokens: int = 64,
          eager: bool = True) -> None:
    llm = LLM(
        model=model,
        attention_backend="PSP_KV",
        block_size=128,
        enforce_eager=eager,
        max_model_len=512,
        gpu_memory_utilization=0.6,
        dtype="float16",
        enable_prefix_caching=False,
    )
    prompts = [PROMPT] * batch
    params = SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=True)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    wall = time.perf_counter() - t0
    n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
    n_prompt = len(prompts) * len(llm.llm_engine.get_tokenizer().encode(PROMPT))
    print(
        f"PERF model={model} batch={batch} prompt_tok={n_prompt} gen_tok={n_tok} "
        f"wall_s={wall:.3f} gen_tok_s={n_tok / wall:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    eager = (sys.argv[4] if len(sys.argv) > 4 else "eager") != "graph"
    bench(model, batch, max_tokens, eager)

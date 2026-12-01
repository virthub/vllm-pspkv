"""Item 5 probe: does vLLM's own local prefix cache reproduce the loaded-
prefix output divergence? If two native runs with prefix caching diverge by
the same amount, the divergence is the cached-prefix prefill path itself,
independent of PSP-KV/virthub."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

sys.path.insert(0, "/root/workspace/vllm-pspkv")

from vllm import LLM, SamplingParams  # noqa: E402

PROMPT = (
    "The history of the printing press begins in the fifteenth century. "
    "Johannes Gutenberg, a goldsmith from Mainz, developed movable type "
    "around the year 1440, an invention that transformed Europe. His "
    "forty-two-line Bible, completed by 1455, demonstrated the power of "
    "mass production for books and ideas. Within fifty years, printing "
    "shops spread across the continent, and the number of books grew from "
    "thousands to millions. "
    "Scholars could finally compare editions, merchants shared contracts, "
    "and the scientific revolution accelerated as discoveries circulated "
    "in printed form. The cost of knowledge fell sharply, literacy spread, "
    "and the foundations of the modern information age were laid by the "
    "humble printing press and the craftsmen who perfected it over decades "
    "of patient experimentation and commercial competition."
)

# FlashAttention backend, local prefix caching: run 1 prefills natively;
# run 2 reuses the cached prefix through the cached-prefill attention path.
llm = LLM(
    model="Qwen/Qwen3-0.6B",
    block_size=128,
    enforce_eager=True,
    max_model_len=256,
    gpu_memory_utilization=0.5,
    dtype="float16",
    enable_prefix_caching=True,
)
params = SamplingParams(max_tokens=12, temperature=0, ignore_eos=True)
o1 = llm.generate([PROMPT], params, use_tqdm=False)[0]
o2 = llm.generate([PROMPT], params, use_tqdm=False)[0]
t1 = o1.outputs[0].text.strip()
t2 = o2.outputs[0].text.strip()
print("NATIVE_1:", t1, flush=True)
print("NATIVE_2 (cached prefix):", t2, flush=True)
print("PREFIX_CACHE_OUTPUTS_MATCH:", t1 == t2, flush=True)

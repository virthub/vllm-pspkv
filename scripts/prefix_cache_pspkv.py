"""Verify the prefix-dequant fix: PSP-KV adaptive + prefix caching, the same
prompt twice. Run 2's cached-prefix prefill dequantizes the mixed tables —
with the k_fmt_table fix the outputs must match."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_E", "0.01")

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

llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_backend="PSP_KV",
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
print("RUN1:", repr(t1), "n=", len(o1.outputs[0].token_ids), flush=True)
print("RUN2 (cached prefix):", repr(t2), "n=", len(o2.outputs[0].token_ids), flush=True)
print("PSPKV_PREFIX_CACHE_MATCH:", t1 == t2, flush=True)

"""Minimal batch-1 decode workload for ncu profiling of the fp8pv kernel."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")

sys.path.insert(0, "/root/workspace/vllm-pspkv")

from vllm import LLM, SamplingParams  # noqa: E402

PROMPT = (
    "The history of the printing press begins in the fifteenth century. "
    "Johannes Gutenberg, a goldsmith from Mainz, developed movable type "
    "around the year 1440, an invention that transformed Europe."
)

llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_backend="PSP_KV",
    block_size=128,
    enforce_eager=True,
    max_model_len=256,
    gpu_memory_utilization=0.5,
    dtype="float16",
    enable_prefix_caching=False,
)
llm.generate(
    [PROMPT],
    SamplingParams(max_tokens=24, temperature=0, ignore_eos=True),
    use_tqdm=False,
)
print("PROFILE_DONE", flush=True)
